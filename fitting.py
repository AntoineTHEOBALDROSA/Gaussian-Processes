"""Ajustements GP en parallèle et démarrage à chaud des hyperparamètres.

Chaque ajustement (noyau × pli, départ final, sous-échantillon de la courbe
d'apprentissage…) est indépendant : on les répartit sur les cœurs CPU avec
joblib (processus séparés ; cœurs / processus fils BLAS chacun pour éviter la
sur-souscription). En CUDA, le GPU traite les tâches une à une dans le
processus principal, épaulé par des processus CPU sur la même file
(GP_GPU_ONLY=1 pour tout faire sur la carte).

Fin de lot : quand il reste moins de tâches que de processus, les cœurs
libérés sont redonnés aux tâches encore en cours (plus de fils BLAS), sinon
un ajustement lent tournerait seul sur un cœur pendant que les autres attendent.
"""
import os
import tempfile
import threading
import warnings
from collections import deque
from time import perf_counter
import numpy as np
from joblib import Parallel, delayed, cpu_count as joblib_cpu_count
from threadpoolctl import threadpool_limits
from sklearn.metrics import mean_absolute_error, mean_squared_error, accuracy_score, log_loss
from models import GPRWrapper
from typed_models import GaussianClassifier


def _setting(name, default):
    try:
        return max(1, int(os.environ.get(name, '0'))) if os.environ.get(name) else default
    except ValueError:
        return default


# Nombre maximal de points d'un modèle (fichier importé ou résultats ajoutés).
MAX_POINTS = _setting('GP_MAX_POINTS', 10000)
# Au-delà, les hyperparamètres sont cherchés sur un sous-échantillon de cette taille,
# puis le modèle est ajusté sur tous les points avec ces hyperparamètres fixés.
SEARCH_POINTS = _setting('GP_SEARCH_POINTS', 2000)
MIN_SEARCH_POINTS = 100


def search_limit(options, default=None):
    """Taille du sous-échantillon de recherche : réglage de l'analyse, sinon GP_SEARCH_POINTS."""
    value = options.get('search_points')
    if value is None:
        return SEARCH_POINTS if default is None else default
    if isinstance(value, bool) or not isinstance(value, int) or not MIN_SEARCH_POINTS <= value <= MAX_POINTS:
        raise ValueError(f'Le sous-échantillon de recherche doit être un entier entre {MIN_SEARCH_POINTS} et {MAX_POINTS} points.')
    return value


def cpu_cores():
    """Cœurs réellement utilisables (affinité et quotas cgroup compris)."""
    try:
        return max(1, int(joblib_cpu_count()))
    except Exception:
        return os.cpu_count() or 1


# Fils BLAS d'un ajustement : cœurs / processus en parallèle, tous en séquentiel.
_threads = 1


def available_memory():
    """Mémoire vive disponible (octets), d'après /proc/meminfo ; 4 Go par défaut."""
    try:
        with open('/proc/meminfo') as info:
            for line in info:
                if line.startswith('MemAvailable:'):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    return 4 * 1024**3


def task_memory(points):
    """Mémoire d'un ajustement exact à n points : quelques matrices n × n en float64."""
    return 4 * 8 * points**2 + 200 * 1024**2


def worker_count(device='cpu', tasks=None, points=None):
    """Nombre de processus : tous les cœurs (ou GP_WORKERS), 1 en CUDA.

    Avec points (taille du plus gros ajustement), le nombre de processus est
    aussi limité par la mémoire disponible pour éviter de saturer la machine.
    """
    if device == 'cuda':
        return 1
    try:
        count = int(os.environ.get('GP_WORKERS', '0')) or cpu_cores()
    except ValueError:
        count = cpu_cores()
    count = max(1, count)
    if points:
        count = min(count, max(1, int(.7 * available_memory() // task_memory(points))))
    return min(count, tasks) if tasks else count


def cuda_helpers(tasks, points=None):
    """Processus CPU qui épaulent le GPU (un cœur reste au pilotage du GPU).

    GP_GPU_ONLY=1 désactive cette aide : tout passe alors par la carte.
    """
    if os.environ.get('GP_GPU_ONLY') == '1' or tasks < 2:
        return 0
    return max(0, min(worker_count('cpu', None, points) - 1, tasks - 1))


# Vrai dans les processus CPU qui épaulent le GPU : leurs ajustements passent sur CPU.
_force_cpu = False


def tail_threads(threads, remaining):
    """Fils BLAS d'une tâche de fin de lot (remaining tâches encore en cours).

    Un cœur reste au processus principal et le total est plafonné
    (GP_BLAS_THREADS, par défaut la moitié des cœurs) : au-delà, OpenBLAS
    sur-souscrit ou attend les cœurs lents des processeurs hybrides (P/E),
    et l'ajustement devient plus lent qu'avec un seul fil.
    """
    cores = cpu_cores()
    cap = _setting('GP_BLAS_THREADS', max(1, cores // 2))
    return max(threads, min(cap, (cores - 1) // max(1, remaining)))


class _ThreadControl:
    """Fichier partagé : nombre de fils BLAS par tâche, relu par les processus de travail."""

    def __init__(self):
        fd, self.path = tempfile.mkstemp(prefix='gp-threads-')
        os.close(fd)
        self.value = None

    def set(self, threads):
        if threads != self.value:
            temporary = self.path + '.tmp'
            with open(temporary, 'w') as handle:
                handle.write(str(threads))
            os.replace(temporary, self.path)  # écriture atomique
            self.value = threads

    def close(self):
        for path in (self.path, self.path + '.tmp'):
            try:
                os.remove(path)
            except OSError:
                pass


def _watch_threads(path, stop):
    """Augmente les fils BLAS de la tâche en cours quand le processus principal le demande."""
    global _threads
    while not stop.wait(.5):
        try:
            with open(path) as handle:
                wanted = int(handle.read())
        except (OSError, ValueError):
            continue
        if wanted > _threads:
            _threads = wanted
            threadpool_limits(limits=wanted)  # vaut pour les appels BLAS suivants


def _indexed(function, index, args, threads=1, force_cpu=False, control=None):
    global _threads, _force_cpu
    _threads, _force_cpu = threads, force_cpu  # dans le processus de travail
    if control is None:
        return index, function(*args)
    stop = threading.Event()
    watcher = threading.Thread(target=_watch_threads, args=(control, stop), name='gp-threads', daemon=True)
    # Le contexte externe rétablit le réglage du processus à la fin de la tâche.
    with threadpool_limits(limits=threads):
        watcher.start()
        try:
            return index, function(*args)
        finally:
            stop.set()
            watcher.join()


def _run_hybrid(function, tasks, on_done, helpers):
    """GPU et processus CPU en même temps sur une même file de tâches.

    Le GPU (fil du processus principal) prend les tâches par le début de la file,
    les processus CPU par la fin. Un processus CPU ne démarre une tâche que s'il
    doit la finir avant que le GPU ait vidé la file : le CPU ne peut donc pas
    rallonger le calcul en gardant la dernière tâche.
    """
    from concurrent.futures import wait, FIRST_COMPLETED
    from joblib.externals.loky import get_reusable_executor
    n = len(tasks)
    queue, lock = deque(range(n)), threading.Lock()
    results, finished, errors = [None] * n, [0], []
    gpu_times, cpu_times = [], []

    def report():
        with lock:
            finished[0] += 1
            count = finished[0]
        if on_done:
            on_done(count)

    def gpu_loop():
        while True:
            with lock:
                if not queue or errors:
                    return
                index = queue.popleft()
            start = perf_counter()
            try:
                results[index] = function(*tasks[index])
            except BaseException as exc:  # remonté dans le fil principal
                errors.append(exc)
                return
            gpu_times.append(perf_counter() - start)
            report()

    gpu = threading.Thread(target=gpu_loop, name='gp-cuda', daemon=True)
    gpu.start()
    while gpu.is_alive() and len(queue) == n:  # le GPU prend la première tâche
        gpu.join(.01)
    threads = max(1, (cpu_cores() - 1) // helpers)
    executor = get_reusable_executor(max_workers=helpers)
    pending, started = {}, [0]
    control = _ThreadControl()

    def allowed(remaining):
        if gpu_times and cpu_times:
            return np.mean(cpu_times) <= remaining * np.mean(gpu_times)
        return started[0] < n // 2  # avant toute mesure : au plus la moitié des tâches

    try:
        while True:
            with lock:
                while len(pending) < helpers and queue and not errors and allowed(len(queue)):
                    index = queue.pop()
                    started[0] += 1
                    pending[executor.submit(_indexed, function, index, tasks[index], threads, True, control.path)] = perf_counter()
            if errors:
                raise errors[0]
            if not pending:
                if not queue or not gpu.is_alive():
                    break
                gpu.join(.1)  # le GPU vide la file ; nouvelle estimation ensuite
                continue
            done, _ = wait(list(pending), timeout=.2, return_when=FIRST_COMPLETED)
            for future in done:
                cpu_times.append(perf_counter() - pending.pop(future))
                index, value = future.result()
                results[index] = value
                report()
            with lock:
                drained = not queue
            if drained and pending:  # fin de lot : les cœurs libres vont aux tâches restantes
                control.set(tail_threads(threads, len(pending)))
    except BaseException:
        with lock:
            queue.clear()
        raise
    finally:
        control.close()
    gpu.join()
    if errors:
        raise errors[0]
    while queue:  # sécurité : reste éventuel, traité ici
        index = queue.popleft()
        results[index] = function(*tasks[index])
    return results


def run_tasks(function, tasks, device='cpu', on_done=None, points=None):
    """Exécute function(*args) pour chaque args ; résultats dans l'ordre des tâches.

    on_done(nombre_terminé) est appelé dans le processus principal à chaque fin
    de tâche, ce qui permet de suivre la progression malgré le parallélisme.
    """
    tasks = list(tasks)
    if not tasks:
        return []
    global _threads
    if device == 'cuda':
        helpers = cuda_helpers(len(tasks), points)
        if helpers:
            return _run_hybrid(function, tasks, on_done, helpers)
    jobs = worker_count(device, len(tasks), points)
    results = [None] * len(tasks)
    if jobs == 1:
        # Séquentiel : chaque ajustement profite de tous les cœurs via BLAS.
        _threads = cpu_cores()
        try:
            for count, args in enumerate(tasks, 1):
                results[count - 1] = function(*args)
                if on_done:
                    on_done(count)
        finally:
            _threads = 1
        return results
    # Moins de tâches que de cœurs : chaque processus reçoit plusieurs fils BLAS.
    threads = max(1, cpu_cores() // jobs)
    control = _ThreadControl()
    try:
        stream = Parallel(n_jobs=jobs, return_as='generator_unordered')(
            delayed(_indexed)(function, i, args, threads, False, control.path) for i, args in enumerate(tasks))
        for count, (index, value) in enumerate(stream, 1):
            results[index] = value
            remaining = len(tasks) - count
            if 0 < remaining < jobs:  # toutes les tâches restantes tournent : on leur rend les cœurs libres
                control.set(tail_threads(threads, remaining))
            if on_done:
                on_done(count)
    finally:
        control.close()
    return results


def fit_model(categorical, kernel, X, y, restarts, device='cpu'):
    """Un ajustement isolé : renvoie (modèle, messages d'avertissement, durée)."""
    start = perf_counter()
    with threadpool_limits(limits=_threads), warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        if categorical:
            model = GaussianClassifier(kernel, restarts).fit(X, y)
        else:
            model = GPRWrapper(kernel, restarts, 'cpu' if _force_cpu else device).fit(X, y)
    return model, [str(w.message) for w in caught], perf_counter() - start


def log_likelihood(model):
    if isinstance(model, GaussianClassifier):
        return model.log_marginal_likelihood
    return float(model.model.log_marginal_likelihood_value_)


def fitted_kernels(model):
    """Noyaux ajustés d'un modèle (un par classifieur binaire en classification)."""
    if isinstance(model, GaussianClassifier):
        return [b['kernel'] for b in model.binaries]
    if hasattr(model, 'model'):
        return [model.model.kernel_]
    return [model.kernel]  # SavedModel rouvert depuis un .gpmodel


def kernel_theta(template, source):
    """Log-hyperparamètres de source exprimés dans la structure de template.

    Fonctionne avec un noyau optimisé (paramètres libres) comme avec un noyau
    rouvert (paramètres fixés). Renvoie None si les structures diffèrent, par
    exemple quand l'encodage a changé de dimension (nouvelle modalité).
    """
    params = source.get_params()
    values = []
    for hp in template.hyperparameters:
        if hp.fixed:
            continue
        if hp.name not in params:
            return None
        value = np.atleast_1d(np.asarray(params[hp.name], dtype=float))
        if value.size != hp.n_elements or not np.isfinite(value).all() or (value <= 0).any():
            return None
        values.append(np.log(value))
    if not values:
        return None
    theta = np.concatenate(values)
    bounds = template.bounds
    return np.clip(theta, bounds[:, 0], bounds[:, 1])


def theta_from_kernels(template, kernels):
    """Point de départ issu de noyaux ajustés (moyenne sur les binaires)."""
    thetas = [kernel_theta(template, k) for k in kernels]
    if not thetas or any(t is None for t in thetas):
        return None
    return np.mean(thetas, axis=0)


def warm_theta(template, model):
    return theta_from_kernels(template, fitted_kernels(model))


def warm_kernel(template, model, cold_restarts):
    """(noyau, relances) : départ à chaud si possible, sinon départ standard."""
    theta = warm_theta(template, model) if model is not None else None
    if theta is None:
        return template, cold_restarts
    return template.clone_with_theta(theta), 0


def distinct_thetas(thetas, tolerance=1e-3):
    unique = []
    for theta in thetas:
        if theta is not None and not any(np.allclose(theta, other, atol=tolerance) for other in unique):
            unique.append(theta)
    return unique


def regression_metrics(model, X, y):
    mean, std = model.predict(X, return_std=True)
    coverage = None if std is None else float(np.mean(np.abs(y - mean) <= 1.96 * std)) * 100  # KRR/SVR : pas d'intervalle
    return dict(rmse=float(np.sqrt(mean_squared_error(y, mean))), mae=float(mean_absolute_error(y, mean)),
                coverage=coverage, count=int(len(y))), mean, std


def classification_metrics(model, X, y):
    probabilities = model.predict_proba(X)
    labels = np.asarray(model.classes)[probabilities.argmax(axis=1)]
    metrics = dict(accuracy=float(accuracy_score(y, labels)) * 100, error_rate=float(np.mean(labels != y)), count=int(len(y)))
    if set(y) <= set(model.classes):
        metrics['log_loss'] = float(log_loss(y, probabilities, labels=model.classes))
    return metrics, probabilities, labels


def call(function, *args):
    """Permet de mélanger plusieurs types de tâches dans un même lot parallèle."""
    return function(*args)


def cv_task(categorical, kernel, X_fit, y_fit, X_valid, y_valid, classes, restarts, device):
    """Un pli de validation croisée : score de validation et noyau ajusté."""
    model, messages, seconds = fit_model(categorical, kernel, X_fit, y_fit, restarts, device)
    with threadpool_limits(limits=_threads):
        if categorical:
            score = float(log_loss(y_valid, model.predict_proba(X_valid), labels=classes))
        else:
            score = float(np.sqrt(mean_squared_error(y_valid, model.predict(X_valid))))
    return dict(score=score, messages=messages, seconds=seconds, kernels=fitted_kernels(model))


def curve_task(categorical, kernel, X, y, X_test, y_test, device, restarts=0):
    """Une mesure de la courbe d'apprentissage : ajuste puis évalue sur le test."""
    try:
        model, _, _ = fit_model(categorical, kernel, X, y, restarts, device)
        with threadpool_limits(limits=_threads):
            if categorical:
                return classification_metrics(model, X_test, y_test)[0]['error_rate']
            return regression_metrics(model, X_test, y_test)[0]['rmse']
    except Exception:  # un sous-échantillon dégénéré ne doit pas bloquer l'étude
        return None
