"""KRR et SVM à noyaux ARD pour les sorties catégorielles (détection de mode).

Mêmes noyaux et même protocole que les KRR/SVR de régression (baselines.py) :
apprentissage dans chaque pli, score de validation, puis apprentissage sur les
80 % démarré depuis les plis, évaluation sur le test réservé. Le score est la
log-loss de validation, comme pour la classification GP : tous les candidats
d'une sortie catégorielle sont classés sur la même échelle.

- KRR : régression ridge à noyau sur les indicatrices ±1 de chaque classe
  (« moindres carrés un contre tous »). Longueurs ARD et α minimisent l'erreur
  « laisser un groupe de côté » moyennée sur les classes (formule exacte de
  baselines.loo_objective).
- SVM : un SVC binaire RBF par classe (un contre tous), longueurs reprises de la
  KRR RBF, C choisi par validation croisée interne groupée (log-loss).

Ni l'une ni l'autre ne donne de probabilité : les scores f_c(x) sont convertis par
p = softmax(T · f(x)), la température T étant ajustée sur des scores hors pli
(validation interne à 3 plis groupés). Pas d'incertitude sur le modèle lui-même :
les probabilités reflètent la séparation des classes, pas le manque de données.

Forme livrée (PointClassifier) : scores = k(z, X) · coefficients + intercept,
une colonne par classe, comme le posterior d'un GP ; exportable en ONNX.
"""
from time import perf_counter
import warnings
import numpy as np
from scipy.linalg import cho_factor, cho_solve, LinAlgError
from scipy.optimize import minimize, minimize_scalar
from scipy.special import logsumexp
from sklearn.metrics import accuracy_score, log_loss
from sklearn.model_selection import GroupKFold
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits
import fitting
from baselines import (KRR_KERNELS, SVR_NAME, LENGTH, ALPHA, KRR_SEARCH_POINTS, SVR_SEARCH_POINTS, SVR_SEARCH_TOL,
                       SVR_FIT_POINTS, SVR_MAX_ITER, _kernel, _subsample, groups_of, loo_objective, point_kernel)

SVM_NAME = 'SVM (RBF ARD)'
LOG_C = np.log([1e-1, 1e4])
LOG_T = (-4., 6.)  # bornes du log de la température


def template_names(names):
    """Noms des candidats pour une sortie catégorielle : le modèle « SVR » devient un SVM classifieur."""
    return tuple(SVM_NAME if n == SVR_NAME else n for n in names if n in (*KRR_KERNELS.values(), SVR_NAME))


def _indicators(y, classes):
    return np.where(np.asarray(y)[:, None] == np.asarray(classes)[None, :], 1., -1.)


def _scaling(X):
    mean, scale = X.mean(0), X.std(0)
    scale[scale == 0] = 1.
    return mean, scale


def softmax_probabilities(scores, temperature):
    s = temperature * np.asarray(scores, float)
    p = np.exp(s - logsumexp(s, axis=1, keepdims=True))
    p = np.clip(p, 1e-12, 1)
    return p / p.sum(axis=1, keepdims=True)


class KRRClassifier:
    def __init__(self, kind, theta):
        self.kind, self.theta = kind, np.asarray(theta, float)

    def fit(self, X, y, classes):
        self.x_mean, self.x_scale = _scaling(X)
        d = X.shape[1]
        self.lengths, self.alpha = np.exp(self.theta[:d]), float(np.exp(self.theta[d]))
        self.Z = (X - self.x_mean) / self.x_scale / self.lengths
        K, _ = _kernel(self.kind, self.Z, self.Z)
        targets = _indicators(y, classes)
        self.intercept = targets.mean(0)
        for jitter in (0, 1e-8, 1e-6, 1e-4):
            try:
                factor = cho_factor(K + (self.alpha + jitter) * np.eye(len(K)), lower=True)
                break
            except LinAlgError:
                continue
        else:
            raise LinAlgError('Matrice de noyau KRR non définie positive.')
        self.coef = cho_solve(factor, targets - self.intercept)
        return self

    def scores(self, X):
        K, _ = _kernel(self.kind, (X - self.x_mean) / self.x_scale / self.lengths, self.Z)
        return K @ self.coef + self.intercept


class SVMClassifier:
    """Un SVC binaire par classe (un contre tous) ; en binaire, un seul SVC et des scores opposés."""
    def __init__(self, lengths, log_c, tol=1e-3):
        self.lengths, self.C, self.tol = np.asarray(lengths, float), float(np.exp(np.clip(log_c, *LOG_C))), tol

    def fit(self, X, y, classes):
        X, y = _subsample(X, np.asarray(y), SVR_FIT_POINTS)
        self.x_mean, self.x_scale = _scaling(X)
        self.Z = (X - self.x_mean) / self.x_scale / self.lengths
        columns = [classes[1]] if len(classes) == 2 else list(classes)
        coef, intercept = np.zeros((len(X), len(columns))), np.zeros(len(columns))
        for j, label in enumerate(columns):
            positive = (y == label).astype(int)
            if positive.min() == positive.max():  # classe absente (ou seule) dans ces données : score constant
                intercept[j] = 1. if positive[0] else -1.
                continue
            svc = SVC(kernel='rbf', gamma=.5, C=self.C, tol=self.tol, cache_size=500, max_iter=SVR_MAX_ITER)
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                svc.fit(self.Z, positive)
            coef[svc.support_, j] = svc.dual_coef_[0]
            intercept[j] = svc.intercept_[0]
        if len(classes) == 2:
            coef, intercept = np.column_stack([-coef[:, 0], coef[:, 0]]), np.array([-intercept[0], intercept[0]])
        self.coef, self.intercept = coef, intercept
        return self

    def scores(self, X):
        K, _ = _kernel('rbf', (X - self.x_mean) / self.x_scale / self.lengths, self.Z)
        return K @ self.coef + self.intercept


def build(name, params):
    if name == SVM_NAME:
        return SVMClassifier(params['lengths'], params['log_c'])
    return KRRClassifier(next(k for k, v in KRR_KERNELS.items() if v == name), params['theta'])


# ---------------------------------------------------------------- apprentissage
def _splits(X, y):
    groups = groups_of(X)
    count = min(3, len(np.unique(groups)))
    return list(GroupKFold(n_splits=count).split(X, y, groups)) if count >= 2 else []


def _out_of_fold(make, X, y, classes, splits):
    scores = np.zeros((len(X), len(classes)))
    for fit, valid in splits:
        scores[valid] = make().fit(X[fit], y[fit], classes).scores(X[valid])
    return scores


def fit_temperature(scores, y, classes):
    """Température T minimisant la log-loss de softmax(T · scores) ; renvoie (T, log-loss)."""
    index = np.searchsorted(classes, y)
    def loss(log_t):
        s = np.exp(log_t) * scores
        return float(-np.mean(s[np.arange(len(y)), index] - logsumexp(s, axis=1)))
    result = minimize_scalar(loss, bounds=LOG_T, method='bounded', options=dict(xatol=1e-3))
    return float(np.exp(result.x)), float(result.fun)


def class_loo(theta, kind, X, targets, groups):
    """Erreur LOO moyenne sur les colonnes d'indicatrices (une seule colonne suffit en binaire)."""
    loss, grad = 0., np.zeros_like(theta)
    for j in range(targets.shape[1]):
        value, g = loo_objective(theta, kind, X, targets[:, j] - targets[:, j].mean(), groups)
        loss, grad = loss + value, grad + g
    return loss / targets.shape[1], grad / targets.shape[1]


def train_krr(kind, X, y, classes, starts=()):
    X, y = _subsample(X, np.asarray(y), KRR_SEARCH_POINTS)
    x_mean, x_scale = _scaling(X)
    Xs = (X - x_mean) / x_scale
    targets = _indicators(y, classes)
    targets = targets[:, 1:] if len(classes) == 2 else targets
    d = X.shape[1]
    groups = groups_of(Xs)
    bounds = [tuple(np.log(LENGTH))] * d + [tuple(np.log(ALPHA))]
    low, high = np.array(bounds).T
    defaults = [np.r_[np.zeros(d), np.log(1e-1)], np.r_[np.full(d, .5 * np.log(d)), np.log(1.)]]
    best = None
    for start in [*starts, *defaults[:2 - len(starts)]]:
        result = minimize(class_loo, np.clip(start, low, high), args=(kind, Xs, targets, groups), jac=True,
                          method='L-BFGS-B', bounds=bounds, options=dict(maxiter=100))
        if best is None or result.fun < best.fun:
            best = result
    return best.x


def train_svm(X, y, classes, lengths, start, warm=False):
    """log C par validation interne groupée (log-loss après température) ; renvoie (log C, T)."""
    X, y = _subsample(X, np.asarray(y), SVR_SEARCH_POINTS)
    splits = _splits(X, y)
    factors = np.log([1 / 3, 1, 3]) if warm else np.log([1 / 10, 1 / 3, 1, 3, 10])
    best = None
    for log_c in np.unique(np.clip(start + factors, *LOG_C)):
        if not splits:
            return float(log_c), 1.
        scores = _out_of_fold(lambda: SVMClassifier(lengths, log_c, SVR_SEARCH_TOL), X, y, classes, splits)
        temperature, loss = fit_temperature(scores, y, classes)
        if best is None or loss < best[2]:
            best = (float(log_c), temperature, loss)
    return best[0], best[1]


def calibrate(name, params, X, y, classes):
    """Température sur des scores hors pli, hyperparamètres fixés."""
    X, y = _subsample(X, np.asarray(y), KRR_SEARCH_POINTS if name != SVM_NAME else SVR_SEARCH_POINTS)
    splits = _splits(X, y)
    if not splits:
        return 1.
    return fit_temperature(_out_of_fold(lambda: build(name, params), X, y, classes, splits), y, classes)[0]


NAMES = (*KRR_KERNELS.values(), SVM_NAME)


def learn(X, y, classes, starts=None, names=NAMES):
    """{nom: (paramètres, secondes)} ; paramètres = dict(theta | lengths, log_c ; temperature)."""
    starts = starts or {}
    learned, rbf_theta = {}, None
    for kind, name in KRR_KERNELS.items():
        if name not in names and not (kind == 'rbf' and SVM_NAME in names):
            continue
        start = perf_counter()
        theta = train_krr(kind, X, y, classes, [starts[name]['theta']] if name in starts else ())
        params = dict(theta=theta)
        if name in names:
            params['temperature'] = calibrate(name, params, X, y, classes)
        learned[name] = (params, perf_counter() - start)
        if kind == 'rbf':
            rbf_theta = theta
    if SVM_NAME in names:
        start = perf_counter()
        d = X.shape[1]
        lengths = np.exp(rbf_theta[:d])
        warm = SVM_NAME in starts
        guess = starts[SVM_NAME]['log_c'] if warm else np.log(1 / (2 * np.exp(rbf_theta[d])))
        log_c, temperature = train_svm(X, y, classes, lengths, guess, warm)
        learned[SVM_NAME] = (dict(lengths=lengths, log_c=log_c, temperature=temperature), perf_counter() - start)
    return {n: learned[n] for n in names}


def probabilities(name, params, X, y, X_eval, classes):
    return softmax_probabilities(build(name, params).fit(X, y, classes).scores(X_eval), params['temperature'])


def evaluate(learned, X, y, X_eval, y_eval, classes):
    out = {}
    for name, (params, seconds) in learned.items():
        start = perf_counter()
        p = probabilities(name, params, X, y, X_eval, classes)
        labels = np.asarray(classes)[p.argmax(1)]
        out[name] = dict(log_loss=float(log_loss(y_eval, p, labels=classes)), accuracy=float(accuracy_score(y_eval, labels)) * 100,
                         seconds=seconds + perf_counter() - start)
    return out


def fold_task(X_fit, y_fit, X_valid, y_valid, classes, names=NAMES):
    with threadpool_limits(limits=fitting._threads):
        learned = learn(X_fit, y_fit, classes, names=names)
        return learned, evaluate(learned, X_fit, y_fit, X_valid, y_valid, classes)


def final_task(X_search, y_search, X_train, y_train, X_test, y_test, classes, starts, names=NAMES):
    with threadpool_limits(limits=fitting._threads):
        learned = learn(X_search, y_search, classes, starts, names)
        return learned, evaluate(learned, X_train, y_train, X_test, y_test, classes)


def curve_task(name, params, X, y, X_test, y_test, classes):
    """Point de la courbe d'apprentissage : taux d'erreur sur le test, hyperparamètres fixés."""
    try:
        with threadpool_limits(limits=fitting._threads):
            p = probabilities(name, params, X, y, X_test, classes)
        return float(np.mean(np.asarray(classes)[p.argmax(1)] != y_test))
    except Exception:
        return None


def _start(name, fold_params):
    if name == SVM_NAME:
        return dict(log_c=float(np.mean([p['log_c'] for p in fold_params])))
    return dict(theta=np.mean([p['theta'] for p in fold_params], axis=0))


def describe(name, params, features):
    if name == SVM_NAME:
        values, lengths = dict(C=float(np.exp(params['log_c']))), params['lengths']
    else:
        values, lengths = dict(alpha=float(np.exp(params['theta'][-1]))), np.exp(params['theta'][:-1])
    values['T'] = float(params['temperature'])
    return values, {f: float(v) for f, v in zip(features, lengths)}


def run_class_baselines(X_train, ys_train, X_test, ys_test, folds, in_search, features, classes, progress=None, names=NAMES):
    """Classement des KRR/SVM demandées pour chaque sortie catégorielle (score : log-loss de validation).

    Mêmes arguments que baselines.run_baselines, plus classes = {sortie: classes triées}.
    """
    targets, names = list(ys_train), template_names(names)
    tasks = [(X_train[fit], ys_train[t][fit], X_train[valid], ys_train[t][valid], classes[t], names) for t in targets for fit, valid in folds]
    report = (lambda n, total, step: progress(f'{step} : {n}/{total}')) if progress else (lambda *a: None)
    points = max(len(fit) for fit, _ in folds)
    done = fitting.run_tasks(fold_task, tasks, 'cpu', lambda n: report(n, len(tasks), 'Plis (classification)'), points)
    per_target = {t: done[i * len(folds):(i + 1) * len(folds)] for i, t in enumerate(targets)}
    finals = []
    for t in targets:
        starts = {name: _start(name, [learned[name][0] for learned, _ in per_target[t]]) for name in names}
        finals.append((X_train[in_search], ys_train[t][in_search], X_train, ys_train[t], X_test, ys_test[t], classes[t], starts, names))
    final = fitting.run_tasks(final_task, finals, 'cpu', lambda n: report(n, len(finals), 'Ajustement final (classification)'), len(X_train))
    results, hyper = {}, {}
    for t, (learned, test) in zip(targets, final):
        hyper[t] = {name: params for name, (params, _) in learned.items()}
        rows = []
        for name, (params, _) in learned.items():
            scores = np.array([s[name]['log_loss'] for _, s in per_target[t]])
            values, lengths = describe(name, params, features)
            rows.append(dict(name=name, family='SVM' if name == SVM_NAME else 'KRR', warnings=0,
                             score=float(scores.mean()), std=float(scores.std()), params=values, lengths=lengths,
                             log_loss=test[name]['log_loss'], accuracy=test[name]['accuracy'],
                             seconds=float(sum(s[name]['seconds'] for _, s in per_target[t]) + test[name]['seconds'])))
        results[t] = sorted(rows, key=lambda row: row['score'])
    return results, hyper


# ---------------------------------------------------------------- modèle livré
class PointClassifier:
    """KRR ou SVM livrée : p = softmax(T · (k(z, x_train) · coefficients + intercept)).

    z = (x − input_mean) / input_scale ; coefficients [n, classes], intercept [classes].
    """
    uncertainty = False

    def __init__(self, name, hyper, kernel, arrays, intercept, temperature, classes):
        self.name, self.hyper, self.kernel, self.arrays = name, hyper, kernel, arrays
        self.intercept, self.temperature, self.classes = np.asarray(intercept, float), float(temperature), list(classes)

    @property
    def family(self):
        return 'SVM' if self.name == SVM_NAME else 'KRR'

    def scores(self, X):
        a = self.arrays
        points = (np.atleast_2d(np.asarray(X, dtype=float)) - a['input_mean']) / a['input_scale']
        return self.kernel(points, a['x_train']) @ a['coefficients'] + self.intercept

    def predict_proba(self, X):
        return softmax_probabilities(self.scores(X), self.temperature)

    def predict(self, X):
        return np.asarray(self.classes)[self.predict_proba(X).argmax(1)]


def hyper_to_json(name, params):
    value = dict(temperature=float(params['temperature']))
    if name == SVM_NAME:
        value.update(lengths=np.asarray(params['lengths'], float).tolist(), log_c=float(params['log_c']))
    else:
        value['theta'] = np.asarray(params['theta'], float).tolist()
    return value


def hyper_from_json(name, value, dimensions):
    temperature = float(value['temperature'])
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError('Température de classification invalide.')
    if name == SVM_NAME:
        lengths, log_c = np.asarray(value['lengths'], float), float(value['log_c'])
        if lengths.shape != (dimensions,) or not np.isfinite(np.r_[lengths, log_c]).all() or (lengths <= 0).any():
            raise ValueError('Hyperparamètres SVM invalides.')
        return dict(lengths=lengths, log_c=log_c, temperature=temperature)
    if name not in KRR_KERNELS.values():
        raise ValueError('Modèle de classification inconnu.')
    theta = np.asarray(value['theta'], float)
    if theta.shape != (dimensions + 1,) or not np.isfinite(theta).all():
        raise ValueError('Hyperparamètres KRR invalides.')
    return dict(theta=theta, temperature=temperature)


def point_classifier(name, params, X, y, classes):
    with threadpool_limits(limits=fitting._threads):
        estimator = build(name, params).fit(X, y, classes)
    lengths = estimator.lengths
    arrays = dict(input_mean=estimator.x_mean, input_scale=estimator.x_scale,
                  x_train=np.ascontiguousarray(estimator.Z * lengths, float), coefficients=np.ascontiguousarray(estimator.coef, float))
    return PointClassifier(name, hyper_to_json(name, params), point_kernel(name, lengths), arrays, estimator.intercept,
                           params['temperature'], classes)


def refit_classifier(model, X, y, features):
    """Mêmes hyperparamètres sur de nouvelles données ; réappris si l'encodage a changé de dimension."""
    classes = sorted(set(model.classes) | {str(v) for v in y})
    try:
        params = hyper_from_json(model.name, model.hyper, X.shape[1])
    except (ValueError, KeyError, TypeError):
        Xs, ys = _subsample(X, np.asarray(y), KRR_SEARCH_POINTS)
        params = learn(Xs, ys, classes, names=(model.name,))[model.name][0]
    return point_classifier(model.name, params, X, y, classes)


def class_details(model, features):
    """Texte et diagnostics de bornes d'une KRR/SVM de classification livrée."""
    params = hyper_from_json(model.name, model.hyper, len(features))
    values, lengths = describe(model.name, params, features)
    def record(label, parameter, value, lower, upper):
        tolerance = .001 * (np.log(upper) - np.log(lower))
        hit = 'lower' if np.log(value) - np.log(lower) <= tolerance else 'upper' if np.log(upper) - np.log(value) <= tolerance else None
        return dict(name=label, parameter=parameter, group='', value=float(value), lower=float(lower), upper=float(upper), hit=hit,
                    explanation='Hyperparamètre en butée : élargir la recherche ou comparer avec un autre modèle.' if hit else '')
    records = [record('Longueur de ' + f, 'length_scale', v, *LENGTH) for f, v in lengths.items()]
    if model.name == SVM_NAME:
        records.append(record('Pénalité C', 'C', values['C'], *np.exp(LOG_C)))
    else:
        records.append(record('Régularisation α', 'alpha', values['alpha'], *ALPHA))
    records.append(record('Température des probabilités', 'temperature', values['T'], *np.exp(LOG_T)))
    text = model.name + ' (classification) · ' + ' · '.join(f'{k} = {v:.4g}' for k, v in values.items())
    return dict(optimized_kernel=text, bound_diagnostics=records)
