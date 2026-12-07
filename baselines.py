"""Modèles de comparaison pour les sorties numériques : KRR et SVR à noyaux ARD.

Ils servent de référence face au GP, sans le remplacer : le modèle livré
(intervalles, tolérance, plan d'expériences, sauvegarde) reste le GP.

Hyperparamètres appris comme pour le GP (une longueur par entrée encodée),
mais avec un critère d'erreur de prédiction au lieu de la vraisemblance :
- KRR : longueurs et régularisation α minimisent l'erreur « laisser un groupe
  de côté » (formule exacte, sans réajustement), optimisée par L-BFGS-B avec
  son gradient analytique. Un groupe = une configuration d'entrée (doublons
  ensemble, comme dans le partage apprentissage/test).
- SVR : longueurs reprises de la KRR RBF ARD (même forme de noyau), puis C
  et ε optimisés (Nelder-Mead en échelle log) par validation croisée interne
  à 3 plis groupés, en partant de l'équivalent KRR : C ≈ 1/(2α) et ε de
  l'ordre de l'erreur « laisser un point de côté » de la KRR. Optimiser aussi les longueurs par cette validation
  coûterait des centaines d'ajustements SVR par pli.
Protocole identique au GP : apprentissage dans chaque pli, score sur la
validation du pli ; puis apprentissage sur les 80 % (ou leur sous-échantillon
de recherche), démarré depuis les plis ; évaluation sur le test réservé.
"""
from time import perf_counter
import warnings
import numpy as np
from scipy.linalg import cho_factor, cho_solve, LinAlgError, lapack
from scipy.optimize import minimize
from scipy.spatial.distance import cdist
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import GroupKFold
from sklearn.svm import SVR
from threadpoolctl import threadpool_limits
import fitting

LENGTH = (1e-2, 1e3)
ALPHA = (1e-8, 1e2)  # même borne basse que le bruit du GP
# log C, log ε (sortie standardisée).
SVR_LOW, SVR_HIGH = np.log([1e-1, 1e-4]), np.log([1e4, 1.])
KRR_KERNELS = {'rbf': 'KRR (RBF ARD)', 'matern32': 'KRR (Matérn 3/2 ARD)'}
SVR_NAME = 'SVR (RBF ARD)'
# Recherche SVR : au plus ce nombre de points (le modèle final utilise tout),
# tolérance de libsvm relâchée pendant la recherche, exacte pour le modèle final.
SVR_SEARCH_POINTS = 300
SVR_SEARCH_TOL = 1e-2
# Comme le sous-échantillon de recherche du GP : les hyperparamètres KRR sont
# appris sur au plus KRR_SEARCH_POINTS points (le critère coûte n³ par
# itération), puis la KRR est ajustée une fois sur tous les points.
KRR_SEARCH_POINTS = 1000
# libsvm est lent quand C est grand (données presque sans bruit) : une SVR
# est ajustée sur au plus SVR_FIT_POINTS points, avec un nombre d'itérations borné.
SVR_FIT_POINTS = 2000
SVR_MAX_ITER = 1_000_000


def _subsample(X, y, size):
    if len(X) <= size:
        return X, y
    keep = np.sort(np.random.RandomState(2025).choice(len(X), size, replace=False))
    return X[keep], y[keep]


def _scales(X, y):
    mean, scale = X.mean(0), X.std(0)
    scale[scale == 0] = 1.
    std = float(y.std())
    return mean, scale, float(y.mean()), std if std > 0 else 1.


def _kernel(kind, A, B):
    """Noyau sur des entrées déjà divisées par les longueurs ; renvoie aussi dK/dρ² utile au gradient."""
    r2 = cdist(A, B, 'sqeuclidean')
    if kind == 'rbf':
        K = np.exp(-.5 * r2)
        return K, K
    s = np.sqrt(3 * r2)
    e = np.exp(-s)
    return (1 + s) * e, 3 * e


def groups_of(X):
    return np.unique(X, axis=0, return_inverse=True)[1].ravel()


def loo_objective(theta, kind, X, y, groups):
    """Erreur quadratique moyenne « laisser un groupe de côté » d'une KRR et son gradient.

    theta = [log longueurs..., log α] ; X et y standardisés.
    Pour C = (K + αI)⁻¹ et c = C y, le résidu du groupe G est C_GG⁻¹ c_G.
    """
    n, d = X.shape
    Z = X / np.exp(theta[:d])
    alpha = np.exp(theta[d])
    K, factor = _kernel(kind, Z, Z)
    # Inverse directe depuis Cholesky (potri) : environ 3 fois moins cher qu'une résolution contre I.
    K[np.diag_indices(n)] += alpha
    L, info = lapack.dpotrf(K, lower=True, clean=False, overwrite_a=True)
    if info:
        return 1e10, np.zeros_like(theta)
    C, info = lapack.dpotri(L, lower=True, overwrite_c=True)
    if info:
        return 1e10, np.zeros_like(theta)
    C = np.tril(C) + np.tril(C, -1).T
    c = C @ y
    diag = np.diag(C).copy()
    residual, weight = np.empty(n), np.empty(n)
    sizes = np.bincount(groups)
    single = sizes[groups] == 1
    residual[single] = c[single] / diag[single]
    weight[single] = 2 / n * residual[single] / diag[single]
    # P est diagonale par blocs (un bloc par groupe) : C P se calcule sans produit dense.
    scale = np.zeros(n)
    scale[single] = weight[single] * residual[single]
    CP = C * scale[None, :]
    for g in np.flatnonzero(sizes > 1):
        ids = np.flatnonzero(groups == g)
        block = C[np.ix_(ids, ids)]
        residual[ids] = np.linalg.solve(block, c[ids])
        weight[ids] = 2 / n * np.linalg.solve(block, residual[ids])
        CP[:, ids] = C[:, ids] @ np.outer(weight[ids], residual[ids])
    loss = float(np.mean(residual ** 2))
    if not np.isfinite(loss):
        return 1e10, np.zeros_like(theta)
    # dL = Σ G ∘ dA avec G = C P C − (C w) cᵀ.
    G = CP @ C
    G -= np.outer(C @ weight, c)
    H = G * factor
    Z2 = Z ** 2
    grad_lengths = Z2.T @ H.sum(1) + Z2.T @ H.sum(0) - 2 * np.einsum('id,id->d', Z, H @ Z)
    return loss, np.append(grad_lengths, alpha * np.trace(G))


class KernelRidgeARD:
    def __init__(self, kind, theta):
        self.kind, self.theta = kind, np.asarray(theta, dtype=float)

    def fit(self, X, y):
        self.x_mean, self.x_scale, self.y_mean, self.y_std = _scales(X, y)
        d = X.shape[1]
        self.lengths, self.alpha = np.exp(self.theta[:d]), float(np.exp(self.theta[d]))
        self.Z = (X - self.x_mean) / self.x_scale / self.lengths
        K, _ = _kernel(self.kind, self.Z, self.Z)
        target = (y - self.y_mean) / self.y_std
        for jitter in (0, 1e-8, 1e-6, 1e-4):  # α appris sur moins de points : sécurité numérique
            try:
                factor = cho_factor(K + (self.alpha + jitter) * np.eye(len(K)), lower=True)
                break
            except LinAlgError:
                continue
        else:
            raise LinAlgError('Matrice de noyau KRR non définie positive.')
        self.coef = cho_solve(factor, target)
        return self

    def predict(self, X):
        K, _ = _kernel(self.kind, (X - self.x_mean) / self.x_scale / self.lengths, self.Z)
        return K @ self.coef * self.y_std + self.y_mean


class SVRARD:
    def __init__(self, lengths, params, tol=1e-3):
        C, epsilon = np.exp(np.clip(params, SVR_LOW, SVR_HIGH))
        self.lengths, self.C, self.epsilon, self.tol = np.asarray(lengths), float(C), float(epsilon), tol

    def fit(self, X, y):
        X, y = _subsample(X, y, SVR_FIT_POINTS)
        self.x_mean, self.x_scale, self.y_mean, self.y_std = _scales(X, y)
        # γ = 1/2 sur entrées divisées par les longueurs : exp(−½ Σ (Δ/ℓ)²).
        self.model = SVR(kernel='rbf', gamma=.5, C=self.C, epsilon=self.epsilon, tol=self.tol, cache_size=500,
                         max_iter=SVR_MAX_ITER)
        with warnings.catch_warnings():  # arrêt par max_iter : solution approchée, acceptable pour une référence
            warnings.simplefilter('ignore')
            self.model.fit((X - self.x_mean) / self.x_scale / self.lengths, (y - self.y_mean) / self.y_std)
        return self

    def predict(self, X):
        return self.model.predict((X - self.x_mean) / self.x_scale / self.lengths) * self.y_std + self.y_mean


def train_krr(kind, X, y, starts=()):
    X, y = _subsample(X, y, KRR_SEARCH_POINTS)
    x_mean, x_scale, y_mean, y_std = _scales(X, y)
    Xs, ys = (X - x_mean) / x_scale, (y - y_mean) / y_std
    d = X.shape[1]
    groups = groups_of(Xs)
    bounds = [tuple(np.log(LENGTH))] * d + [tuple(np.log(ALPHA))]
    low, high = np.array(bounds).T
    defaults = [np.r_[np.zeros(d), np.log(1e-2)], np.r_[np.full(d, .5 * np.log(d)), np.log(1e-1)]]
    best = None
    # Départ à chaud (plis) : un seul départ standard en plus.
    for start in [*starts, *defaults[:2 - len(starts)]]:
        result = minimize(loo_objective, np.clip(start, low, high), args=(kind, Xs, ys, groups), jac=True,
                          method='L-BFGS-B', bounds=bounds, options=dict(maxiter=100))
        if best is None or result.fun < best.fun:
            best = result
    return best.x, float(np.sqrt(max(best.fun, 0.)))


def svr_objective(params, lengths, X, y, splits):
    prediction = np.empty_like(y)
    for fit, valid in splits:
        prediction[valid] = SVRARD(lengths, params, SVR_SEARCH_TOL).fit(X[fit], y[fit]).predict(X[valid])
    return float(np.sqrt(np.mean((prediction - y) ** 2)))


def train_svr(X, y, lengths, start, warm=False):
    X, y = _subsample(X, y, SVR_SEARCH_POINTS)
    groups = groups_of(X)
    splits = list(GroupKFold(n_splits=min(3, len(np.unique(groups)))).split(X, y, groups))
    x0 = np.clip(start, SVR_LOW, SVR_HIGH)
    # Le départ est déjà proche (équivalent KRR ou moyenne des plis) : petit simplexe, peu d'évaluations.
    step, budget = (np.log(4), 12) if not warm else (np.log(2), 8)
    simplex = np.vstack([x0, x0 + step * np.eye(2)])
    result = minimize(svr_objective, x0, args=(lengths, X, y, splits), method='Nelder-Mead',
                      options=dict(initial_simplex=simplex, maxfev=budget, xatol=.1, fatol=1e-5))
    return np.clip(result.x, SVR_LOW, SVR_HIGH)


def learn(X, y, starts=None):
    """Hyperparamètres de chaque modèle de comparaison : {nom: (paramètres, secondes)}."""
    starts = starts or {}
    learned = {}
    for kind, name in KRR_KERNELS.items():
        start = perf_counter()
        theta, loo = train_krr(kind, X, y, [starts[name]] if name in starts else ())
        learned[name] = (theta, perf_counter() - start)
        if kind == 'rbf':
            rbf_theta, rbf_loo = theta, loo
    start = perf_counter()
    lengths = np.exp(rbf_theta[:X.shape[1]])
    # Équivalent KRR (sortie standardisée) : C ≈ 1/(2α), ε ≈ un dixième de l'erreur LOO.
    guess = np.log([1 / (2 * np.exp(rbf_theta[-1])), max(.1 * rbf_loo, 1e-4)])
    warm = SVR_NAME in starts
    params = train_svr(X, y, lengths, starts[SVR_NAME] if warm else guess, warm)
    learned[SVR_NAME] = (dict(lengths=lengths, params=params), perf_counter() - start)
    return learned


def build(name, params):
    if name == SVR_NAME:
        return SVRARD(params['lengths'], params['params'])
    return KernelRidgeARD(next(k for k, v in KRR_KERNELS.items() if v == name), params)


def evaluate(learned, X, y, X_eval, y_eval):
    out = {}
    for name, (params, seconds) in learned.items():
        start = perf_counter()
        prediction = build(name, params).fit(X, y).predict(X_eval)
        out[name] = dict(rmse=float(np.sqrt(mean_squared_error(y_eval, prediction))),
                         mae=float(mean_absolute_error(y_eval, prediction)), seconds=seconds + perf_counter() - start)
    return out


def fold_task(X_fit, y_fit, X_valid, y_valid):
    with threadpool_limits(limits=fitting._threads):
        learned = learn(X_fit, y_fit)
        return learned, evaluate(learned, X_fit, y_fit, X_valid, y_valid)


def final_task(X_search, y_search, X_train, y_train, X_test, y_test, starts):
    with threadpool_limits(limits=fitting._threads):
        learned = learn(X_search, y_search, starts)
        return learned, evaluate(learned, X_train, y_train, X_test, y_test)


def _start(name, fold_params):
    if name == SVR_NAME:
        return np.mean([p['params'] for p in fold_params], axis=0)
    return np.mean(fold_params, axis=0)


def describe(name, params, features):
    if name == SVR_NAME:
        C, epsilon = np.exp(params['params'])
        values, lengths = dict(C=float(C), epsilon=float(epsilon)), params['lengths']
    else:
        values, lengths = dict(alpha=float(np.exp(params[-1]))), np.exp(params[:-1])
    return values, {f: float(v) for f, v in zip(features, lengths)}


def run_baselines(X_train, ys_train, X_test, ys_test, folds, in_search, features, progress=None):
    """Classement des modèles de comparaison pour chaque sortie numérique.

    folds : [(positions d'ajustement, positions de validation)] dans X_train ;
    in_search : positions de X_train utilisées pour apprendre les hyperparamètres.
    """
    targets = list(ys_train)
    tasks = [(X_train[fit], ys_train[t][fit], X_train[valid], ys_train[t][valid]) for t in targets for fit, valid in folds]
    report = (lambda n, total, step: progress(f'{step} : {n}/{total}')) if progress else (lambda *a: None)
    points = max(len(fit) for fit, _ in folds)
    done = fitting.run_tasks(fold_task, tasks, 'cpu', lambda n: report(n, len(tasks), 'Plis'), points)
    per_target = {t: done[i * len(folds):(i + 1) * len(folds)] for i, t in enumerate(targets)}
    finals = []
    for t in targets:
        starts = {name: _start(name, [learned[name][0] for learned, _ in per_target[t]]) for name in per_target[t][0][0]}
        finals.append((X_train[in_search], ys_train[t][in_search], X_train, ys_train[t], X_test, ys_test[t], starts))
    final = fitting.run_tasks(final_task, finals, 'cpu', lambda n: report(n, len(finals), 'Ajustement final'), len(X_train))
    results = {}
    for t, (learned, test) in zip(targets, final):
        rows = []
        for name, (params, _) in learned.items():
            scores = np.array([scores[name]['rmse'] for _, scores in per_target[t]])
            values, lengths = describe(name, params, features)
            rows.append(dict(name=name, score=float(scores.mean()), std=float(scores.std()), params=values, lengths=lengths,
                             rmse=test[name]['rmse'], mae=test[name]['mae'],
                             seconds=float(sum(s[name]['seconds'] for _, s in per_target[t]) + test[name]['seconds'])))
        results[t] = sorted(rows, key=lambda row: row['score'])
    return results
