# Extrait de V1_GPU.ipynb. Importé uniquement pour le mode CUDA.
"""Processus gaussien exact : calcul matriciel PyTorch sur CUDA ou CPU explicite.

Les noyaux scikit-learn servent seulement à décrire les paramètres et leurs bornes.
Les matrices, Cholesky, résolutions et gradients sont calculés sur le device choisi.
SciPy pilote L-BFGS-B sur CPU et échange uniquement le petit vecteur de paramètres,
la valeur de l'objectif et son gradient. Les données d'apprentissage restent sur GPU.
"""

import warnings

import numpy as np
import torch
from scipy.optimize import minimize
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process.kernels import (
    ConstantKernel, Matern, Product, RationalQuadratic, RBF, Sum, WhiteKernel,
)


def choisir_device(device="cuda"):
    """Ne remplace jamais silencieusement CUDA par le CPU."""
    result = torch.device(device)
    if result.type not in ("cuda", "cpu"):
        raise ValueError("Choisir 'cuda', 'cuda:0', ... ou explicitement 'cpu'.")
    if result.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "Aucun GPU CUDA accessible. Vérifier nvidia-smi et la version CUDA "
                "de PyTorch dans le Python du serveur, l’allocation GPU et CUDA_VISIBLE_DEVICES. "
                "Lancer tools/diagnose_gpu.py dans ce même environnement."
            )
        index = torch.cuda.current_device() if result.index is None else result.index
        if index >= torch.cuda.device_count():
            raise ValueError(f"GPU CUDA {index} absent.")
        result = torch.device("cuda", index)
    return result


class TorchGaussianProcessRegressor:
    """API limitée à celle utilisée dans V1 : fit, predict et kernel_.

    Prise en charge : ConstantKernel * (RBF / Matern 1.5 ou 2.5 /
    RationalQuadratic) + WhiteKernel.

    precision="mixed" (CUDA) : la recherche des hyperparamètres, relances
    comprises, se fait en float32 (≈ 17× plus rapide que le float64 sur les
    cartes grand public), puis le meilleur départ est affiné en float64. La
    factorisation finale et les prédictions restent en float64. precision="float64"
    garde tout le calcul en double précision.
    Le centrage et la réduction de X/y sont assurés par GPRWrapper du notebook.
    """

    def __init__(self, kernel, normalize_y=False, n_restarts_optimizer=10,
                 random_state=2025, device="cuda", alpha=1e-10,
                 maxiter=200, optimizer="L-BFGS-B", precision="mixed"):
        if normalize_y:
            raise ValueError("Le notebook normalise déjà y : utiliser normalize_y=False.")
        if optimizer not in ("L-BFGS-B", None):
            raise ValueError("optimizer doit être 'L-BFGS-B' ou None.")
        if not isinstance(n_restarts_optimizer, (int, np.integer)) or n_restarts_optimizer < 0:
            raise ValueError("n_restarts_optimizer doit être un entier >= 0.")
        if not np.isfinite(alpha) or alpha <= 0:
            raise ValueError("alpha doit être strictement positif et fini.")
        if precision not in ("mixed", "float64"):
            raise ValueError("precision doit être 'mixed' ou 'float64'.")
        if maxiter < 1:
            raise ValueError("maxiter doit être >= 1.")
        self.kernel = kernel
        self.n_restarts_optimizer = n_restarts_optimizer
        self.random_state = random_state
        self.device = device
        self.alpha = float(alpha)
        self.maxiter = maxiter
        self.optimizer = optimizer
        self.precision = precision
        self._dtype = torch.float64
        self._jitter = 0.0

    def _preparer_noyau(self):
        k = self.kernel_
        if not (isinstance(k, Sum) and isinstance(k.k1, Product)
                and isinstance(k.k1.k1, ConstantKernel) and isinstance(k.k2, WhiteKernel)):
            raise ValueError("Structure attendue : ConstantKernel * signal + WhiteKernel.")
        self.signal_ = k.k1.k2
        if isinstance(self.signal_, Matern):
            if self.signal_.nu not in (1.5, 2.5):
                raise ValueError("Seuls les Matérn 3/2 et 5/2 sont pris en charge.")
        elif not isinstance(self.signal_, (RBF, RationalQuadratic)):
            raise ValueError("Signal pris en charge : RBF, Matérn ou RationalQuadratic.")
        longueurs = np.atleast_1d(self.signal_.length_scale)
        if longueurs.size not in (1, self.n_features_in_):
            raise ValueError("Il faut une longueur commune ou une longueur par entrée.")

        # Respecte l'ordre des paramètres de kernel.theta, y compris les paramètres fixes.
        self._slices = {}
        self._fixes = {}
        offset = 0
        params = k.get_params()
        for hp in k.hyperparameters:
            if hp.fixed:
                self._fixes[hp.name] = self._tensor(np.atleast_1d(params[hp.name]))
            else:
                self._slices[hp.name] = slice(offset, offset + hp.n_elements)
                offset += hp.n_elements

    def _tensor(self, values):
        return torch.as_tensor(values, dtype=getattr(self, "_dtype", torch.float64), device=self.device_)

    def _parametres(self, theta):
        values = {key: theta[part].exp() for key, part in self._slices.items()}
        values.update(self._fixes)
        return values

    def _covariance_signal(self, X, Y, params, derivee=False):
        """Covariance du signal ; avec derivee=True, renvoie aussi c·f'(r²) (gradient analytique)."""
        amplitude = params["k1__k1__constant_value"][0]
        longueurs = params["k1__k2__length_scale"]
        # Two-dimensional matrices avoid the O(n² × dimensions) tensor that
        # exhausted GPU memory with many input columns.
        a, b = X / longueurs, Y / longueurs
        distance2 = (a.square().sum(1)[:, None] + b.square().sum(1)[None, :]
                     - 2 * (a @ b.T)).clamp_min(0)
        pente = None
        if isinstance(self.signal_, Matern):
            # Évite la dérivée infinie de sqrt(0) sur la diagonale et les doublons.
            distance = distance2.clamp_min(1e-30).sqrt()
            if self.signal_.nu == 1.5:
                r = np.sqrt(3.0) * distance
                decroissance = (-r).exp()
                correlation = (1.0 + r) * decroissance
                if derivee:
                    pente = -1.5 * decroissance
            else:
                r = np.sqrt(5.0) * distance
                decroissance = (-r).exp()
                correlation = (1.0 + r + (5.0 / 3.0) * distance2) * decroissance
                if derivee:
                    pente = -(5.0 / 6.0) * (1.0 + r) * decroissance
        elif isinstance(self.signal_, RationalQuadratic):
            alpha = params["k1__k2__alpha"][0]
            base = 1.0 + distance2 / (2.0 * alpha)
            correlation = (-alpha * torch.log(base)).exp()
            if derivee:
                pente = -0.5 * correlation / base
                self._rq = (base, distance2)  # pour la dérivée en alpha
        else:
            correlation = (-0.5 * distance2).exp()
            if derivee:
                pente = -0.5 * correlation
        if derivee:
            return amplitude * correlation, amplitude * pente
        return amplitude * correlation

    def _factoriser(self, theta):
        params = self._parametres(theta)
        covariance = self._covariance_signal(self._X, self._X, params)
        covariance = covariance + (params["k2__noise_level"][0] + self.alpha) * self._identite
        try:
            chol = torch.linalg.cholesky(covariance)
        except torch.linalg.LinAlgError as exc:
            raise RuntimeError(
                "La covariance n'est pas définie positive en float64. "
                "Examiner les doublons, le bruit et le terme alpha."
            ) from exc
        coefficients = torch.cholesky_solve(self._y[:, None], chol)
        return chol, coefficients

    def _objectif(self, theta_numpy):
        """-log vraisemblance et gradient analytique en log-paramètres.

        d(-log L)/dθ = ½ Σ (K⁻¹ − ααᵀ) ∘ ∂K/∂θ. Une seule inversion à partir de
        Cholesky, puis des produits élément par élément : bien moins coûteux
        que la rétropropagation de Cholesky, surtout en float64 sur GPU.
        """
        theta = self._tensor(theta_numpy)
        params = self._parametres(theta)
        signal, pente = self._covariance_signal(self._X, self._X, params, derivee=True)
        bruit = params["k2__noise_level"][0]
        # En float32, petite stabilisation relative ajoutée à la diagonale.
        sigma2 = params["k1__k1__constant_value"][0]
        base_jitter = getattr(self, "_jitter", 0.0)

        if not torch.isfinite(signal).all():
            # NaN/inf in K: cholesky would also "fail", but the cause is different
            self._rq = None
            raise FloatingPointError(f"K non fini, theta (exp) = {np.exp(theta_numpy)}")

        chol = None
        for extra in (0.0, 1e-10, 1e-8, 1e-6):
            covariance = signal + (bruit + self.alpha + (base_jitter + extra) * sigma2) * self._identite
            chol, info = torch.linalg.cholesky_ex(covariance)
            if int(info) == 0:
                break
        else:
            # Point inacceptable : valeur énorme mais finie, L-BFGS-B fera marche arrière
            self._rq = None
            return 1e25, np.zeros(len(theta_numpy))
        del covariance
        coefficients = torch.cholesky_solve(self._y[:, None], chol)
        perte = (0.5 * (self._y[:, None] * coefficients).sum()
                 + torch.log(torch.diagonal(chol)).sum()
                 + 0.5 * len(self._y) * np.log(2.0 * np.pi))
        # W = K⁻¹ − ααᵀ (symétrique), calculée en place pour limiter la mémoire.
        W = torch.cholesky_inverse(chol)
        del chol
        W.sub_(coefficients @ coefficients.T)
        gradient = torch.zeros(len(theta), dtype=theta.dtype, device=theta.device)
        for nom, part in self._slices.items():
            if nom == "k1__k1__constant_value":
                gradient[part] = 0.5 * (W * signal).sum()
            elif nom == "k2__noise_level":
                gradient[part] = 0.5 * bruit * torch.diagonal(W).sum()
            elif nom == "k1__k2__length_scale":
                # ∂r²/∂log ℓ_d = −2 (x_d − x'_d)² / ℓ_d²
                M = W * pente
                a = self._X / params["k1__k2__length_scale"]
                par_entree = 2.0 * (M.sum(1) @ a.square()) - 2.0 * (a * (M @ a)).sum(0)
                gradient[part] = -par_entree if part.stop - part.start > 1 else -par_entree.sum()
                del M
            elif nom == "k1__k2__alpha":
                alpha = params["k1__k2__alpha"][0]
                base, distance2 = self._rq
                u = distance2 / (2.0 * alpha)
                derivee = signal * alpha * (u / base - torch.log(base))
                gradient[part] = 0.5 * (W * derivee).sum()
                del derivee, u
            else:
                raise ValueError("Hyperparamètre non pris en charge : " + nom)
        self._rq = None
        valeur = float(perte.cpu())
        grad = gradient.cpu().numpy().copy()
        if not np.isfinite(valeur) or not np.isfinite(grad).all():
            raise FloatingPointError("Objectif ou gradient non fini pendant l'apprentissage.")
        return valeur, grad

    def _recherche_float32(self, departs, bornes):
        """Tous les départs en float32 ; renvoie le meilleur point pour l'affinage float64.

        Liste vide si le float32 échoue partout (le calcul repart alors en float64).
        """
        X64, y64, I64 = self._X, self._y, self._identite
        resultats = []
        try:
            self._dtype = torch.float32
            self._X, self._y = X64.float(), y64.float()
            self._identite = torch.eye(len(X64), dtype=torch.float32, device=self.device_)
            self._fixes = {k: v.float() for k, v in self._fixes.items()}
            for depart in departs:
                for jitter in (1e-5, 1e-4, 1e-3):
                    self._jitter = jitter
                    try:
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore")
                            resultats.append(minimize(self._objectif, depart, method="L-BFGS-B", jac=True,
                                                      bounds=bornes, options={"maxiter": self.maxiter}))
                        break
                    except (RuntimeError, FloatingPointError):
                        continue
        finally:
            self._dtype, self._jitter = torch.float64, 0.0
            self._X, self._y, self._identite = X64, y64, I64
            self._fixes = {k: v.double() for k, v in self._fixes.items()}
        resultats = [r for r in resultats if np.isfinite(r.fun)]
        if not resultats:
            return []
        # Le float32 (stabilisé) ne voit pas les bruits très faibles des simulations
        # déterministes : on évalue en float64 (valeur seule, une factorisation) le
        # résultat float32, les départs d'origine et des variantes à bruit plus faible
        # et amplitude plus forte, puis l'affinage float64 part du meilleur.
        meilleur = min(resultats, key=lambda r: r.fun).x
        candidats = [meilleur] + [np.asarray(d, dtype=float) for d in departs]
        bruit = self._slices.get("k2__noise_level")
        amplitude = self._slices.get("k1__k1__constant_value")
        if bruit is not None:
            for niveau in np.linspace(meilleur[bruit][0], bornes[bruit][0, 0], 6)[1:]:
                for hausse in ((0.0, 2.0, 4.0, np.inf) if amplitude is not None else (0.0,)):
                    theta = meilleur.copy()
                    theta[bruit] = niveau
                    if amplitude is not None:
                        theta[amplitude] = np.minimum(theta[amplitude] + hausse, bornes[amplitude][:, 1])
                    candidats.append(theta)
        valeurs = [self._valeur(np.clip(c, bornes[:, 0], bornes[:, 1])) for c in candidats]
        return [np.clip(candidats[int(np.argmin(valeurs))], bornes[:, 0], bornes[:, 1])]

    def _valeur(self, theta_numpy):
        """-log vraisemblance seule (sans gradient) ; +inf si la covariance n'est pas définie positive."""
        with torch.no_grad():
            try:
                chol, coefficients = self._factoriser(self._tensor(theta_numpy))
            except RuntimeError:
                return np.inf
            valeur = float((0.5 * (self._y[:, None] * coefficients).sum()
                            + torch.log(torch.diagonal(chol)).sum()).cpu())
        return valeur if np.isfinite(valeur) else np.inf

    def fit(self, X, y):
        X = np.array(X, dtype=float, copy=True)
        y = np.array(y, dtype=float, copy=True)
        if X.ndim != 2 or y.ndim != 1 or len(X) != len(y) or X.size == 0:
            raise ValueError("X doit être (n_points, n_entrées) et y (n_points,).")
        if not np.isfinite(X).all() or not np.isfinite(y).all():
            raise ValueError("X et y doivent être finis.")
        self.device_ = choisir_device(self.device)
        self.n_features_in_ = X.shape[1]
        self.kernel_ = clone(self.kernel)
        self._preparer_noyau()
        self._X, self._y = self._tensor(X), self._tensor(y)
        self._identite = torch.eye(len(X), dtype=torch.float64, device=self.device_)
        theta_initial = self.kernel_.theta.copy()
        self.optimization_results_ = []
        if self.optimizer is not None and theta_initial.size:
            bornes = self.kernel_.bounds
            if not np.isfinite(bornes).all():
                raise ValueError("La recherche nécessite des bornes finies.")
            rng = np.random.RandomState(self.random_state)
            departs = [theta_initial] + [
                rng.uniform(bornes[:, 0], bornes[:, 1])
                for _ in range(self.n_restarts_optimizer)
            ]
            if self.precision == "mixed" and self.device_.type == "cuda":
                departs = self._recherche_float32(departs, bornes) or departs
            for depart in departs:
                resultat = minimize(
                    self._objectif, depart, method="L-BFGS-B", jac=True,
                    bounds=bornes, options={"maxiter": self.maxiter},
                )
                if not resultat.success:
                    warnings.warn(f"L-BFGS-B : {resultat.message}", ConvergenceWarning)
                self.optimization_results_.append(resultat)
            meilleur = min(self.optimization_results_, key=lambda r: r.fun)
            theta_final = meilleur.x
            self.log_marginal_likelihood_value_ = -float(meilleur.fun)
            self.kernel_ = self.kernel_.clone_with_theta(theta_final)
            proches = np.isclose(theta_final, bornes[:, 0]) | np.isclose(theta_final, bornes[:, 1])
            if proches.any():
                warnings.warn(
                    "Un ou plusieurs paramètres sont proches de leurs bornes : "
                    f"{self.kernel_}", ConvergenceWarning,
                )
        else:
            theta_final = theta_initial
        self._theta = self._tensor(theta_final)
        with torch.no_grad():
            self._chol, self._coefficients = self._factoriser(self._theta)
            if not self.optimization_results_:
                self.log_marginal_likelihood_value_ = -float((
                    0.5 * (self._y[:, None] * self._coefficients).sum()
                    + torch.log(torch.diagonal(self._chol)).sum()
                    + 0.5 * len(y) * np.log(2.0 * np.pi)
                ).cpu())
        # Ces tableaux ne servent plus une fois les hyperparamètres ajustés.
        del self._identite
        return self

    def predict(self, X, return_std=False, batch_size=512):
        if not hasattr(self, "_coefficients"):
            raise RuntimeError("Appeler fit avant predict.")
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[1] != self.n_features_in_ or not np.isfinite(X).all():
            raise ValueError(f"X doit être une matrice finie avec {self.n_features_in_} colonnes.")
        if not isinstance(batch_size, (int, np.integer)) or batch_size < 1:
            raise ValueError("batch_size doit être un entier >= 1.")
        if len(X) == 0:
            return (np.empty(0), np.empty(0)) if return_std else np.empty(0)
        moyennes, ecarts_types = [], []
        with torch.no_grad():
            params = self._parametres(self._theta)
            for debut in range(0, len(X), batch_size):
                points = self._tensor(X[debut:debut + batch_size])
                covariance = self._covariance_signal(points, self._X, params)
                moyennes.append((covariance @ self._coefficients).flatten().cpu().numpy())
                if return_std:
                    v = torch.linalg.solve_triangular(self._chol, covariance.T, upper=False)
                    variance = (params["k1__k1__constant_value"][0]
                                + params["k2__noise_level"][0] - v.square().sum(dim=0))
                    if (variance < -1e-8).any():
                        warnings.warn("Variance prédite négative : vérifier le conditionnement.")
                    ecarts_types.append(variance.clamp_min(0).sqrt().cpu().numpy())
        moyenne = np.concatenate(moyennes)
        return (moyenne, np.concatenate(ecarts_types)) if return_std else moyenne
