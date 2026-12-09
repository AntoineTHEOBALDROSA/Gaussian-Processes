"""Modèles extraits de V1.ipynb ; normalisation et noyaux conservés.
Le backend GPU optionnel provient de V1_GPU.ipynb.
"""
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, RBF, Matern, RationalQuadratic, WhiteKernel, DotProduct
seed = 2025

class GPRWrapper:
    """
    gère automatiquement la normalisation de l'entrée / sortie
    """
    def __init__(self, kernel, n_restarts=10, device="cpu"):
        self.device = device
        self.kernel = kernel
        self.n_restarts = n_restarts
        self.scaler_x = StandardScaler()

    def fit(self, X, y):
        # Normalisation des entrées 
        X_scaled = self.scaler_x.fit_transform(X)

        # Centrage et réduction de la sortie (y)
        self.y_mean = float(y.mean())
        self.y_std = float(y.std()) if float(y.std()) > 0 else 1.0
        y_scaled = (y - self.y_mean) / self.y_std

        # Optimisation des hyperparamètres par maximisation de la log-vraisemblance marginale.
        regressor = GaussianProcessRegressor
        extra = {}
        if self.device == "cuda":
            from gpu_model import TorchGaussianProcessRegressor
            regressor = TorchGaussianProcessRegressor
            extra["device"] = "cuda"
        self.model = regressor(
            **extra,
            kernel=self.kernel,
            normalize_y=False,
            # n_restarts=None : hyperparamètres fixés (aucune optimisation), pour les gros jeux.
            optimizer=None if self.n_restarts is None else "fmin_l_bfgs_b" if self.device != "cuda" else "L-BFGS-B",
            n_restarts_optimizer=self.n_restarts or 0,
            random_state=seed
        ).fit(X_scaled, y_scaled)

        return self

    def predict(self, X, return_std=False):
        """Prédit après fit, avec retour dans les unités originales de y.

        X : un point [x1, ..., xp] ou une matrice (n_points, p).
        En 1D, passer [[x1], [x2], ...] pour plusieurs points.
        return_std=False : tableau des moyennes (n_points,).
        return_std=True : tuple (moyennes, écarts-types), deux tableaux.
        """
        # Réutilise les statistiques du train ; aucun réapprentissage ici.
        X_scaled = self.scaler_x.transform(np.atleast_2d(X))
        if return_std:
            mean_scaled, std_scaled = self.model.predict(X_scaled, return_std=True)
            # Une translation change la moyenne, mais pas l’écart-type.
            return mean_scaled * self.y_std + self.y_mean, std_scaled * self.y_std

        mean_scaled = self.model.predict(X_scaled)
        return mean_scaled * self.y_std + self.y_mean

# Bornes par défaut de chaque famille d'hyperparamètres (espace standardisé).
DEFAULT_BOUNDS = dict(length=(1e-2, 1e3), signal=(1e-3, 1e3), noise=(1e-8, 1e0), alpha=(1e-3, 1e3), linear=(1e-3, 1e3))
BOUND_LIMITS = (1e-12, 1e12)


def bound_group(parameter):
    """Famille de bornes d'un hyperparamètre scikit-learn (k1__k2__length_scale -> length)."""
    name = parameter.split('__')[-1]
    return {'length_scale': 'length', 'noise_level': 'noise', 'alpha': 'alpha',
            'sigma_0': 'linear', 'constant_value': 'signal'}.get(name)


def _valid_pair(pair):
    return (isinstance(pair, (list, tuple)) and len(pair) == 2
            and not any(isinstance(v, bool) or not isinstance(v, (float, int)) for v in pair)
            and np.isfinite(pair).all() and BOUND_LIMITS[0] <= pair[0] < pair[1] <= BOUND_LIMITS[1])


def search_options(options):
    """(recherche, bornes) ; bornes = {famille: (min, max)} complété par les valeurs par défaut."""
    mode = options.get('kernel_search', 'base')
    if mode not in ('base', 'extended'):
        raise ValueError('Choisissez une recherche de noyaux simple ou élargie.')
    if mode == 'extended' and options.get('device') != 'cpu':
        raise ValueError('La recherche élargie de noyaux nécessite le CPU.')
    bounds = dict(DEFAULT_BOUNDS)
    if 'length_bounds' in options:  # ancien réglage, toujours accepté
        if not _valid_pair(options['length_bounds']):
            raise ValueError('Les bornes des longueurs doivent être positives, croissantes et comprises entre 10⁻¹² et 10¹².')
        bounds['length'] = tuple(options['length_bounds'])
    custom = options.get('kernel_bounds')
    if custom is not None:
        if not isinstance(custom, dict) or any(k not in DEFAULT_BOUNDS or not _valid_pair(v) for k, v in custom.items()):
            raise ValueError('Bornes des hyperparamètres invalides : chaque paire doit être croissante et comprise entre 10⁻¹² et 10¹².')
        bounds.update({k: tuple(v) for k, v in custom.items()})
    return mode, bounds


def noyaux_candidats(n_dim, extended=False, bounds=None):
    """Nouveaux objets à chaque appel : amplitude × signal + bruit.

    bounds : {famille: (min, max)} ou, pour compatibilité, la seule paire des longueurs.
    """
    if bounds is None or isinstance(bounds, (list, tuple)):
        bounds = dict(DEFAULT_BOUNDS, **({} if bounds is None else {'length': tuple(bounds)}))
    else:
        bounds = dict(DEFAULT_BOUNDS, **bounds)
    length_bounds, signal, linear = bounds['length'], bounds['signal'], bounds['linear']
    initial = float(np.clip(1., *length_bounds))
    start = lambda b: float(np.clip(1., *b))
    signaux = {
        "RBF (ARD)": RBF(np.full(n_dim, initial), length_bounds),
        "Matérn 3/2 (ARD)": Matern(np.full(n_dim, initial), length_bounds, nu=1.5),
        "Matérn 5/2 (ARD)": Matern(np.full(n_dim, initial), length_bounds, nu=2.5),
        "RationalQuadratic (isotrope)": RationalQuadratic(
            length_scale=initial, alpha=start(bounds['alpha']),
            length_scale_bounds=length_bounds, alpha_bounds=bounds['alpha']
        ),
    }
    if extended:
        signaux.update({
            'Linéaire': DotProduct(start(linear), linear),
            'Quadratique': DotProduct(start(linear), linear) ** 2,
            'Tendance linéaire + Matérn 3/2': DotProduct(start(linear), linear)
                + Matern(np.full(n_dim, initial), length_bounds, nu=1.5),
            'RBF à deux échelles': RBF(np.full(n_dim, initial),length_bounds)
                + ConstantKernel(start(signal), signal)*RBF(np.full(n_dim,float(np.clip(10.,*length_bounds))),length_bounds),
        })
    noise = bounds['noise']
    return {
        nom: ConstantKernel(start(signal), signal) * signal_kernel
             + WhiteKernel(float(np.clip(1e-2, *noise)), noise)
        for nom, signal_kernel in signaux.items()
    }


def projections(kernel, prefix=''):
    """{préfixe d'hyperparamètre: colonnes} des noyaux restreints à une entrée (structure composée)."""
    if hasattr(kernel, 'columns') and hasattr(kernel, 'kernel'):
        return {prefix + 'kernel__': tuple(kernel.columns)}
    found = {}
    for name in ('k1', 'k2', 'kernel'):
        child = getattr(kernel, name, None)
        if child is not None and hasattr(child, 'hyperparameters'):
            found.update(projections(child, prefix + name + '__'))
    return found


def _input_label(features, columns):
    """Nom de l'entrée d'un bloc de colonnes (« Matière = acier » -> « Matière » pour un bloc one-hot)."""
    names = [features[c] for c in columns if c < len(features)]
    if len(names) > 1:
        return names[0].rsplit(' = ', 1)[0]
    return names[0] if names else '?'


def bound_diagnostics(kernel, features):
    records, offset = [], 0
    restricted = projections(kernel)
    for hp in kernel.hyperparameters:
        if hp.fixed:
            continue
        for index in range(hp.n_elements):
            theta = kernel.theta[offset]
            lower, upper = kernel.bounds[offset]
            tolerance = max(1e-5, .001 * (upper-lower))
            hit = 'lower' if theta-lower <= tolerance else 'upper' if upper-theta <= tolerance else None
            owner = next((c for p, c in restricted.items() if hp.name.startswith(p)), None)
            if owner is not None:  # noyau d'une seule entrée
                label = {'length_scale': 'Longueur', 'periodicity': 'Période', 'sigma_0': 'Paramètre linéaire',
                         'alpha': 'Mélange des échelles'}.get(hp.name.split('__')[-1], hp.name) + ' · ' + _input_label(features, owner)
            elif hp.name.endswith('length_scale'):
                label = 'Longueur de ' + features[index] if hp.n_elements == len(features) else 'Longueur commune'
            else:
                label = {'constant_value':'Variance du signal', 'noise_level':'Variance du bruit',
                         'sigma_0':'Paramètre linéaire', 'alpha':'Mélange des échelles'}.get(hp.name.split('__')[-1], hp.name)
            explanation = ''
            if hit:
                if hp.name.endswith('noise_level') and hit == 'lower':
                    explanation = 'Bruit très faible : cela peut être normal pour une simulation déterministe.'
                elif hp.name.endswith('length_scale') and hit == 'upper':
                    explanation = 'Variation très lente selon cette entrée, ou borne trop basse. À départager par validation.'
                else:
                    explanation = 'Essayer une borne différente puis comparer les erreurs de validation, sans choisir sur le test final.'
            records.append(dict(name=label, parameter=hp.name, group=bound_group(hp.name), value=float(np.exp(theta)),
                                lower=float(np.exp(lower)), upper=float(np.exp(upper)), hit=hit, explanation=explanation))
            offset += 1
    return records
