"""Recherche compositionnelle de la structure du noyau GP.

Stratégie de Duvenaud et al. (2013), « Structure Discovery in Nonparametric
Regression through Compositional Kernel Search » (Kernel Cookbook, dépôt
gp-structure-search de J. R. Lloyd) :

- noyaux de base appliqués chacun à UNE entrée : SE (exponentielle quadratique),
  LIN (linéaire), PER (périodique), RQ (rationnel quadratique) ; une entrée
  catégorielle (bloc one-hot) n'a que SE ;
- grammaire : à partir du meilleur noyau S, on essaie
      S → S + B   (nouveau terme additif)
      S → S × B   (un terme multiplié par un noyau de base)
      B → B'      (un noyau de base remplacé par un autre sur la même entrée)
- chaque candidat est ajusté (maximum de vraisemblance marginale) et noté par
      BIC = −2 log p(y | θ) + |θ| log n ;
  on garde le plus petit BIC et on recommence, jusqu'à ce qu'il ne baisse plus
  ou que la profondeur maximale soit atteinte.

Forme du noyau : Σ_termes σ_t² Π_facteurs B(z_d) + σ_n² δ (le bruit est retiré
en classification, comme pour la banque fixe).

Le nom « Structure : SE(1) × PER(2) + LIN(1) » (numéros des entrées à partir
de 1) suffit à reconstruire le noyau à chaque étape de l'étude.
"""
import re

import numpy as np
from sklearn.gaussian_process.kernels import (ConstantKernel, DotProduct, ExpSineSquared, Hyperparameter, Kernel,
                                              RationalQuadratic, RBF, WhiteKernel)

from models import DEFAULT_BOUNDS

PREFIX = 'Structure : '
BASES = ('SE', 'LIN', 'PER', 'RQ')
BASE_LABELS = {'SE': 'exponentielle quadratique', 'LIN': 'linéaire', 'PER': 'périodique', 'RQ': 'rationnelle quadratique'}
# Période en unités standardisées : au-delà de ~20 écarts-types, plus rien de périodique n'est visible.
PERIOD_BOUNDS = (5e-2, 2e1)
MAX_FACTORS = 3
_FACTOR = re.compile(r'(SE|LIN|PER|RQ)\((\d+)\)$')


class Projection(Kernel):
    """Noyau appliqué à quelques colonnes seulement (une entrée, ou le bloc one-hot d'une catégorie)."""

    def __init__(self, kernel, columns):
        self.kernel = kernel
        self.columns = columns

    def get_params(self, deep=True):
        params = dict(kernel=self.kernel, columns=self.columns)
        if deep:
            params.update(('kernel__' + k, v) for k, v in self.kernel.get_params().items())
        return params

    @property
    def hyperparameters(self):
        return [Hyperparameter('kernel__' + h.name, h.value_type, h.bounds, h.n_elements) for h in self.kernel.hyperparameters]

    @property
    def theta(self):
        return self.kernel.theta

    @theta.setter
    def theta(self, theta):
        self.kernel.theta = theta

    @property
    def bounds(self):
        return self.kernel.bounds

    def _select(self, X):
        return None if X is None else np.asarray(X)[:, list(self.columns)]

    def __call__(self, X, Y=None, eval_gradient=False):
        return self.kernel(self._select(X), self._select(Y), eval_gradient)

    def diag(self, X):
        return self.kernel.diag(self._select(X))

    def is_stationary(self):
        return self.kernel.is_stationary()

    @property
    def requires_vector_input(self):
        return True

    def __eq__(self, other):
        return type(self) is type(other) and tuple(self.columns) == tuple(other.columns) and self.kernel == other.kernel

    def __repr__(self):
        return f'{self.kernel}[z{",".join(str(c + 1) for c in self.columns)}]'


# ---------------------------------------------------------------- noms et structures
def is_structure(name):
    return isinstance(name, str) and name.startswith(PREFIX)


def canonical(terms):
    """Terme = facteurs triés ; structure = termes triés (S + B et B + S sont le même candidat)."""
    return tuple(sorted(tuple(sorted(term)) for term in terms))


def structure_name(terms):
    return PREFIX + ' + '.join(' × '.join(f'{b}({i + 1})' for b, i in term) for term in canonical(terms))


def parse(name):
    """Structure ((base, entrée), …) d'un nom produit par structure_name ; ValueError sinon."""
    if not is_structure(name):
        raise ValueError('Nom de structure de noyau invalide.')
    terms = []
    for text in name[len(PREFIX):].split(' + '):
        term = []
        for factor in text.split(' × '):
            match = _FACTOR.match(factor.strip())
            if not match or int(match.group(2)) < 1:
                raise ValueError('Nom de structure de noyau invalide : ' + name)
            term.append((match.group(1), int(match.group(2)) - 1))
        terms.append(tuple(term))
    return canonical(terms)


def input_groups(schema):
    """Colonnes encodées de chaque entrée (schéma d'un InputEncoder ajusté)."""
    groups, start = [], 0
    for entry in schema:
        width = len(entry['categories']) if entry['type'] == 'categorical' else 1
        groups.append(tuple(range(start, start + width)))
        start += width
    return groups


def allowed_bases(schema):
    return [('SE',) if entry['type'] == 'categorical' else BASES for entry in schema]


# ---------------------------------------------------------------- noyaux
def _start(bounds):
    return float(np.clip(1., *bounds))


def base_kernel(base, bounds):
    length = bounds['length']
    if base == 'SE':
        return RBF(_start(length), length)
    if base == 'LIN':
        return DotProduct(_start(bounds['linear']), bounds['linear'])
    if base == 'PER':
        return ExpSineSquared(_start(length), 1., length, PERIOD_BOUNDS)
    if base == 'RQ':
        return RationalQuadratic(_start(length), _start(bounds['alpha']), length, bounds['alpha'])
    raise ValueError('Noyau de base inconnu : ' + str(base))


def structure_kernel(name_or_terms, schema, bounds=None, noise=True):
    """Noyau neuf : Σ σ_t² Π B(z_d) (+ bruit blanc)."""
    bounds = dict(DEFAULT_BOUNDS, **(bounds or {}))
    terms = parse(name_or_terms) if isinstance(name_or_terms, str) else canonical(name_or_terms)
    groups = input_groups(schema)
    total = None
    for term in terms:
        product = ConstantKernel(_start(bounds['signal']), bounds['signal'])
        for base, i in term:
            if i >= len(groups):
                raise ValueError('La structure du noyau désigne une entrée absente du modèle.')
            if schema[i]['type'] == 'categorical' and base != 'SE':
                raise ValueError('Une entrée catégorielle n’accepte que le noyau SE.')
            product = product * Projection(base_kernel(base, bounds), groups[i])
        total = product if total is None else total + product
    if not noise:
        return total
    return total + WhiteKernel(float(np.clip(1e-2, *bounds['noise'])), bounds['noise'])


# ---------------------------------------------------------------- grammaire
def expand(terms, bases):
    """Voisins de terms par S → S + B, S → S × B et B → B' (déjà canoniques, sans doublon)."""
    singles = [(b, i) for i, allowed in enumerate(bases) for b in allowed]
    found = []
    for factor in singles:
        found.append(terms + ((factor,),))
    for t, term in enumerate(terms):
        others = terms[:t] + terms[t + 1:]
        if len(term) < MAX_FACTORS:
            for factor in singles:
                # SE × SE sur la même entrée n'est qu'un SE de longueur différente (idem RQ, PER).
                if factor in term and factor[0] != 'LIN':
                    continue
                found.append(others + (term + (factor,),))
        for f, (base, i) in enumerate(term):
            for other in bases[i]:
                if other != base:
                    found.append(others + (term[:f] + ((other, i),) + term[f + 1:],))
    return list(dict.fromkeys(canonical(c) for c in found if canonical(c) != canonical(terms)))


def bic(log_likelihood, parameters, points):
    return float(-2 * log_likelihood + parameters * np.log(points))


def score_task(categorical, kernel, X, y, restarts):
    """BIC d'un candidat ajusté ; inf si l'ajustement échoue (matrice non définie, etc.)."""
    from fitting import fit_model, fitted_kernels, log_likelihood
    try:
        model, _, _ = fit_model(categorical, kernel, X, y, restarts, 'cpu')
        parameters = sum(len(k.theta) for k in fitted_kernels(model))
        value = bic(log_likelihood(model), parameters, len(X))
    except Exception:
        return float('inf')
    return value if np.isfinite(value) else float('inf')


def search(X, y, schema, categorical, bounds, depth, restarts, progress=None, label=''):
    """Meilleure structure par BIC ; renvoie (nom, étapes).

    X : entrées encodées (colonnes de schema), y : sortie (réelle ou classes).
    progress(avancement, détail) est appelé après chaque candidat ajusté (avancement de 0 à 1,
    la profondeur maximale comptant pour 1).
    """
    from fitting import run_tasks
    bases = allowed_bases(schema)
    current, best, steps, seen = (), float('inf'), [], set()
    for level in range(1, depth + 1):
        candidates = ([canonical(((factor,),)) for i, allowed in enumerate(bases) for factor in ((b, i) for b in allowed)]
                      if not current else expand(current, bases))
        candidates = [c for c in candidates if c not in seen]
        seen.update(candidates)
        if not candidates:
            break
        tasks = [(categorical, structure_kernel(c, schema, bounds, noise=not categorical), X, y, restarts) for c in candidates]
        done = (lambda n, level=level, total=len(tasks): progress((level - 1 + n / total) / depth,
                                                                  f'{label}profondeur {level}/{depth} · {n}/{total} candidats')) if progress else None
        scores = run_tasks(score_task, tasks, 'cpu', done, len(X))
        index = int(np.argmin(scores))
        if not np.isfinite(scores[index]) or scores[index] >= best:
            break
        current, best = candidates[index], scores[index]
        runner_up = sorted(s for s in scores if np.isfinite(s))[1:2]
        steps.append(dict(depth=level, kernel=structure_name(current), bic=best, candidates=len(candidates),
                          margin=float(runner_up[0] - best) if runner_up else None))
    if not current:
        raise ValueError('La recherche de structure n’a pu ajuster aucun noyau candidat.')
    return structure_name(current), steps
