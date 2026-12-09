"""Modèles candidats (« templates ») d'une analyse : famille × noyau.

Chaque template sélectionné est évalué par la même validation croisée ; le
meilleur score de validation est livré, quelle que soit sa famille :
- GP : régression ou classification, avec incertitude ;
- KRR et SVR : régression seulement, sans incertitude (prédiction ponctuelle).
"""
from baselines import KRR_KERNELS, SVR_NAME
from structure import is_structure

GP_BASE = ['RBF (ARD)', 'Matérn 3/2 (ARD)', 'Matérn 5/2 (ARD)', 'RationalQuadratic (isotrope)']
GP_EXTENDED = ['Linéaire', 'Quadratique', 'Tendance linéaire + Matérn 3/2', 'RBF à deux échelles']
# Recherche compositionnelle (structure.py) : remplacée, sortie par sortie, par la structure trouvée.
STRUCTURE = 'Structure composée (recherche BIC)'
BASELINES = [*KRR_KERNELS.values(), SVR_NAME]
CATALOG = ([dict(name=n, family='GP', group='base') for n in GP_BASE]
           + [dict(name=n, family='GP', group='extended') for n in GP_EXTENDED]
           + [dict(name=STRUCTURE, family='GP', group='structure')]
           + [dict(name=n, family='KRR', group='base') for n in KRR_KERNELS.values()]
           + [dict(name=SVR_NAME, family='SVR', group='base')])
FAMILIES = {entry['name']: entry['family'] for entry in CATALOG}


def family(name):
    return 'GP' if is_structure(name) else FAMILIES.get(name, 'GP')


def default_templates(kernel_search='base'):
    """Sans choix explicite : noyaux GP de la recherche demandée, plus KRR et SVR."""
    return GP_BASE + (GP_EXTENDED if kernel_search == 'extended' else []) + BASELINES


def normalize_templates(options, types=None):
    """Valide options['templates'] (ordre du catalogue) et aligne kernel_search ; renvoie la liste."""
    chosen = options.get('templates')
    if chosen is None:
        chosen = default_templates(options.get('kernel_search', 'base'))
    if (not isinstance(chosen, list) or not chosen or any(not isinstance(n, str) or n not in FAMILIES for n in chosen)
            or len(set(chosen)) != len(chosen)):
        raise ValueError('Choisissez au moins un modèle candidat parmi la liste proposée.')
    ordered = [e['name'] for e in CATALOG if e['name'] in chosen]
    options['templates'] = ordered
    # Les noyaux GP élargis passent par la recherche « extended » (bornes, CPU).
    options['kernel_search'] = 'extended' if any(n in GP_EXTENDED for n in ordered) else 'base'
    if STRUCTURE in ordered and options.get('device', 'cpu') != 'cpu':
        raise ValueError('La recherche de structure composée nécessite le CPU.')
    if types is not None:
        categorical = [t for t in options.get('targets', []) if types.get(t) == 'categorical']
        if categorical and not any(family(n) == 'GP' for n in ordered):
            raise ValueError('Les sorties catégorielles (' + ', '.join(categorical) + ') demandent au moins un noyau GP : '
                             'KRR et SVR ne font que de la régression.')
    return ordered
