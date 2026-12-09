"""Formule du noyau retenu (TeX rendu par KaTeX) et bornes des hyperparamètres.

Les modèles TeX sont fixes : les noms de colonnes importés ne deviennent jamais du TeX.
"""
import re

from structure import is_structure, parse
from .fmt import bound

DEFAULT_BOUNDS = {'length': [1e-2, 1e3], 'signal': [1e-3, 1e3], 'noise': [1e-8, 1], 'alpha': [1e-3, 1e3], 'linear': [1e-3, 1e3]}
GROUP_LABELS = {'length': 'Longueurs de corrélation', 'signal': 'Variance du signal', 'noise': 'Variance du bruit',
                'alpha': 'Paramètre α', 'linear': 'Paramètre linéaire σ₀'}
LIMITS, FACTOR = (1e-12, 1e12), 100
PALETTE = {'signal': '#7c3eac', 'noise': '#bd4b32', 'length0': '#167b78', 'length1': '#2374ad', 'alpha': '#96630e', 'linear': '#4e62a6', 'mix': '#a14c83'}


# ---------------------------------------------------------------- bornes
def bound_group(parameter):
    name = str(parameter).split('__')[-1]
    return {'length_scale': 'length', 'noise_level': 'noise', 'alpha': 'alpha', 'sigma_0': 'linear', 'constant_value': 'signal'}.get(name)


def bounds_of(result):
    result = result or {}
    stored = result.get('kernel_bounds') or {}
    return {k: [float(x) for x in (stored.get(k) or (k == 'length' and result.get('length_bounds')) or v)] for k, v in DEFAULT_BOUNDS.items()}


def bound_hits(result):
    """Paramètres appris contre une borne : diagnostics de toutes les sorties et classes, et messages de l'optimiseur."""
    hits = []
    for output in result.get('outputs') or [result]:
        lists = [output.get('bound_diagnostics') or []] + [v.get('bound_diagnostics') or [] for v in output.get('kernel_variants') or []]
        for d in (d for items in lists for d in items):
            group = d.get('group') or bound_group(d.get('parameter'))
            if d.get('hit') and group:
                hits.append((group, d['hit']))
    for message in result.get('warnings') or []:
        match = re.search(r'parameter (\S+) is close to the specified (lower|upper) bound', message)
        group = match and bound_group(match.group(1))
        if group:
            hits.append((group, match.group(2)))
    return list(dict.fromkeys(hits))


def proposed_bounds(result):
    current = bounds_of(result)
    proposal = {k: list(v) for k, v in current.items()}
    changes = []
    for group, side in bound_hits(result):
        i = 0 if side == 'lower' else 1
        value = max(LIMITS[0], current[group][0] / FACTOR) if side == 'lower' else min(LIMITS[1], current[group][1] * FACTOR)
        if value != proposal[group][i]:
            proposal[group][i] = value
            changes.append(dict(label=GROUP_LABELS[group], side='minimale' if side == 'lower' else 'maximale',
                                before=bound(current[group][i]), after=bound(value)))
    return proposal, changes


def custom_bounds(bounds):
    """Bornes complètes si elles diffèrent des valeurs par défaut, sinon None."""
    if not bounds:
        return None
    full = bounds_of({'kernel_bounds': bounds})
    return full if any(full[k] != DEFAULT_BOUNDS[k] for k in full) else None


def bounds_text(bounds):
    return ' ; '.join(f'{GROUP_LABELS[k]} {bound(v[0])} – {bound(v[1])}' for k, v in bounds.items() if v != DEFAULT_BOUNDS[k])


# ---------------------------------------------------------------- formules
def term(group, tex):
    return rf'\htmlClass{{kernel-term term-{group}}}{{\color{{{PALETTE[group]}}}{{{tex}}}}}'


def point_kernel_math(result):
    """KRR / SVR livrée : prédicteur à noyau ARD, sans amplitude ni bruit de GP."""
    name, diagnostics = result['kernel'], result.get('bound_diagnostics') or []
    ell, alpha, c, eps = term('length0', r'\ell_d'), term('alpha', r'\alpha'), term('linear', 'C'), term('mix', r'\varepsilon')
    k = r"k(\mathbf z,\mathbf z')=\left(1+\sqrt{3}r\right)e^{-\sqrt{3}r}" if 'Matérn' in name else r"k(\mathbf z,\mathbf z')=e^{-r^2/2}"
    if result.get('type') == 'categorical':
        return class_kernel_math(name, diagnostics, k, ell, alpha, c)
    if name.startswith('SVR'):
        formula = r'f(\mathbf z)=\sum_{i\in\mathrm{SV}}\beta_i\,k(\mathbf z,\mathbf z_i)+b'
    else:
        formula = r'f(\mathbf z)=\sum_{i}c_i\,k(\mathbf z,\mathbf z_i),\quad\mathbf c=\left(K+' + alpha + r'I\right)^{-1}\mathbf y'
    definitions = [k, r"r^2=\sum_{d=1}^{D}\left(\frac{z_d-z'_d}{" + ell + r'}\right)^2']
    if name.startswith('SVR'):
        definitions.append(r'\min\ \tfrac12\lVert f\rVert^2+' + c + r'\sum_i\max\left(0,\lvert y_i-f(\mathbf z_i)\rvert-' + eps + r'\right)')
    parameters, index = [], 0
    for d in diagnostics:
        if d['parameter'] == 'length_scale':
            index += 1
            parameters.append({**d, 'group': 'length0', 'symbol': rf'\ell_{{{index}}}'})
        elif d['parameter'] == 'alpha':
            parameters.append({**d, 'group': 'alpha', 'symbol': r'\alpha'})
        elif d['parameter'] == 'C':
            parameters.append({**d, 'group': 'linear', 'symbol': 'C'})
        else:
            parameters.append({**d, 'group': 'mix', 'symbol': r'\varepsilon'})
    return formula, definitions, parameters


def kernel_math(result, variant_index=0):
    """(formule, définitions, paramètres) du noyau retenu ; chaque paramètre a un groupe de couleur et un symbole TeX."""
    if result.get('family') and result['family'] != 'GP':
        return point_kernel_math(result)
    variants = result.get('kernel_variants') or []
    variant = variants[variant_index] if 0 <= variant_index < len(variants) else None
    diagnostics, name = (variant or {}).get('bound_diagnostics') or result.get('bound_diagnostics') or [], result['kernel']
    if is_structure(name):
        return structure_math(result, name, diagnostics)
    length_groups = list(dict.fromkeys(d['parameter'] for d in diagnostics if d['parameter'].endswith('length_scale')))
    if not length_groups and name not in ('Linéaire', 'Quadratique'):
        length_groups.append('length-default')
        if name == 'RBF à deux échelles':
            length_groups.append('length-second')
    constants = list(dict.fromkeys(d['parameter'] for d in diagnostics if d['parameter'].endswith('constant_value')))

    def length_symbol(g, index=None):
        return r'\ell' + (f'^{{({g + 1})}}' if len(length_groups) > 1 else '') + ('' if index is None else f'_{{{index}}}')

    def distance(g):
        records = [d for d in diagnostics if d['parameter'] == length_groups[g]]
        ell = term(f'length{g}', length_symbol(g, 'd' if len(records) > 1 else None))
        if len(records) == 1:
            return r'\frac{\lVert\mathbf z_i-\mathbf z_j\rVert^2}{' + ell + '^2}'
        return r'\sum_{d=1}^{D}\left(\frac{z_{id}-z_{jd}}{' + ell + r'}\right)^2'

    def r(g):
        return f'r_{{{g + 1},ij}}' if name == 'RBF à deux échelles' else 'r_{ij}'

    def matern(g, nu):
        if nu == 3:
            return rf'\left(1+\sqrt{{3}}{r(g)}\right)e^{{-\sqrt{{3}}{r(g)}}}'
        return rf'\left(1+\sqrt{{5}}{r(g)}+\frac{{5{r(g)}^2}}{{3}}\right)e^{{-\sqrt{{5}}{r(g)}}}'

    dot = r'\left(' + term('linear', r'\sigma_0') + r'^2+\mathbf z_i^{\mathsf T}\mathbf z_j\right)'
    if name == 'Linéaire':
        signal = dot
    elif name == 'Quadratique':
        signal = dot + '^2'
    elif name == 'Tendance linéaire + Matérn 3/2':
        signal = r'\left[' + dot + '+' + matern(0, 3) + r'\right]'
    elif name == 'RBF à deux échelles':
        signal = rf'\left[e^{{-{r(0)}^2/2}}+' + term('mix', r'\rho^2') + rf'e^{{-{r(1)}^2/2}}\right]'
    elif name.startswith('Matérn 3/2'):
        signal = matern(0, 3)
    elif name.startswith('Matérn 5/2'):
        signal = matern(0, 5)
    elif name.startswith('RationalQuadratic'):
        alpha = term('alpha', r'\alpha')
        signal = r'\left(1+\frac{r_{ij}^2}{2' + alpha + r'}\right)^{-' + alpha + '}'
    else:
        signal = r'e^{-r_{ij}^2/2}'
    noise = '+' + term('noise', r'\sigma_n^2\delta_{ij}') if result.get('type') != 'categorical' else ''
    formula = 'k_{ij}=' + term('signal', r'\sigma_f^2') + r'\,' + signal + noise
    # Sans diagnostics (anciennes archives), les groupes par défaut gardent la forme de la famille.
    definitions = [f'{r(g)}^2=' + distance(g) for g in range(len(length_groups))]
    occurrence, parameters = {}, []
    for d in diagnostics:
        p = d['parameter']
        if p.endswith('length_scale'):
            g = length_groups.index(p)
            index = occurrence.get(p, 0) + 1
            occurrence[p] = index
            group = f'length{g}'
            symbol = length_symbol(g, index if sum(v['parameter'] == p for v in diagnostics) > 1 else None)
        elif p.endswith('noise_level'):
            group, symbol = 'noise', r'\sigma_n^2'
        elif p.endswith('sigma_0'):
            group, symbol = 'linear', r'\sigma_0'
        elif p.endswith('alpha'):
            group, symbol = 'alpha', r'\alpha'
        else:
            group = 'mix' if constants.index(p) > 0 else 'signal'
            symbol = r'\rho^2' if group == 'mix' else r'\sigma_f^2'
        label = ('Variance relative de la seconde échelle' if group == 'mix'
                 else f'{d["name"]} · échelle {int(group[6:]) + 1}' if group.startswith('length') and len(length_groups) > 1 else d['name'])
        parameters.append({**d, 'name': label, 'group': group, 'symbol': symbol})
    return formula, definitions, parameters


# ---------------------------------------------------------------- structure composée
STRUCTURE_DEFINITIONS = {
    'SE': r"\mathrm{SE}(z_d;\ell)=\exp\left(-\frac{(z_{id}-z_{jd})^2}{2\ell^2}\right)",
    'LIN': r"\mathrm{LIN}(z_d;\sigma_0)=\sigma_0^2+z_{id}\,z_{jd}",
    'PER': r"\mathrm{PER}(z_d;\ell,p)=\exp\left(-\frac{2\sin^2\left(\pi\lvert z_{id}-z_{jd}\rvert/p\right)}{\ell^2}\right)",
    'RQ': r"\mathrm{RQ}(z_d;\ell,\alpha)=\left(1+\frac{(z_{id}-z_{jd})^2}{2\alpha\ell^2}\right)^{-\alpha}",
}
# Paramètres de chaque noyau de base, dans l'ordre de scikit-learn (alphabétique).
STRUCTURE_PARAMETERS = {'SE': ['length_scale'], 'LIN': ['sigma_0'], 'PER': ['length_scale', 'periodicity'], 'RQ': ['alpha', 'length_scale']}
STRUCTURE_SYMBOLS = {'length_scale': ('length0', r'\ell_{%s}'), 'sigma_0': ('linear', r'\sigma_{0,%s}'), 'periodicity': ('mix', 'p_{%s}'),
                     'alpha': ('alpha', r'\alpha_{%s}')}


def structure_math(result, name, diagnostics):
    """Σ_t σ_t² Π B(z_d) + σ_n² δ, un indice par facteur ; mêmes couleurs que la banque fixe."""
    terms = parse(name)
    inputs = [e['name'] for e in result.get('input_schema') or []]
    parts, expected, k = [], [], 0
    for t, product in enumerate(terms, 1):
        sigma = r'\sigma_{' + str(t) + '}^2'
        expected.append(('constant_value', 'signal', sigma, f'Variance du terme {t}'))
        factors = []
        for base, i in product:
            k += 1
            symbols = []
            for p in STRUCTURE_PARAMETERS[base]:
                group, symbol = STRUCTURE_SYMBOLS[p]
                symbols.append((p, group, symbol % k))
            shown = sorted(symbols, key=lambda x: x[0] != 'length_scale')  # ℓ d'abord dans la formule
            factors.append(rf'\mathrm{{{base}}}\left(z_{{{i + 1}}};' + ','.join(term(g, sym) for _, g, sym in shown) + r'\right)')
            source = inputs[i] if i < len(inputs) else f'entrée {i + 1}'
            expected.extend((p, g, sym, None, f'{base}({i + 1}) · {source}') for p, g, sym in symbols)
        parts.append(term('signal', sigma) + r'\,' + r'\,'.join(factors))
    noise = '+' + term('noise', r'\sigma_n^2\delta_{ij}') if result.get('type') != 'categorical' else ''
    formula = 'k_{ij}=' + '+'.join(parts) + noise
    used = list(dict.fromkeys(base for product in terms for base, _ in product))
    definitions = [STRUCTURE_DEFINITIONS[b] for b in used]
    if result.get('type') != 'categorical':
        expected.append(('noise_level', 'noise', r'\sigma_n^2', 'Variance du bruit'))
    parameters = []
    if len(expected) == len(diagnostics) and all(d['parameter'].endswith(e[0]) for d, e in zip(diagnostics, expected)):
        for d, e in zip(diagnostics, expected):
            label = e[3] or (d['name'].split(' · ')[0] + ' · ' + e[4])
            parameters.append({**d, 'name': label, 'group': e[1], 'symbol': e[2]})
    else:  # ordre inattendu (ancienne archive) : libellés bruts
        for d in diagnostics:
            group, symbol = STRUCTURE_SYMBOLS.get(d['parameter'].split('__')[-1], ('signal', r'\sigma^2'))
            symbol = symbol.replace('%s', 'k')
            if d['parameter'].endswith('noise_level'):
                group, symbol = 'noise', r'\sigma_n^2'
            parameters.append({**d, 'group': group, 'symbol': symbol})
    return formula, definitions, parameters


def class_kernel_math(name, diagnostics, k, ell, alpha, c):
    """KRR (un contre tous) ou SVM de classification : scores par classe, puis softmax à température."""
    temperature = term('mix', 'T')
    if name.startswith('SVM'):
        score = r'f_c(\mathbf z)=\sum_{i\in\mathrm{SV}_c}\beta_{ic}\,k(\mathbf z,\mathbf z_i)+b_c'
        extra = r'\min\ \tfrac12\lVert f_c\rVert^2+' + c + r'\sum_i\max\left(0,1-t_{ic}f_c(\mathbf z_i)\right),\quad t_{ic}=\pm1'
    else:
        score = (r'f_c(\mathbf z)=\sum_{i}a_{ic}\,k(\mathbf z,\mathbf z_i)+m_c,\quad\mathbf a_c=\left(K+' + alpha
                 + r'I\right)^{-1}\left(\mathbf t_c-m_c\right),\ t_{ic}=\pm1')
        extra = None
    formula = r'P(c\mid\mathbf z)=\frac{e^{' + temperature + r'f_c(\mathbf z)}}{\sum_{c' + "'" + r'}e^{' + temperature + r"f_{c'}(\mathbf z)}}"
    definitions = [score, k, r"r^2=\sum_{d=1}^{D}\left(\frac{z_d-z'_d}{" + ell + r'}\right)^2'] + ([extra] if extra else [])
    parameters, index = [], 0
    for d in diagnostics:
        p = d['parameter']
        if p == 'length_scale':
            index += 1
            parameters.append({**d, 'group': 'length0', 'symbol': rf'\ell_{{{index}}}'})
        elif p == 'alpha':
            parameters.append({**d, 'group': 'alpha', 'symbol': r'\alpha'})
        elif p == 'C':
            parameters.append({**d, 'group': 'linear', 'symbol': 'C'})
        else:
            parameters.append({**d, 'group': 'mix', 'symbol': 'T'})
    return formula, definitions, parameters
