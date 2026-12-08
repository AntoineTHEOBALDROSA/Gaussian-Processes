"""Plan d'expériences : domaines, contraintes et points proposés (état gardé sur le serveur)."""
import copy
import csv
import io
import re

from typed_models import category
from . import charts

NUMBER = re.compile(r'^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?$', re.I)
CONSTRAINT_TYPES = [('comparison', 'Comparer deux valeurs'), ('interval', 'Inclure / exclure un intervalle'),
                    ('membership', 'Autoriser / exclure des catégories'), ('linear', 'Somme pondérée / budget'),
                    ('distance', 'Écart entre deux valeurs')]
DISTRIBUTIONS = [('uniform', 'Uniforme'), ('normal', 'Normale tronquée'), ('loguniform', 'Log-uniforme')]


def decimal(text, label):
    raw = str(text).strip().replace(',', '.', 1)
    if not NUMBER.match(raw):
        raise ValueError('Saisissez un nombre fini pour ' + label + '.')
    return float(raw)


def column_values(metadata, name, kind):
    j = [c['name'] for c in metadata['columns']].index(name)
    if kind == 'categorical':
        return [category(r[j]) for r in metadata['records'] if r[j] is not None and str(r[j]).strip()]
    return [v for v in metadata['numeric_data'][name] if v is not None]


def schema_for(result, metadata, chosen, kinds):
    if result:
        return [{**r, 'type': r.get('type') or 'numeric'} for r in result['input_ranges']]
    schema = []
    for name in chosen:
        values = column_values(metadata, name, kinds[name])
        if kinds[name] == 'categorical':
            schema.append(dict(name=name, type='categorical', categories=list(dict.fromkeys(values)), mode=values[0] if values else None))
        else:
            schema.append(dict(name=name, type='numeric', minimum=min(values) if values else 0, maximum=max(values) if values else 1,
                               median=sum(values) / len(values) if values else 0))
    return schema


def text(value):
    return repr(value) if isinstance(value, float) and value != int(value) else str(int(value)) if isinstance(value, float) else str(value)


def new_planner(key, schema, result, metadata):
    domain = []
    for r in schema:
        if r['type'] == 'categorical':
            domain.append(dict(categories=[dict(value=c, checked=True, weight='1') for c in r['categories']]))
        else:
            values = column_values(metadata, r['name'], 'numeric') if metadata else []
            domain.append(dict(minimum=text(r['minimum']), maximum=text(r['maximum']), distribution='uniform', mean=text(r['median']),
                               std=text(max((r['maximum'] - r['minimum']) / 6, 1e-6)), integer=bool(values) and all(float(v).is_integer() for v in values)))
    outputs = [o['target'] for o in result.get('outputs') or [result]] if result else []
    planner = dict(key=key, schema=schema, domain=domain, constraints=[], mode='active' if result else 'lhs', seed='2025', pool='4096',
                   exclude=True, target='', focus=False, ymin='', ymax='', klass='', proposals=None, message='',
                   x='feature:0', y='feature:1' if len(schema) > 1 else ('output:' + outputs[0] if outputs else ''))
    planner['count'] = '10' if planner['mode'] == 'active' else '30'
    return planner


# ---------------------------------------------------------------- contraintes
def numeric_names(schema):
    return [s['name'] for s in schema if s['type'] == 'numeric']


def operators(kind, categorical):
    if kind == 'distance':
        return [('>=', 'Écart au moins égal à'), ('<=', 'Écart au plus égal à')]
    if kind == 'interval':
        return [('inside', 'Dans l’intervalle (bornes incluses)'), ('outside', 'Hors de l’intervalle')]
    if kind == 'membership':
        return [('in', 'Parmi les catégories'), ('not_in', 'Hors des catégories')]
    if kind == 'linear':
        return [('<=', '≤'), ('>=', '≥'), ('==', '= avec tolérance')]
    return [('==', '='), ('!=', '≠')] if categorical else [('<', '<'), ('<=', '≤'), ('>', '>'), ('>=', '≥'), ('==', '='), ('!=', '≠')]


def available_types(schema):
    has_numeric, has_category = any(s['type'] == 'numeric' for s in schema), any(s['type'] == 'categorical' for s in schema)
    return [(value, label, value == 'comparison' or (has_category if value == 'membership' else has_numeric)) for value, label in CONSTRAINT_TYPES]


def left_choices(kind, schema):
    if kind == 'membership':
        return [s['name'] for s in schema if s['type'] == 'categorical']
    if kind in ('interval', 'distance'):
        return numeric_names(schema)
    return [s['name'] for s in schema]


def entry(schema, name):
    return next(s for s in schema if s['name'] == name)


def refresh_left(rule, schema):
    """Valeurs par défaut qui dépendent de l'entrée contrainte."""
    left = entry(schema, rule['left'])
    categorical = left['type'] == 'categorical'
    if rule['type'] == 'interval':
        rule.update(lower=text(left['minimum']), upper=text(left['maximum']))
    elif rule['type'] == 'membership':
        rule['allowed'] = list(left['categories'])
    elif rule['type'] in ('comparison', 'distance'):
        same = [s['name'] for s in schema if (s['type'] == 'categorical') == categorical]
        rule['feature'] = same[1] if len(same) > 1 else same[0]
    if rule['type'] != 'linear':
        rule['operator'] = operators(rule['type'], categorical)[0][0]


def new_constraint(kind, schema):
    rule = dict(type=kind)
    if kind == 'linear':
        rule.update(coefficients={name: '1' if i < 2 else '0' for i, name in enumerate(numeric_names(schema))}, operator='<=', value='1', tolerance='0.01')
        return rule
    rule.update(left=left_choices(kind, schema)[0], kind='feature', constant='0', value='0.1')
    refresh_left(rule, schema)
    return rule


def add_constraint(planner):
    planner['constraints'].append(new_constraint('comparison', planner['schema']))
    clear(planner)


def clear(planner):
    planner['proposals'], planner['message'] = None, ''


# ---------------------------------------------------------------- formulaire
def update(planner, form, job_available):
    """Relit tout le formulaire ; tout changement hors aperçu (axes) efface les points proposés."""
    before = copy.deepcopy({k: v for k, v in planner.items() if k not in ('x', 'y', 'proposals', 'message', 'schema')})
    schema = planner['schema']
    mode = form.get('mode', planner['mode'])
    if mode != planner['mode']:
        planner['count'] = '10' if mode == 'active' else '30'
    else:
        planner['count'] = form.get('count', planner['count'])
    planner['mode'] = mode if job_available or mode == 'lhs' else 'lhs'
    for key in ('seed', 'pool', 'ymin', 'ymax', 'klass', 'x', 'y'):
        planner[key] = form.get(key, planner[key])
    planner['target'] = form.get('target', planner['target'])
    planner['exclude'], planner['focus'] = form.get('exclude') == 'on', form.get('focus') == 'on'
    for j, (r, d) in enumerate(zip(schema, planner['domain'])):
        if r['type'] == 'categorical':
            for k, c in enumerate(d['categories']):
                c['checked'] = form.get(f'd{j}-c{k}') == 'on'
                c['weight'] = form.get(f'd{j}-w{k}', c['weight'])
        else:
            for key in ('minimum', 'maximum', 'distribution', 'mean', 'std'):
                d[key] = form.get(f'd{j}-{key}', d[key])
            d['integer'] = form.get(f'd{j}-integer') == 'on'
    for k, rule in enumerate(planner['constraints']):
        kind = form.get(f'c{k}-type', rule['type'])
        if kind != rule['type']:
            planner['constraints'][k] = new_constraint(kind, schema)
            continue
        if kind == 'linear':
            for name in rule['coefficients']:
                rule['coefficients'][name] = form.get(f'c{k}-coef-{numeric_names(schema).index(name)}', rule['coefficients'][name])
            for key in ('operator', 'value', 'tolerance'):
                rule[key] = form.get(f'c{k}-{key}', rule[key])
            continue
        left = form.get(f'c{k}-left', rule['left'])
        if left != rule['left'] and left in left_choices(kind, schema):
            rule['left'] = left
            refresh_left(rule, schema)
            continue
        for key in ('operator', 'lower', 'upper', 'kind', 'feature', 'constant', 'value'):
            if f'c{k}-{key}' in form:
                rule[key] = form[f'c{k}-{key}']
        if kind == 'membership':
            categories = entry(schema, rule['left'])['categories']
            rule['allowed'] = [c for i, c in enumerate(categories) if form.get(f'c{k}-allow-{i}') == 'on']
    if {k: v for k, v in planner.items() if k not in ('x', 'y', 'proposals', 'message', 'schema')} != before:
        clear(planner)
        return True
    return False


def remove_constraint(planner, index):
    if 0 <= index < len(planner['constraints']):
        del planner['constraints'][index]
        clear(planner)


def payload(planner, result, job_id, dataset_id, chosen, outputs, kinds):
    """Requête du plan (LHS ou enrichissement par le modèle), validée comme dans l'ancienne interface."""
    schema, domain = planner['schema'], []
    for r, d in zip(schema, planner['domain']):
        if r['type'] == 'categorical':
            kept = [c for c in d['categories'] if c['checked']]
            domain.append(dict(name=r['name'], categories=[c['value'] for c in kept], probabilities=[decimal(c['weight'], r['name']) for c in kept]))
        else:
            item = dict(name=r['name'], minimum=decimal(d['minimum'], r['name']), maximum=decimal(d['maximum'], r['name']),
                        integer=d['integer'], distribution=d['distribution'])
            if d['distribution'] == 'normal':
                item.update(mean=decimal(d['mean'], r['name']), std=decimal(d['std'], r['name']))
            domain.append(item)
    constraints = []
    for rule in planner['constraints']:
        if rule['type'] == 'linear':
            terms = [dict(feature=name, coefficient=decimal(value, 'le coefficient')) for name, value in rule['coefficients'].items()]
            constraints.append(dict(type='linear', terms=[t for t in terms if t['coefficient'] != 0], operator=rule['operator'],
                                    value=decimal(rule['value'], 'la limite'), tolerance=decimal(rule['tolerance'], 'la tolérance')))
            continue
        item = dict(type=rule['type'], left=rule['left'], operator=rule['operator'])
        if rule['type'] == 'interval':
            item.update(lower=decimal(rule['lower'], 'le minimum'), upper=decimal(rule['upper'], 'le maximum'))
        elif rule['type'] == 'membership':
            item['values'] = list(rule['allowed'])
        else:
            categorical = entry(schema, rule['left'])['type'] == 'categorical'
            value = rule['feature'] if rule['kind'] == 'feature' else rule['constant'] if categorical else decimal(rule['constant'], 'la constante')
            item['right'] = dict(kind=rule['kind'], value=value)
            if rule['type'] == 'distance':
                item['value'] = decimal(rule['value'], 'l’écart')
        constraints.append(item)
    data = dict(domain=domain, constraints=constraints, count=int(decimal(planner['count'], 'le nombre de points')),
                seed=int(decimal(planner['seed'], 'la graine')))
    if planner['mode'] == 'active':
        data.update(pool_size=int(decimal(planner['pool'], 'le réservoir')), acquisition_target=planner['target'] or None)
        if planner['focus']:
            output = focus_output(planner, result)
            if output and output.get('type') == 'categorical':
                data['target_class'] = planner['klass']
            elif output:
                data['target_range'] = [decimal(planner['ymin'], 'la sortie minimale'), decimal(planner['ymax'], 'la sortie maximale')]
    else:
        data.update(dataset_id=dataset_id, features=chosen, targets=outputs, column_types=kinds, exclude_known=planner['exclude'],
                    job_id=job_id if result else None)
    return data


def focus_output(planner, result):
    if not result:
        return None
    return next((o for o in result.get('outputs') or [] if o['target'] == planner['target']), None) or (
        {**result, 'type': 'numeric'} if result['target'] == planner['target'] and not result.get('outputs') else None)


# ---------------------------------------------------------------- aperçu et export
def axis_label(planner, key):
    if key.startswith('feature:'):
        index = int(key[8:])
        return planner['schema'][index]['name'] if index < len(planner['schema']) else 'Entrée'
    return key[7:] if key.startswith('output:') else 'Projection 1D'


def axis_categorical(planner, result, key):
    if key.startswith('feature:'):
        index = int(key[8:])
        return index < len(planner['schema']) and planner['schema'][index]['type'] == 'categorical'
    if key.startswith('output:') and result:
        return any(o['target'] == key[7:] and o.get('type') == 'categorical' for o in result.get('outputs') or [])
    return False


def chart(planner, result, metadata):
    x, y, data, traces = planner['x'], planner['y'], planner['proposals'], []

    def proposed(row, key):
        if key.startswith('feature:'):
            return row['values'][int(key[8:])]
        if key.startswith('output:'):
            p = (row.get('predictions') or {}).get(key[7:]) or {}
            return p.get('mean', p.get('label'))
        return 0

    if result:
        def observed(i, key):
            if key.startswith('feature:'):
                return result['data']['x'][i][int(key[8:])]
            if key.startswith('output:'):
                return ((result['data'].get('y_by_target') or {}).get(key[7:]) or result['data']['y'])[i]
            return 0
        for part, name, color, symbol in (('train', 'Apprentissage', '#93a4bb', 'circle'), ('test', 'Test réservé', '#54769d', 'diamond-open'),
                                          ('added', 'Ajoutés', '#339e8f', 'star')):
            ids = result['data'].get(part) or []
            if ids:
                traces.append(dict(x=[observed(i, x) for i in ids], y=[observed(i, y) for i in ids], mode='markers', name=name,
                                   marker=dict(color=color, size=7, symbol=symbol, opacity=.65), hovertemplate=name + '<br>%{x}<br>%{y}<extra></extra>'))
    elif metadata:
        names = [c['name'] for c in metadata['columns']]

        def value(record, key):
            if not key.startswith('feature:'):
                return 0
            s = planner['schema'][int(key[8:])]
            v = record[names.index(s['name'])]
            if v is None:
                return None
            if s['type'] == 'categorical':
                return category(v)
            try:
                return decimal(v, s['name'])
            except ValueError:
                return None
        records = metadata['records']
        traces.append(dict(x=[value(r, x) for r in records], y=[value(r, y) for r in records], mode='markers', name='Données importées',
                           marker=dict(color='#93a4bb', size=7, opacity=.65)))
    if data:
        traces.append(dict(x=[proposed(r, x) for r in data['rows']], y=[proposed(r, y) for r in data['rows']], mode='markers', name='Points proposés',
                           marker=dict(color='#cd654c', size=10, symbol='diamond', line=dict(color='#fff', width=1)),
                           text=[f'Point {j + 1}' for j in range(len(data['rows']))], hovertemplate='%{text}<br>%{x}<br>%{y}<extra></extra>'))
    return charts.design_chart(traces, axis_label(planner, x), axis_label(planner, y), axis_categorical(planner, result, x), axis_categorical(planner, result, y))


def table(planner):
    data = planner['proposals']
    outputs = data.get('targets') or []
    with_predictions = bool(data['rows'] and data['rows'][0].get('predictions'))
    headers = ['N°', *data['features'], *([n + ' prédit' for n in outputs] + ['Priorité', 'Distance'] if with_predictions else [])]

    def predicted(p):
        if not p:
            return '—'
        return p['label'] if p.get('type') == 'categorical' else p.get('mean')
    rows = [[j + 1, *r['values'], *([predicted(r['predictions'].get(n)) for n in outputs] + [r.get('score'), r.get('distance')] if with_predictions else [])]
            for j, r in enumerate(data['rows'])]
    return headers, rows


def cell(value):
    if isinstance(value, float):
        return str(int(value)) if value.is_integer() else repr(value).replace('.', ',')
    return value


def csv_bytes(planner):
    """Points proposés, sorties vides à compléter par les calculs (séparateur ;, virgule décimale)."""
    data = planner['proposals']
    stream = io.StringIO()
    writer = csv.writer(stream, delimiter=';', quoting=csv.QUOTE_ALL, lineterminator='\r\n')
    writer.writerow(data['features'] + (data.get('targets') or []))
    for row in data['rows']:
        writer.writerow([cell(v) for v in row['values']] + [''] * len(data.get('targets') or []))
    return ('﻿' + stream.getvalue()).encode('utf-8')
