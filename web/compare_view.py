"""Comparaison de deux modèles enregistrés (adaptée de comparateur/) : indicateurs, graphiques et tableaux."""
import math
import unicodedata

from . import charts
from .fmt import cell, percent, sci

KPIS = [('RMSE', 'rmse', 'plus bas = mieux', -1), ('MAE', 'mae', 'plus bas = mieux', -1), ('Erreur max', 'max', '|prédit − réel|', -1),
        ('R²', 'r2', 'plus haut = mieux', 1), ('Biais', 'bias', 'moyenne (prédit − réel)', 0)]
SORTS = [('ea', '|Erreur modèle 1| décroissante'), ('eb', '|Erreur modèle 2| décroissante'),
         ('diff', 'Plus grand écart entre modèles'), ('id', 'Ordre du fichier')]


def norm(text):
    text = unicodedata.normalize('NFD', str(text or ''))
    return ''.join(c for c in text if c.isalnum() and not unicodedata.combining(c)).lower()


def skip(name):
    return norm(name) in ('ligne', 'id')


def metrics(y, p):
    n = len(y)
    if not n:
        return None
    mean = sum(y) / n
    errors = [b - a for a, b in zip(y, p)]
    se = sum(e * e for e in errors)
    sst = sum((v - mean) ** 2 for v in y)
    return dict(n=n, rmse=math.sqrt(se / n), mae=sum(abs(e) for e in errors) / n, max=max(abs(e) for e in errors),
                bias=sum(errors) / n, r2=1 - se / sst if sst > 0 else float('nan'))


def new(dataset, target, choices, ids, data):
    first = next((i for i, t in enumerate(data['tables']) if t['recs']), 0)
    return dict(dataset_id=dataset['id'], dataset_name=dataset['filename'], target=target, choices=choices, ids=ids, data=data,
                cur=first, filters={}, resx=data['y'], grp=None, sort='ea', limit=100)


def rows(state, table):
    header = table['header']
    iy, ia, ib = (header.index(state['data'][k]) for k in ('y', 'a', 'b'))
    active = [(header.index(k), v) for k, v in state['filters'].items() if v != '' and k in header]
    out = []
    categorical = state['data'].get('categorical')
    for k, record in enumerate(table['recs']):
        y, a, b = record[iy], record[ia], record[ib]
        if any(str(record[i]) != v for i, v in active):
            continue
        if categorical:
            if None in (y, a, b):
                continue
            out.append(dict(k=k, r=record, y=y, a=a, b=b, ea=a != y, eb=b != y, label=f'Ligne {record[0]}'))
        elif all(isinstance(v, (int, float)) for v in (y, a, b)):
            out.append(dict(k=k, r=record, y=y, a=a, b=b, ea=a - y, eb=b - y, label=f'Ligne {record[0]}'))
    return out


def categorical_columns(state, table):
    excluded = {state['data'][k] for k in ('y', 'a', 'b')}
    out = []
    for i, name in enumerate(table['header']):
        if name in excluded or skip(name):
            continue
        if 2 <= len({r[i] for r in table['recs']}) <= 12:  # peu de valeurs distinctes : filtre et regroupement
            out.append(name)
    return out


def numeric_columns(state, table):
    excluded = {state['data']['a'], state['data']['b']}
    return [name for i, name in enumerate(table['header']) if name not in excluded and not skip(name) and table['recs']
            and all(r[i] is None or isinstance(r[i], (int, float)) for r in table['recs'])]


def kpis(points, a, b):
    if not points:
        return None
    y = [p['y'] for p in points]
    ma, mb = metrics(y, [p['a'] for p in points]), metrics(y, [p['b'] for p in points])
    cards = []
    for label, key, hint, direction in KPIS:
        va, vb = ma[key], mb[key]
        if direction:
            best_a = va < vb if direction < 0 else va > vb
            best_b = vb < va if direction < 0 else vb > va
        else:
            best_a, best_b = abs(va) < abs(vb), abs(vb) < abs(va)
        if direction < 0 and va != vb and max(va, vb) > 0:
            delta = (a if best_a else b, percent(100 * (1 - min(va, vb) / max(va, vb)), 0) + ' plus bas')
        elif direction > 0 and va != vb:
            delta = (a if best_a else b, '+' + sci(abs(va - vb), 3))
        elif direction == 0 and abs(va) != abs(vb):
            delta = (a if best_a else b, 'plus proche de 0')
        else:
            delta = (None, 'Égalité')
        cards.append(dict(label=label, hint=hint, va=sci(va), vb=sci(vb), best_a=best_a, best_b=best_b, winner=delta[0], delta=delta[1]))
    wins_a = sum(abs(p['ea']) < abs(p['eb']) for p in points)
    wins_b = sum(abs(p['eb']) < abs(p['ea']) for p in points)
    total = wins_a + wins_b or 1
    return dict(cards=cards, wins_a=percent(100 * wins_a / len(points), 0), wins_b=percent(100 * wins_b / len(points), 0),
                best_wins='a' if wins_a > wins_b else 'b' if wins_b > wins_a else None, share_a=wins_a / total, share_b=wins_b / total)


CLASS_SORTS = [('ea', 'Erreurs du modèle 1 d’abord'), ('eb', 'Erreurs du modèle 2 d’abord'),
               ('diff', 'Désaccords entre modèles d’abord'), ('id', 'Ordre du fichier')]


def class_metrics(y, p):
    """Exactitude (%), F1 macro sur les classes vues (réelles ou prédites), nombre d'erreurs."""
    n = len(y)
    if not n:
        return None
    f1 = []
    for c in sorted(set(y) | set(p)):
        tp = sum(a == c and b == c for a, b in zip(y, p))
        fp, fn = sum(b == c and a != c for a, b in zip(y, p)), sum(a == c and b != c for a, b in zip(y, p))
        f1.append(2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0)
    errors = sum(a != b for a, b in zip(y, p))
    return dict(n=n, accuracy=100 * (n - errors) / n, f1=sum(f1) / len(f1), errors=errors)


def class_kpis(points, a, b):
    if not points:
        return None
    y = [p['y'] for p in points]
    ma, mb = class_metrics(y, [p['a'] for p in points]), class_metrics(y, [p['b'] for p in points])
    cards = []
    for label, key, hint, high, text in (('Exactitude', 'accuracy', 'plus haut = mieux', True, lambda v: percent(v, 1)),
                                         ('F1 macro', 'f1', 'moyenne sur les classes', True, lambda v: sci(v, 3)),
                                         ('Erreurs', 'errors', 'lignes mal classées', False, str)):
        va, vb = ma[key], mb[key]
        best_a, best_b = (va > vb, vb > va) if high else (va < vb, vb < va)
        if va == vb:
            delta = (None, 'Égalité')
        elif key == 'accuracy':
            delta = (a if best_a else b, f'+{sci(abs(va - vb), 3)} points')
        elif key == 'errors':
            delta = (a if best_a else b, f'{abs(va - vb)} erreur{"s" if abs(va - vb) > 1 else ""} de moins')
        else:
            delta = (a if best_a else b, '+' + sci(abs(va - vb), 3))
        cards.append(dict(label=label, hint=hint, va=text(va), vb=text(vb), best_a=best_a, best_b=best_b, winner=delta[0], delta=delta[1]))
    only_a = sum(not p['ea'] and p['eb'] for p in points)
    only_b = sum(not p['eb'] and p['ea'] for p in points)
    total = only_a + only_b or 1
    agree = sum(p['a'] == p['b'] for p in points)
    return dict(cards=cards, wins_title='Seul juste', wins_hint=f'accord des modèles : {percent(100 * agree / len(points), 0)}',
                wins_a=str(only_a), wins_b=str(only_b), best_wins='a' if only_a > only_b else 'b' if only_b > only_a else None,
                share_a=only_a / total, share_b=only_b / total)


def class_overview(state):
    out = []
    for i, table in enumerate(state['data']['tables']):
        points = rows(state, table)
        if not points:
            out.append(dict(index=i, label=table['label'], n=0, pairs=None))
            continue
        y = [p['y'] for p in points]
        ma, mb = class_metrics(y, [p['a'] for p in points]), class_metrics(y, [p['b'] for p in points])
        pairs = [(percent(ma['accuracy'], 1), percent(mb['accuracy'], 1), ma['accuracy'] > mb['accuracy'], mb['accuracy'] > ma['accuracy']),
                 (sci(ma['f1'], 3), sci(mb['f1'], 3), ma['f1'] > mb['f1'], mb['f1'] > ma['f1']),
                 (str(ma['errors']), str(mb['errors']), ma['errors'] < mb['errors'], mb['errors'] < ma['errors'])]
        out.append(dict(index=i, label=table['label'], n=len(points), pairs=pairs,
                        wins=str(sum(not p['ea'] and p['eb'] for p in points))))
    return out


def class_groups(state, table, points):
    options, _ = groups(state, table, [])
    gi = table['header'].index(state['grp']) if state['grp'] in table['header'] else -1
    buckets = {}
    for p in points:
        buckets.setdefault(p['r'][gi] if gi >= 0 else 'Tous', []).append(p)
    keys = sorted(buckets, key=lambda g: (not isinstance(g, (int, float)), g if isinstance(g, (int, float)) else str(g)))
    return options, [dict(g=g, n=len(buckets[g]), a=100 * sum(not p['ea'] for p in buckets[g]) / len(buckets[g]),
                          b=100 * sum(not p['eb'] for p in buckets[g]) / len(buckets[g])) for g in keys]


def class_points_table(state, table, points):
    order = {'ea': lambda p: (not p['ea'], p['r'][0]), 'eb': lambda p: (not p['eb'], p['r'][0]),
             'diff': lambda p: (p['a'] == p['b'], p['r'][0]), 'id': lambda p: p['r'][0]}[state['sort']]
    shown = sorted(points, key=order)[:state['limit']]
    excluded = {state['data'][k] for k in ('y', 'a', 'b')}
    others = [i for i, name in enumerate(table['header']) if name not in excluded]
    out = [dict(cells=[cell(p['r'][i]) for i in others], y=p['y'], a=p['a'], b=p['b'], ea='✗ faux' if p['ea'] else '✓ juste',
                eb='✗ faux' if p['eb'] else '✓ juste', closer='a' if p['eb'] and not p['ea'] else 'b' if p['ea'] and not p['eb'] else None)
           for p in shown]
    return [table['header'][i] for i in others], out


def overview(state):
    out = []
    for i, table in enumerate(state['data']['tables']):
        points = rows(state, table)
        if not points:
            out.append(dict(index=i, label=table['label'], n=0, pairs=None))
            continue
        y = [p['y'] for p in points]
        ma, mb = metrics(y, [p['a'] for p in points]), metrics(y, [p['b'] for p in points])
        pairs = [(sci(ma[k]), sci(mb[k]), ma[k] < mb[k] if low else ma[k] > mb[k], mb[k] < ma[k] if low else mb[k] > ma[k])
                 for k, low in (('rmse', True), ('mae', True), ('max', True), ('r2', False))]
        out.append(dict(index=i, label=table['label'], n=len(points), pairs=pairs,
                        wins=percent(100 * sum(abs(p['ea']) < abs(p['eb']) for p in points) / len(points), 0)))
    return out


def groups(state, table, points):
    categories = categorical_columns(state, table)
    options = ['(aucun)', *categories]
    if not state['grp'] or state['grp'] not in options:
        state['grp'] = state['data']['role'] if state['data']['role'] in categories else categories[0] if categories else '(aucun)'
    gi = table['header'].index(state['grp']) if state['grp'] in table['header'] else -1
    buckets = {}
    for p in points:
        buckets.setdefault(p['r'][gi] if gi >= 0 else 'Tous', []).append(p)
    keys = sorted(buckets, key=lambda g: (not isinstance(g, (int, float)), g if isinstance(g, (int, float)) else str(g)))
    data = []
    for g in keys:
        members = buckets[g]
        y = [p['y'] for p in members]
        data.append(dict(g=g, n=len(members), a=metrics(y, [p['a'] for p in members])['rmse'], b=metrics(y, [p['b'] for p in members])['rmse']))
    return options, data


def points_table(state, table, points):
    order = {'ea': lambda p: -abs(p['ea']), 'eb': lambda p: -abs(p['eb']), 'diff': lambda p: -abs(abs(p['ea']) - abs(p['eb'])),
             'id': lambda p: p['r'][0]}[state['sort']]
    shown = sorted(points, key=order)[:state['limit']]
    excluded = {state['data'][k] for k in ('y', 'a', 'b')}
    others = [i for i, name in enumerate(table['header']) if name not in excluded]
    out = []
    for p in shown:
        aa, ab = abs(p['ea']), abs(p['eb'])
        out.append(dict(cells=[cell(p['r'][i]) for i in others], y=cell(p['y']), a=cell(p['a']), b=cell(p['b']),
                        ea=('+' if p['ea'] >= 0 else '') + sci(p['ea']), eb=('+' if p['eb'] >= 0 else '') + sci(p['eb']),
                        closer='a' if aa < ab else 'b' if ab < aa else None))
    return [table['header'][i] for i in others], out


def view(state):
    """Tout ce que la fenêtre affiche pour le jeu de points courant."""
    data = state['data']
    table = data['tables'][state['cur']]
    points = rows(state, table)
    a, b = data['a'], data['b']
    filters = []
    for name in categorical_columns(state, table):
        values = {r[i] for t in data['tables'] if name in t['header'] for i in [t['header'].index(name)] for r in t['recs']} - {None}
        values = sorted(values, key=lambda v: (not isinstance(v, (int, float)), v if isinstance(v, (int, float)) else str(v)))
        filters.append(dict(name=name, values=[str(v) for v in values], current=state['filters'].get(name, '')))
    if data.get('categorical'):
        group_options, group_data = class_groups(state, table, points)
        headers, point_rows = class_points_table(state, table, points)
        classes = data['classes']
        return dict(
            categorical=True, tabs=[dict(index=i, label=t['label'], n=len(rows(state, t))) for i, t in enumerate(data['tables'])],
            table=table, notes=[table['note'], *data['notes']], filters=filters, any_filter=any(state['filters'].values()),
            kpis=class_kpis(points, a, b), a=a, b=b, y=data['y'], group_options=group_options,
            confusion_a=charts.encode(charts.compare_confusion(points, 'a', classes, a, data['y'])),
            confusion_b=charts.encode(charts.compare_confusion(points, 'b', classes, b, data['y'])),
            agreement=charts.encode(charts.compare_agreement(points, classes, a, b)),
            groups=charts.encode(charts.compare_groups(group_data, a, b, '' if state['grp'] == '(aucun)' else state['grp'], 'Exactitude (%)')),
            overview=class_overview(state), overview_metrics=['Exactitude', 'F1 macro', 'Erreurs'], wins_label=f'{a} seul juste',
            headers=headers, points=point_rows, total=len(points), shown=min(state['limit'], len(points)), sorts=CLASS_SORTS,
            error_label='Résultat', closer_label='Seul juste', tie_label='—')
    numeric = numeric_columns(state, table)
    if state['resx'] not in numeric:
        state['resx'] = data['y']
    ix = table['header'].index(state['resx']) if state['resx'] in table['header'] else None
    with_x = [p for p in points if ix is not None and isinstance(p['r'][ix], (int, float))]
    group_options, group_data = groups(state, table, points)
    headers, point_rows = points_table(state, table, points)
    return dict(
        tabs=[dict(index=i, label=t['label'], n=len(rows(state, t))) for i, t in enumerate(data['tables'])],
        table=table, notes=[table['note'], *data['notes']], filters=filters, any_filter=any(state['filters'].values()),
        kpis=kpis(points, a, b), a=a, b=b, y=data['y'], numeric=numeric, group_options=group_options,
        parity=charts.encode(charts.compare_parity(points, a, b, data['y'])),
        residuals=charts.encode(charts.compare_residuals(with_x, a, b, state['resx'], [p['r'][ix] for p in with_x])),
        histogram=charts.encode(charts.compare_histogram(points, a, b)),
        groups=charts.encode(charts.compare_groups(group_data, a, b, '' if state['grp'] == '(aucun)' else state['grp'])),
        overview=overview(state), overview_metrics=['RMSE', 'MAE', 'Erreur max', 'R²'], wins_label=f'{a} plus proche',
        headers=headers, points=point_rows, total=len(points), shown=min(state['limit'], len(points)),
        sorts=SORTS, error_label='Erreur', closer_label='Plus proche', tie_label='égalité')


def update(state, form):
    """Filtres, axes, tri et jeu de points courant depuis le formulaire de la fenêtre."""
    filters = {key[2:]: value for key, value in form.items() if key.startswith('f:')}
    if filters != {k: v for k, v in state['filters'].items() if k in filters}:
        state['filters'].update(filters)
        state['limit'] = 100
    state['resx'] = form.get('resx', state['resx'])
    state['grp'] = form.get('grp', state['grp'])
    if form.get('sort', state['sort']) != state['sort']:
        state['sort'], state['limit'] = form['sort'], 100
