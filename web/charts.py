"""Figures Plotly construites côté serveur ; static/ui.js se contente de les dessiner."""
import hashlib
import json
import math

from .fmt import num, template_label

BLUE, GRAY, TEAL, ORANGE = '#316bd1', '#9eafc6', '#339e8f', '#eb6834'
CONFIG = {'responsive': True, 'displaylogo': False, 'scrollZoom': False,
          'modeBarButtonsToRemove': ['lasso2d', 'select2d', 'sendDataToCloud', 'sendChartToCloud']}
QUIET = {'responsive': True, 'displayModeBar': False, 'displaylogo': False, 'scrollZoom': False}


def clean(value):
    """JSON strict : NaN et infinis deviennent null."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {k: clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if hasattr(value, 'tolist'):
        return clean(value.tolist())
    return value


def encode(figure):
    """(json, empreinte) : l'empreinte change quand la figure change, ce qui relance le dessin."""
    text = json.dumps(clean(figure), ensure_ascii=False, allow_nan=False, separators=(',', ':'))
    return text, hashlib.sha1(text.encode()).hexdigest()[:12]


def layout(x_title, y_title, **extra):
    base = {'font': {'family': 'Inter, Segoe UI, sans-serif', 'size': 12, 'color': '#677a96'}, 'paper_bgcolor': '#fff',
            'plot_bgcolor': '#fff', 'margin': {'l': 66, 'r': 24, 't': 20, 'b': 56}, 'autosize': True, 'hovermode': 'closest',
            'legend': {'orientation': 'h', 'y': 1.14, 'x': 0, 'font': {'size': 11}},
            'xaxis': {'title': {'text': x_title, 'standoff': 14}, 'gridcolor': '#edf1f6', 'zeroline': False, 'linecolor': '#dce3ee', 'automargin': True},
            'yaxis': {'title': {'text': y_title, 'standoff': 12}, 'gridcolor': '#edf1f6', 'zeroline': False, 'linecolor': '#dce3ee', 'automargin': True}}
    base.update(extra)
    return base


def figure(data, plot_layout, name='graphique', quiet=False):
    config = dict(QUIET if quiet else CONFIG)
    if not quiet:
        config['toImageButtonOptions'] = {'format': 'png', 'filename': 'atelier-gp-' + name, 'scale': 2}
    return {'data': data, 'layout': plot_layout, 'config': config}


# ---------------------------------------------------------------- résultats
def parity(r):
    if r['type'] == 'categorical':
        fig_layout = layout('Classe prédite', 'Classe réelle')
        fig_layout['yaxis']['autorange'] = 'reversed'
        return figure([{'type': 'heatmap', 'x': r['classes'], 'y': r['classes'], 'z': r['confusion'],
                        'colorscale': [[0, '#f1f5fc'], [1, BLUE]], 'text': r['confusion'], 'texttemplate': '%{text}',
                        'hovertemplate': 'Réel : %{y}<br>Prédit : %{x}<br>Effectif : %{z}<extra></extra>'}], fig_layout, 'parity')
    p = r['parity']
    lo, hi = min(p['actual'] + p['predicted']), max(p['actual'] + p['predicted'])
    points = {'x': p['actual'], 'y': p['predicted'], 'mode': 'markers', 'name': 'Prédictions', 'marker': {'color': BLUE, 'size': 7, 'opacity': .85},
              'hovertemplate': 'Réel : %{x:.5g}<br>Prédit : %{y:.5g}<extra></extra>'}
    if p.get('std'):
        points['error_y'] = {'type': 'data', 'array': [1.96 * s for s in p['std']], 'color': '#afc7ef', 'thickness': 1, 'width': 2}
    return figure([{'x': [lo, hi], 'y': [lo, hi], 'mode': 'lines', 'name': 'Prédiction parfaite',
                    'line': {'color': GRAY, 'width': 1.5, 'dash': 'dash'}, 'hoverinfo': 'skip'}, points],
                  layout(f'Valeur réelle ({r["target"]})', f'Valeur prédite ({r["target"]})'), 'parity')


def slice_plot(r, index):
    s = r['slices'][index]
    if r['type'] == 'categorical':
        data = [{'x': s['x'], 'y': [p[j] for p in s['probabilities']], 'mode': 'lines+markers' if s['type'] == 'categorical' else 'lines', 'name': name}
                for j, name in enumerate(s['classes'])]
        fig_layout = layout(s['name'], 'Probabilité de classe')
        fig_layout['yaxis']['range'] = [0, 1]
    elif s['type'] == 'categorical':
        bar = {'x': s['x'], 'y': s['mean'], 'type': 'bar', 'marker': {'color': BLUE}, 'name': 'Prédiction'}
        if s.get('upper'):
            bar['error_y'] = {'type': 'data', 'array': [u - m for u, m in zip(s['upper'], s['mean'])]}
        data, fig_layout = [bar], layout(s['name'], r['target'])
    else:
        band = [{'x': s['x'], 'y': s['lower'], 'mode': 'lines', 'line': {'width': 0}, 'showlegend': False, 'hoverinfo': 'skip'},
                {'x': s['x'], 'y': s['upper'], 'mode': 'lines', 'line': {'width': 0}, 'fill': 'tonexty', 'fillcolor': 'rgba(49,107,209,.14)',
                 'name': 'Intervalle à 95 %', 'hoverinfo': 'skip'}] if s.get('lower') else []
        data = band + [{'x': s['train_x'], 'y': s['train_y'], 'mode': 'markers', 'marker': {'color': GRAY, 'size': 5, 'opacity': .5}, 'name': 'Apprentissage'},
                       {'x': s['x'], 'y': s['mean'], 'mode': 'lines', 'line': {'color': BLUE, 'width': 2.5}, 'name': 'Prédiction'}]
        fig_layout = layout(s['name'], r['target'])
    if s['type'] == 'categorical':
        fig_layout['xaxis']['type'] = 'category'
    return figure(data, fig_layout, 'slices')


def data_plot(r, ix, yv, iz):
    """Répartition des points d'apprentissage, de test et ajoutés ; couleur = sortie."""
    data, categorical = r['data'], r['type'] == 'categorical'
    output = [r['classes'].index(v) for v in data['y']] if categorical else data['y']
    finite = [v for v in output if v is not None]
    is3d = iz != ''
    kind = lambda j: (r.get('input_schema') or [{}] * len(r['features']))[j].get('type', 'numeric')
    value_y = lambda i: data['y'][i] if yv == 'target' else data['x'][i][int(yv)]
    traces = []
    for part, name, symbol in (('train', 'Apprentissage', 'circle'), ('test', 'Test', 'diamond'), ('added', 'Ajoutés', 'star')):
        ids = data.get(part) or []
        if not ids:
            continue
        colorbar = {'title': {'text': r['target']}, 'thickness': 10, 'len': .75}
        if categorical:
            colorbar.update(tickvals=list(range(len(r['classes']))), ticktext=r['classes'])
        trace = {'type': 'scatter3d' if is3d else 'scatter', 'mode': 'markers', 'name': name,
                 'x': [data['x'][i][ix] for i in ids], 'y': [value_y(i) for i in ids],
                 'marker': {'size': 4 if is3d else 7, 'symbol': symbol, 'opacity': .8, 'color': [output[i] for i in ids],
                            'colorscale': [[0, '#a0d9d2'], [1, '#2448a6']], 'cmin': min(finite), 'cmax': max(finite),
                            'showscale': not traces, 'colorbar': colorbar}}
        if is3d:
            trace['z'] = [data['x'][i][int(iz)] for i in ids]
        traces.append(trace)
    y_title = r['target'] if yv == 'target' else r['features'][int(yv)]
    fig_layout = layout(r['features'][ix], y_title)
    fig_layout['margin']['r'] = 90
    xcat = kind(ix) == 'categorical'
    ycat = categorical if yv == 'target' else kind(int(yv)) == 'categorical'
    if xcat:
        fig_layout['xaxis']['type'] = 'category'
    if ycat:
        fig_layout['yaxis']['type'] = 'category'
    if is3d:
        fig_layout['scene'] = {'xaxis': {'title': {'text': r['features'][ix]}, 'type': 'category' if xcat else 'linear'},
                               'yaxis': {'title': {'text': y_title}, 'type': 'category' if ycat else 'linear'},
                               'zaxis': {'title': {'text': r['features'][int(iz)]}, 'type': 'category' if kind(int(iz)) == 'categorical' else 'linear'}}
    return figure(traces, fig_layout, 'data')


def distribution(r):
    """(figure, plages les moins représentées) ; les plages sont vides pour une sortie catégorielle."""
    y = r['data']['y']
    if r['type'] == 'categorical':
        counts = [sum(v == c for v in y) for c in r['classes']]
        return figure([{'type': 'bar', 'x': r['classes'], 'y': counts, 'marker': {'color': BLUE}}],
                      layout(r['target'], 'Nombre d’observations'), 'distribution'), []
    lo, hi = min(y), max(y)
    width = (hi - lo) / 12 or 1
    counts = [0] * 12
    for v in y:
        counts[min(11, int((v - lo) // width))] += 1
    rare = sorted(range(12), key=lambda i: counts[i])[:3]
    ranges = [(f'[{num(lo + i * width, 4)} ; {num(lo + (i + 1) * width, 4)}]', counts[i]) for i in rare]
    return figure([{'type': 'bar', 'x': [lo + (i + .5) * width for i in range(12)], 'y': counts, 'width': width * .9, 'marker': {'color': BLUE}}],
                  layout(r['target'], 'Nombre d’observations'), 'distribution'), ranges


def learning_chart(analysis):
    curve, points, fit, target = analysis['curve'], analysis['points'], analysis['fit'], analysis['target']
    model_count, needed, current = analysis['model_count'], analysis['needed'], points[-1]
    x_max = max(model_count, current['n']) * 2.2
    x_end = min(max(x_max, needed * 1.15 if needed and needed < 20 * model_count else 0), 25 * model_count)
    traces = [{'x': [p['n'] for p in points], 'y': [p['mean'] for p in points], 'mode': 'lines+markers', 'name': 'Mesuré (test réservé)',
               'line': {'color': BLUE, 'width': 2}, 'marker': {'size': 8, 'color': BLUE},
               'error_y': {'type': 'data', 'array': [p['std'] for p in points], 'color': '#afc7ef', 'thickness': 1.2, 'width': 3},
               'hovertemplate': '%{x} points : %{y:.4g}<extra></extra>'}]
    if fit:
        start = points[0]['n']
        xs = [start * (x_end / start) ** (i / 39) for i in range(40)]
        traces.append({'x': xs, 'y': [fit['a'] * n ** -fit['b'] for n in xs], 'mode': 'lines', 'name': f'Tendance ∝ n^−{num(fit["b"], 2)}',
                       'line': {'color': GRAY, 'dash': 'dot', 'width': 2}, 'hoverinfo': 'skip'})
    updates = curve.get('updates') or []
    if updates:
        traces.append({'x': [u['n'] for u in updates], 'y': [u['value'] for u in updates], 'mode': 'markers', 'name': 'Nouveaux points (avant intégration)',
                       'marker': {'symbol': 'star', 'size': 13, 'color': TEAL}, 'customdata': [[u['count'], u['filename']] for u in updates],
                       'hovertemplate': 'Modèle à %{x} points, testé sur %{customdata[0]} nouveaux points<br>%{customdata[1]}<br>%{y:.4g}<extra></extra>'})
    if target:
        traces.append({'x': [points[0]['n'], x_end], 'y': [target['value']] * 2, 'mode': 'lines', 'name': target['label'],
                       'line': {'color': '#c0392b', 'dash': 'dash', 'width': 1.5}, 'hoverinfo': 'skip'})
    fig_layout = layout('Nombre de points d’apprentissage', curve['label'] + ' (test)')
    fig_layout['xaxis']['type'] = fig_layout['yaxis']['type'] = 'log'
    return figure(traces, fig_layout, 'courbe-apprentissage')


# ---------------------------------------------------------------- matrice des entrées
def matrix_cell(vertical, horizontal, values_x, values_y, type_x, type_y):
    """(note, figure) d'une case de la matrice : histogramme, barres, effectifs croisés ou nuage."""
    diagonal = vertical == horizontal
    fig_layout = {'height': 290, 'autosize': True, 'margin': {'l': 54, 'r': 18, 't': 14, 'b': 50}, 'showlegend': False,
                  'font': {'family': 'Inter, Segoe UI, sans-serif', 'size': 13, 'color': '#677a96'}, 'paper_bgcolor': '#fff', 'plot_bgcolor': '#fff',
                  'xaxis': {'title': {'text': horizontal, 'standoff': 5}, 'gridcolor': '#edf1f6', 'zeroline': False},
                  'yaxis': {'title': {'text': 'Effectif' if diagonal else vertical, 'standoff': 5}, 'gridcolor': '#edf1f6', 'zeroline': False}}
    if diagonal and type_x == 'categorical':
        counts = {}
        for v in values_x:
            if v is not None:
                counts[v] = counts.get(v, 0) + 1
        note = f'{len(counts)} modalités · N = {sum(counts.values())}'
        data = [{'type': 'bar', 'x': list(counts), 'y': list(counts.values()), 'marker': {'color': '#9dbbe9'}}]
    elif not diagonal and type_x == 'categorical' and type_y == 'categorical':
        xs = list(dict.fromkeys(v for v in values_x if v is not None))
        ys = list(dict.fromkeys(v for v in values_y if v is not None))
        z, count = [[0] * len(xs) for _ in ys], 0
        for vx, vy in zip(values_x, values_y):
            if vx is not None and vy is not None:
                z[ys.index(vy)][xs.index(vx)] += 1
                count += 1
        note = f'{count} observations · effectifs par paire'
        data = [{'type': 'heatmap', 'x': xs, 'y': ys, 'z': z, 'colorscale': [[0, '#f1f5fc'], [1, BLUE]], 'showscale': False}]
    elif diagonal:
        values = [v for v in values_x if v is not None and math.isfinite(v)]
        mean = sum(values) / len(values) if values else None
        variance = sum((v - mean) ** 2 for v in values) / len(values) if values else None
        note = f'Moyenne : {num(mean, 6)} · Variance : {num(variance, 6)} · N = {len(values)}'
        data = [{'type': 'histogram', 'x': values, 'marker': {'color': '#9dbbe9'}, 'nbinsx': 16, 'hovertemplate': '%{x}<br>Effectif : %{y}<extra></extra>'}]
        if mean is not None:
            fig_layout['shapes'] = [{'type': 'line', 'xref': 'x', 'yref': 'paper', 'x0': mean, 'x1': mean, 'y0': 0, 'y1': 1,
                                     'line': {'color': '#285fcd', 'width': 2, 'dash': 'dash'}}]
    else:
        pairs = [(vx, vy) for vx, vy in zip(values_x, values_y) if vx is not None and vy is not None]
        note = f'{len(pairs)} observations'
        data = [{'type': 'scatter', 'mode': 'markers', 'x': [p[0] for p in pairs], 'y': [p[1] for p in pairs],
                 'marker': {'size': 4, 'color': BLUE, 'opacity': .55}, 'hovertemplate': 'x : %{x}<br>y : %{y}<extra></extra>'}]
    if type_x == 'categorical':
        fig_layout['xaxis']['type'] = 'category'
    if not diagonal and type_y == 'categorical':
        fig_layout['yaxis']['type'] = 'category'
    return note, figure(data, fig_layout, quiet=True)


# ---------------------------------------------------------------- bibliothèque et comparaison
def stored_bar(rows, best, categorical, error_of):
    labels = [f'{i + 1}. {template_label(r["output"].get("kernel")) if r["output"].get("kernel") else r["model"]["name"]}' for i, r in enumerate(rows)]
    fig_layout = layout('Taux d’erreur sur le test (%)' if categorical else 'RMSE sur le test', '',
                        height=max(160, 46 * len(rows) + 70), margin={'l': 220, 'r': 24, 't': 10, 'b': 50}, showlegend=False)
    fig_layout['yaxis'] = {'autorange': 'reversed', 'automargin': True}
    return figure([{'type': 'bar', 'orientation': 'h', 'y': labels, 'x': [error_of(r) for r in rows],
                    'marker': {'color': [TEAL if r is best else BLUE for r in rows]},
                    'text': [r['label'] for r in rows], 'hovertemplate': '%{text}<br>%{x:.4g}<extra></extra>'}], fig_layout, quiet=True)


def compare_parity(rows, a, b, target):
    ys = [r['y'] for r in rows] + [r['a'] for r in rows] + [r['b'] for r in rows]
    lo, hi = (min(ys), max(ys)) if ys else (0, 1)
    return figure([{'x': [lo, hi], 'y': [lo, hi], 'mode': 'lines', 'name': 'Idéal', 'line': {'color': GRAY, 'dash': 'dash', 'width': 1.5}, 'hoverinfo': 'skip'},
                   *[{'x': [r['y'] for r in rows], 'y': [r[k] for r in rows], 'mode': 'markers', 'name': name,
                      'marker': {'color': color, 'size': 6, 'opacity': .75}, 'text': [r['label'] for r in rows],
                      'hovertemplate': '%{text}<br>Réel : %{x:.5g}<br>Prédit : %{y:.5g}<extra>' + name + '</extra>'}
                     for k, name, color in (('b', b, ORANGE), ('a', a, BLUE))]],
                  layout(f'{target} (réel)', 'Prédit'), 'comparaison-parite')


def compare_residuals(rows, a, b, x_name, xs):
    return figure([{'x': xs, 'y': [r['e' + k] for r in rows], 'mode': 'markers', 'name': name, 'marker': {'color': color, 'size': 6, 'opacity': .75},
                    'text': [r['label'] for r in rows], 'hovertemplate': '%{text}<br>%{x:.5g}<br>Erreur : %{y:.4g}<extra>' + name + '</extra>'}
                   for k, name, color in (('b', b, ORANGE), ('a', a, BLUE))],
                  layout(x_name, 'Erreur (prédit − réel)', shapes=[{'type': 'line', 'xref': 'paper', 'x0': 0, 'x1': 1, 'y0': 0, 'y1': 0,
                                                                    'line': {'color': GRAY, 'dash': 'dash', 'width': 1.5}}]), 'comparaison-erreurs')


def compare_histogram(rows, a, b):
    errors = sorted(abs(r[k]) for r in rows for k in ('ea', 'eb'))
    limit = (errors[min(len(errors) - 1, int(.99 * (len(errors) - 1)))] or errors[-1] or 1) if errors else 1
    bins = max(10, min(50, round(math.sqrt(max(1, len(rows))) * 1.2)))
    clip = lambda e: max(-limit, min(limit, e))  # extrêmes regroupés aux bords
    return figure([{'type': 'histogram', 'x': [clip(r['e' + k]) for r in rows], 'name': name, 'opacity': .55, 'marker': {'color': color},
                    'xbins': {'start': -limit, 'end': limit, 'size': 2 * limit / bins}, 'hovertemplate': '%{x}<br>%{y} points<extra>' + name + '</extra>'}
                   for k, name, color in (('a', a, BLUE), ('b', b, ORANGE))],
                  layout('Erreur (extrêmes regroupés aux bords)', 'Nombre de points', barmode='overlay',
                         shapes=[{'type': 'line', 'yref': 'paper', 'x0': 0, 'x1': 0, 'y0': 0, 'y1': 1, 'line': {'color': GRAY, 'dash': 'dash', 'width': 1.5}}]),
                  'comparaison-histogramme')


def compare_groups(groups, a, b, group_name, metric='RMSE'):
    labels = [str(g['g']) for g in groups]
    fig_layout = layout(group_name, metric, barmode='group')
    fig_layout['xaxis']['type'] = 'category'
    return figure([{'type': 'bar', 'x': labels, 'y': [g[k] for g in groups], 'name': name, 'marker': {'color': color},
                    'customdata': [g['n'] for g in groups], 'hovertemplate': '%{x} · %{customdata} pts<br>' + metric + ' %{y:.4g}<extra>' + name + '</extra>'}
                   for k, name, color in (('a', a, BLUE), ('b', b, ORANGE))], fig_layout, 'comparaison-groupes')


def class_heatmap(z, classes, x_label, y_label, color, name, hover):
    fig_layout = layout(x_label, y_label, height=330)
    fig_layout['xaxis'].update(type='category', side='bottom')
    fig_layout['yaxis'].update(type='category', autorange='reversed')
    fig_layout['annotations'] = [{'x': cx, 'y': cy, 'text': str(z[i][j]), 'showarrow': False,
                                  'font': {'color': '#fff' if z[i][j] > .6 * max(max(r) for r in z) else '#1c2b43'}}
                                 for i, cy in enumerate(classes) for j, cx in enumerate(classes) if z[i][j]]
    return figure([{'type': 'heatmap', 'x': classes, 'y': classes, 'z': z, 'colorscale': [[0, '#f5f7fb'], [1, color]], 'showscale': False,
                    'hovertemplate': hover + '<extra></extra>'}], fig_layout, name)


def compare_confusion(rows, key, classes, label, target):
    z = [[sum(r['y'] == cy and r[key] == cx for r in rows) for cx in classes] for cy in classes]
    return class_heatmap(z, classes, f'Prédit par {label}', f'{target} réel', BLUE if key == 'a' else ORANGE, 'comparaison-confusion-' + key,
                         'Réel %{y} · prédit %{x}<br>%{z} lignes')


def compare_agreement(rows, classes, a, b):
    z = [[sum(r['a'] == cy and r['b'] == cx for r in rows) for cx in classes] for cy in classes]
    return class_heatmap(z, classes, b, a, TEAL, 'comparaison-accord', a + ' : %{y} · ' + b + ' : %{x}<br>%{z} lignes')


def design_chart(traces, x_label, y_label, x_category, y_category):
    fig_layout = layout(x_label, y_label, height=380)
    if x_category:
        fig_layout['xaxis']['type'] = 'category'
    if y_category:
        fig_layout['yaxis']['type'] = 'category'
    return figure(traces, fig_layout, quiet=True)
