"""Contenu de la page pour un état donné : tout ce que les gabarits affichent est préparé ici."""
import hashlib
import json
import re
import time

from templates import CATALOG, STRUCTURE, family
from typed_models import category
from . import charts, compare_view, kernel, learning, planner
from .fmt import cell, duration, long_date, num, short_date, template_label
from .state import features, predictions, targets, types

TABS = [('parity', 'Prédictions'), ('learning', 'Précision & tolérance'), ('slices', 'Coupes 1D'), ('data', 'Données'),
        ('matrix', 'Matrice des entrées'), ('distribution', 'Distribution'), ('kernels', 'Noyaux')]
# Vues proposées selon la sélection : un jeu de données seul (configuration), ou un modèle (entraîné, rouvert ou en calcul).
# Le plan d'expériences est une propriété du modèle : il n'est proposé qu'une fois un modèle sélectionné.
DATASET_TABS = [(2, 'Données et configuration', 'config')]
MODEL_TABS = [(3, 'Résultats', 'results'), (5, 'Prédire', 'predictions-view'), (4, 'Plan d’expériences', 'planner'), (2, 'Configuration', 'config')]
TEMPLATE_GROUPS = [('gp', 'Processus gaussiens · avec incertitude', [e['name'] for e in CATALOG if e['family'] == 'GP' and e['group'] == 'base']),
                   ('extended', 'Noyaux GP élargis · CPU seulement', [e['name'] for e in CATALOG if e['group'] == 'extended']),
                   ('structure', 'Structure composée · grammaire SE, LIN, PER, RQ avec + et × (Duvenaud et al.) · CPU seulement',
                    [e['name'] for e in CATALOG if e['group'] == 'structure']),
                   ('point', 'KRR et SVR · sans incertitude · en classification : KRR un contre tous et SVM', [e['name'] for e in CATALOG if e['family'] != 'GP'])]
ROW_HEIGHT, WINDOW = 40, 35


def plain(value):
    """Valeur initiale d'un champ, comme String(nombre) en JS."""
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def current(result, target):
    """Résultat d'une sortie : champs communs + champs de la sortie, data.y = valeurs de cette sortie."""
    outputs = result.get('outputs') or []
    output = next((o for o in outputs if o['target'] == target), outputs[0] if outputs else None)
    if output is None:
        return {**result, 'type': 'numeric'}
    return {**result, **output, 'data': {**result['data'], 'y': result['data']['y_by_target'][output['target']]}}


# ---------------------------------------------------------------- configuration
def template_problem(s, columns):
    if not s.templates:
        return 'Cochez au moins un modèle candidat.'
    return None


def configuration(s, dataset, caps, busy):
    columns = [c['name'] for c in dataset['columns']]
    feats, outs = features(s, columns), targets(s, columns)
    invalid = any((c['invalid'] if s.config[c['name']]['type'] == 'numeric' else c['missing'])
                  for c in dataset['columns'] if c['name'] in feats + outs)
    problem = template_problem(s, columns)
    points = sum(family(n) != 'GP' for n in s.templates)
    only_classes = bool(outs) and all(s.config[n]['type'] == 'categorical' for n in outs)
    some_classes = any(s.config[n]['type'] == 'categorical' for n in outs)
    extended = any(n in TEMPLATE_GROUPS[1][2] + TEMPLATE_GROUPS[2][2] for n in s.templates)
    cuda_disabled = not caps.get('cuda') or only_classes or extended
    if cuda_disabled and s.device == 'cuda':
        s.device = 'cpu'
    custom = kernel.custom_bounds(s.kernel_bounds)
    return dict(
        variables=[dict(index=i, name=n, role=s.config[n]['role'], type=s.config[n]['type'], of=s.config[n].get('of')) for i, n in enumerate(columns)],
        output_choices=[(n, n) for n in outs],
        roles=[('ignore', 'Ignorer'), ('input', 'Entrée'), ('output', 'Sortie')] + ([('prediction', 'Prédiction de…')] if outs else []),
        count=f'{len(feats)} entrée(s) · {len(outs)} sortie(s)' + (f' · {len(predictions(s))} prédiction(s) existante(s)' if predictions(s) else ''),
        data_note='Les lignes incomplètes pour les variables sélectionnées seront exclues du calcul.' if invalid else 'Chaque sortie aura son propre modèle.',
        quality_note='Validation croisée : 3 plis · sans relance par pli.' if s.quality == 'quick' else 'Validation croisée : 5 plis · 2 relances par pli.',
        template_groups=[dict(key=key, title=title, items=[dict(name=n, checked=n in s.templates) for n in names]) for key, title, names in TEMPLATE_GROUPS],
        templates_note=problem or (f'{len(s.templates)} candidat(s) en validation croisée ; le meilleur score est livré.'
                                   + (' Si KRR ou SVR l’emporte, la sortie n’a pas d’intervalle de confiance.' if points else '')
                                   + (' La structure composée est d’abord cherchée sortie par sortie (BIC sur l’apprentissage), '
                                      'puis évaluée par la même validation croisée.' if STRUCTURE in s.templates else '')),
        templates_problem=bool(problem),
        bounds_text=('Bornes élargies après un avertissement : ' + kernel.bounds_text(custom) + '.') if custom else '',
        search_points=s.search_points or caps.get('search_points', 2000),
        search_min=caps.get('min_search_points', 100), search_max=caps.get('max_points', 10000),
        cuda_disabled=cuda_disabled, cuda_label='GPU · ' + caps['gpu'] if caps.get('cuda') else 'GPU · indisponible sur ce serveur',
        device_note=f'{caps.get("host", "")} : {caps.get("reason", "")}' + (' La classification GP est calculée sur CPU.' if only_classes else
                    ' Les sorties numériques peuvent utiliser CUDA ; les classes restent sur CPU.' if some_classes else ''),
        gpu_details=(f'Serveur : {caps.get("host")}\nPython : {caps.get("python")}\nPyTorch : {caps.get("torch_version") or "absent"}\n'
                     f'CUDA PyTorch : {caps.get("cuda_runtime") or "absent"}\nGPU : {caps.get("gpu") or "non accessible"}\n'
                     f'CUDA_VISIBLE_DEVICES : {caps.get("visible_devices") if caps.get("visible_devices") is not None else "non défini"}\n'
                     f'Diagnostic : {caps.get("reason")}\n\nCommande sur le serveur :\n{caps.get("python")} tools/diagnose_gpu.py'),
        can_run=not busy and bool(feats) and bool(outs), feats=feats, outs=outs)


# ---------------------------------------------------------------- exploration des données
def table_window(dataset, top=0):
    rows = dataset['rows']
    start = min(max(0, rows - 15), max(0, int((top - ROW_HEIGHT) // ROW_HEIGHT) - 5))
    end = min(rows, start + WINDOW)
    return dict(start=start, before=start * ROW_HEIGHT, after=(rows - end) * ROW_HEIGHT, columns=len(dataset['columns']),
                rows=[dict(index=start + k + 2, cells=[(cell(v, 8), '' if v is None else str(v)) for v in record])
                      for k, record in enumerate(dataset['records'][start:end])])


def column_values(dataset, name, kind):
    """Valeurs d'une colonne du fichier : nombres (None si invalide) ou catégories (None si vide)."""
    if kind == 'numeric':
        return dataset['numeric_data'][name]
    k = [c['name'] for c in dataset['columns']].index(name)
    return [None if r[k] is None or not str(r[k]).strip() else category(r[k]) for r in dataset['records']]


def matrix(names, scope):
    key = hashlib.sha1(json.dumps(names).encode()).hexdigest()[:8]  # nouvelles cellules quand les variables changent
    return dict(scope=scope, key=key, size=len(names), cells=[dict(i=i, j=j, title=v if i == j else f'{v} en fonction de {h}')
                                                     for i, v in enumerate(names) for j, h in enumerate(names)])


def matrix_cell(dataset, names, kinds, i, j):
    def values(name):
        return column_values(dataset, name, kinds.get(name, 'numeric'))
    vertical, horizontal = names[i], names[j]
    note, fig = charts.matrix_cell(vertical, horizontal, values(horizontal), values(vertical),
                                   kinds.get(horizontal, 'numeric'), kinds.get(vertical, 'numeric'))
    return dict(i=i, j=j, title=vertical if i == j else f'{vertical} en fonction de {horizontal}', note=note, figure=charts.encode(fig))


def stored_results(library, dataset_id, active, busy, columns=(), existing=None):
    """Résultats des modèles entraînés sur ce fichier ou associés à lui, sortie par sortie ; autres modèles à associer ou relancer."""
    every = library.get('models', [])
    names = {m['id']: m['name'] for m in every}
    in_library = any(d['id'] == dataset_id for d in library.get('datasets', []))

    def missing(model):
        return [n for n in (model.get('features') or []) + (model.get('targets') or []) if n not in columns]
    models = [m for m in every if m.get('dataset_ref') == dataset_id or dataset_id in m.get('linked', [])]
    rows = []
    for model in models:
        outputs = model.get('outputs') or [dict(target=(model.get('targets') or [None])[0], kernel=(model.get('kernels') or [None])[0], family='GP',
                                                type='categorical' if (model.get('score') or {}).get('label') == 'Exactitude' else 'numeric',
                                                metrics={'accuracy' if (model.get('score') or {}).get('label') == 'Exactitude' else 'rmse': (model.get('score') or {}).get('value')})]
        rows += [dict(model=model, output=o, label=f'{model["name"]} · {short_date(model["created"])}') for o in outputs]

    def error(row):
        m = row['output'].get('metrics') or {}
        if row['output'].get('type') == 'categorical':
            return None if m.get('accuracy') is None else 100 - m['accuracy']
        return m.get('rmse')
    sections = {}
    for row in rows:
        sections.setdefault(row['output'].get('target') or '—', []).append(row)
    out = []
    for target, items in sections.items():
        categorical = items[0]['output'].get('type') == 'categorical'
        items.sort(key=lambda r: (error(r) is None, error(r) if error(r) is not None else 0, -r['model']['created']))
        best = next((r for r in items if error(r) is not None), None)
        shown = [r for r in items if error(r) is not None]
        table = []
        for r in items:
            m, o, model = r['output'].get('metrics') or {}, r['output'], r['model']
            values = ([num(m['accuracy'], 4) + ' %' if m.get('accuracy') is not None else '—', num(m.get('f1'), 4), num(o.get('cv'), 4)] if categorical
                      else [num(m.get('rmse'), 4), num(m.get('mae'), 4), num(m['coverage'], 3) + ' %' if m.get('coverage') is not None else '—', num(o.get('cv'), 4)])
            associated = model.get('dataset_ref') != dataset_id
            source = (f'Relance de « {names.get(model["relaunched_from"], "modèle supprimé")} »' if model.get('relaunched_from')
                      else f'Associé · entraîné sur {model.get("dataset") or "un autre fichier"}' if associated else model.get('source') or 'Modèle')
            table.append(dict(id=model['id'], name=model['name'], kernel=template_label(o.get('kernel')), features=', '.join(model.get('features') or []),
                              values=values, points=model.get('points') if model.get('points') is not None else '—', best=r is best,
                              active=model['id'] in active, associated=associated, missing=', '.join(missing(model)),
                              origin=source + (f' (+{model.get("added")} points)' if model.get('updates') else '') + f' · {short_date(model["created"])}'))
        out.append(dict(target=target, categorical=categorical, count=len(items), table=table,
                        headers=['Modèle enregistré', 'Modèle retenu', 'Entrées', *(['Exactitude test', 'F1 test', 'Log-loss CV'] if categorical
                                 else ['RMSE test', 'MAE test', 'Couverture 95 %', 'RMSE CV']), 'Points', 'Origine', ''],
                        chart=charts.encode(charts.stored_bar(shown, best, categorical, error)) if shown else None,
                        busy=busy, existing=[name for name, of in (existing or {}).items() if of == target],
                        choices=[(r['model']['id'], f'{template_label(r["output"]["kernel"]) if r["output"].get("kernel") else r["model"]["name"]} · {short_date(r["model"]["created"])}')
                                 for r in items]
                        + [('col:' + name, name + ' (fichier)') for name, of in (existing or {}).items() if of == target]))
        out[-1]['comparable'] = len(out[-1]['choices']) > 1
    others = [dict(id=m['id'], name=m['name'], outputs=', '.join(m.get('targets') or []), features=', '.join(m.get('features') or []),
                   kernels=', '.join(template_label(k) for k in m.get('kernels') or [] if k), dataset=m.get('dataset') or '—',
                   created=short_date(m['created']), missing=', '.join(missing(m)))
              for m in every if m not in models] if in_library else []
    return dict(count=len(models), sections=out, others=others, in_library=in_library)


# ---------------------------------------------------------------- résultats
def analysis_info(r, restored):
    workers = r.get('workers') or 1
    added = len((r.get('data') or {}).get('added') or [])
    lines = [f'{len(r["features"])} entrées · {len(r.get("targets") or [r["target"]])} sorties · {r["train_count"]} points d’apprentissage · '
             f'{r["test_count"]} points de test' + (f' · {added} point(s) ajouté(s)' if added else '') + f' · {r.get("dropped", 0)} ligne(s) exclue(s) · '
             f'{r.get("folds")} plis · {num(r.get("seconds"), 3)} s'
             + ((f' sur GPU + {workers - 1} processus CPU' if r.get('device') == 'cuda' else f' sur {workers} processus') if workers > 1 else '') + '.',
             f'Les métriques viennent du modèle ajusté sur l’apprentissage seul et évalué sur le test réservé ; le modèle livré est ensuite réentraîné sur les {r.get("model_count")} points.'
             if r.get('fit_scope') == 'all' else 'Modèle livré ajusté sur l’apprentissage seul.',
             f'Gros jeu de données : noyau et hyperparamètres choisis sur un sous-échantillon de {r["search_count"]} points, puis modèles ajustés sur tous les points avec ces hyperparamètres.'
             if r.get('search_count') else None,
             'Modèles indépendants par sortie.', f'Graine : {r.get("split_seed") or r.get("seed")}.',
             'Modèle rouvert sans entraînement ; prédictions sur CPU.' if restored else None]
    return '\n'.join(line for line in lines if line)


def metric_cards(r):
    m = r['metrics']
    if r['type'] == 'categorical':
        return [('Exactitude', num(m['accuracy']) + ' %', 'Sur les données de test'), ('F1 macro', num(m['f1']), 'Moyenne sur les classes'),
                ('Log-loss', num(m['log_loss']), 'Plus faible = meilleur')]
    coverage = (('Couverture à 95 %', '—', f'Pas d’intervalle : {r.get("family")} sans incertitude') if m.get('coverage') is None
                else ('Couverture à 95 %', num(m['coverage'], 3) + ' %', 'Points dans l’intervalle'))
    return [('Erreur RMSE', num(m['rmse']), 'Sur le test réservé'), ('Erreur MAE', num(m['mae']), 'Sur le test réservé'), coverage]


def kernels_tab(r, result, variant, restored):
    ranking = [dict(cells=[template_label(k['name']), cell(k.get('score', k.get('rmse'))), cell(k.get('std')), cell(k.get('seconds')), cell(k.get('warnings', 0))],
                    selected=k['name'] == r['kernel']) for k in r['ranking']]
    baselines = None
    if r.get('baselines'):
        def params(b):
            lengths = list((b.get('lengths') or {}).items())
            shown = [f'ℓ {k} = {num(v, 3)}' for k, v in lengths[:4]] + (['…'] if len(lengths) > 4 else [])
            names = {'alpha': 'α', 'epsilon': 'ε', 'T': 'T'}
            return ' · '.join([f'{names.get(k, k)} = {num(v, 3)}' for k, v in b['params'].items()] + shown)
        winner = next((k for k in r['ranking'] if k['name'] == r['kernel']), r['ranking'][0])
        classifying = r.get('type') == 'categorical'
        tested = (lambda m: [m.get('accuracy'), m.get('log_loss')]) if classifying else (lambda m: [m.get('rmse'), m.get('mae')])
        gp_row = [[template_label(r['kernel']), winner.get('score', winner.get('rmse')), winner.get('std'), *tested(r['metrics']),
                   'voir ci-dessous', winner.get('seconds')]] if (r.get('family') or 'GP') == 'GP' else []
        rows = gp_row + [[b['name'], b['score'], b['std'], *tested(b), params(b), b['seconds']] for b in r['baselines']]
        baselines = dict(rows=[dict(cells=[cell(v) for v in row], selected=row[0] == template_label(r['kernel'])) for row in rows],
                         headers=['Modèle', 'Log-loss CV' if classifying else 'Score CV', 'Écart-type',
                                  *(['Exactitude test (%)', 'Log-loss test'] if classifying else ['RMSE test', 'MAE test']), 'Paramètres', 'Durée (s)'],
                         title='KRR et SVM (classification) sur le test réservé' if classifying else 'KRR et SVR sur le test réservé',
                         note=('Mêmes plis et même test réservé que le GP. KRR : régression ridge à noyau sur les indicatrices ±1 de chaque classe '
                               '(un contre tous), longueurs et α minimisant l’erreur « laisser un point de côté ». SVM : un SVC par classe, '
                               'longueurs de la KRR RBF, C choisi par validation interne. Les scores deviennent des probabilités par '
                               'softmax(T · score), la température T étant ajustée hors pli. Classement par log-loss, comme le GP.') if classifying else
                              ('Mêmes plis de validation croisée et même test réservé que le GP. Chaque modèle apprend une longueur par entrée : '
                               'la KRR minimise l’erreur « laisser un point de côté » (L-BFGS-B), la SVR reprend les longueurs de la KRR RBF et '
                               'optimise C et ε par validation croisée interne. Le modèle livré est celui qui a le meilleur score de validation '
                               'croisée ; KRR et SVR ne fournissent pas d’intervalle.'))
    diagnostics = None
    if r.get('bound_diagnostics'):
        variants = r.get('kernel_variants') or []
        formula, definitions, parameters = kernel.kernel_math(r, variant)
        diagnostics = dict(variants=[v['label'] for v in variants], variant=variant, title='Modèle retenu · ' + template_label(r['kernel']),
                           equations=[formula, *definitions], point=bool(r.get('family')) and r['family'] != 'GP',
                           parameters=[dict(name=d['name'], symbol=d['symbol'], group=d['group'], color=kernel.PALETTE[d['group']],
                                            value=cell(d.get('value')), lower=cell(d.get('lower')), upper=cell(d.get('upper')), hit=d.get('hit'),
                                            position='⚠ Borne minimale' if d.get('hit') == 'lower' else '⚠ Borne maximale' if d.get('hit') == 'upper' else 'Dans les bornes')
                                       for d in parameters],
                           note=' '.join(dict.fromkeys(d['explanation'] for d in parameters if d.get('hit') and d.get('explanation'))))
    structure = None
    if r.get('structure_search'):
        found = r['structure_search']
        inputs = ', '.join(f'{i + 1} = {e["name"]}' for i, e in enumerate(r.get('input_schema') or []))
        structure = dict(rows=[dict(cells=[cell(step['depth']), step['kernel'].split(' : ', 1)[1], cell(step['bic']), cell(step['candidates']),
                                           cell(step.get('margin'))], selected=step['kernel'] == found['kernel']) for step in found['steps']],
                         note=(f'Recherche gloutonne sur {found["points"]} points d’apprentissage, profondeur maximale {found["depth"]} : '
                               'à chaque étape, le meilleur noyau reçoit un terme (+ B), un facteur (× B) ou un noyau de base remplacé, '
                               'et le plus petit BIC = −2 log vraisemblance + nombre de paramètres × log n est gardé. '
                               'Arrêt dès que le BIC ne baisse plus. ' + (f'Entrées : {inputs}.' if inputs else '')))
    warnings = result.get('warnings') or []
    _, changes = kernel.proposed_bounds(result)
    if restored:
        # Modèle rouvert : on montre le modèle choisi, pas la comparaison des candidats de l'entraînement.
        return dict(title='Modèle · ' + template_label(r['kernel']),
                    description='Modèle rouvert : hyperparamètres appris et bornes du noyau enregistré.',
                    ranking=None, ranking_headers=None, baselines=None, diagnostics=diagnostics, structure=None, warnings=warnings,
                    changes=changes, restored=restored, show_warnings=bool(warnings) or bool(kernel.bound_hits(result)))
    return dict(title=f'Comparaison des {len(r["ranking"])} modèles candidats',
                description='Classement par score moyen de la validation croisée, mêmes plis pour tous. Le meilleur est livré ; KRR, SVR et SVM ne donnent pas d’incertitude sur le modèle.',
                ranking=ranking, ranking_headers=['Modèle', (r.get('score_name') or 'RMSE') + ' CV', 'Écart-type', 'Durée (s)', 'Alertes'],
                baselines=baselines, diagnostics=diagnostics, structure=structure, warnings=warnings, changes=changes, restored=restored,
                show_warnings=bool(warnings) or bool(kernel.bound_hits(result)))


def learning_tab(s, r):
    a = learning.analysis(s.tolerances, r)
    level, title, lines = learning.verdict(s.tolerances, r, a)
    categorical, current_tol = r['type'] == 'categorical', s.tolerances.get(r['target'])
    typical = 0 if categorical else learning.typical_value(r)
    hint = ('Sur 100 prédictions, au plus x seraient fausses. Cette valeur règle aussi les feux de l’onglet Prédire.' if categorical else
            f'Dans 95 % des cas, l’écart avec le calcul éléments finis resterait sous x % de la valeur typique de {r["target"]} '
            f'(moyenne des |valeurs| ≈ {num(typical, 4)}). Cette valeur règle aussi les feux de l’onglet Prédire.')
    if not categorical and current_tol and current_tol['mode'] == 'abs':
        hint += f' Une tolérance absolue de ±{num(current_tol["value"], 4)} est actuellement définie dans Prédire ; une saisie ici la remplace.'
    draft = s.drafts.get('accuracy:' + r['target'])
    updates = r.get('updates') or []
    history = [[long_date(u['date']), u['filename'], f'{u["rows"]}' + (f' (+{u["dropped"]} incomplète(s))' if u.get('dropped') else ''),
                f'{u["count_before"]} → {u["count_after"]} points',
                num((u['metrics_before'].get(r['target']) or {}).get('accuracy'), 4) + ' %' if categorical else cell((u['metrics_before'].get(r['target']) or {}).get('rmse')),
                num(r['metrics']['accuracy'], 4) + ' %' if categorical else cell(r['metrics']['rmse'])] for u in updates]
    return dict(categorical=categorical, target=r['target'], value=draft if draft is not None else learning.accuracy_value(s.tolerances, r),
                invalid=draft is not None and draft.strip() != '' and not learning.tolerance(s.tolerances, r['target']),
                hint=hint, level=level, verdict_title=title, verdict_lines=lines, estimate=learning.estimate(a),
                chart_note=('Courbe indisponible pour ce modèle.' if not a else
                            f'{a["curve"]["label"]} sur le test réservé selon le nombre de points d’apprentissage (sous-échantillons tirés au hasard, moyenne ± écart-type). '
                            'Échelles logarithmiques. Le point d’intersection entre la tendance pointillée et la ligne rouge donne le nombre de points estimé.'),
                chart=charts.encode(charts.learning_chart(a)) if a else None,
                history_headers=['Date', 'Fichier', 'Points ajoutés', 'Modèle', 'Exactitude avant intégration' if categorical else 'RMSE avant intégration',
                                 'Exactitude au test initial' if categorical else 'RMSE au test initial'], history=history,
                description='Quel taux d’erreur pouvez-vous accepter ? Le site estime si les données actuelles suffisent.' if categorical else
                'Quelle erreur pouvez-vous accepter par rapport au calcul éléments finis ? Le site estime si les données actuelles suffisent.')


def results(s, result, dataset, restored):
    r = current(result, s.target)
    tab = s.tab
    out = dict(outputs=[dict(target=o['target'], label=o['target'] + (' · classification' if o.get('type') == 'categorical' else ' · régression'))
                        for o in result.get('outputs') or [result]],
               target=r['target'], metrics=metric_cards(r), best=f'{r["target"]} · modèle retenu : {template_label(r["kernel"])} · {r["device"].upper()}',
               info=analysis_info(result, restored), tab=tab, tabs=TABS, features=r['features'])
    hits = kernel.bound_hits(result)
    out['alerts'] = len(result.get('warnings') or []) or len(hits)
    if tab == 'matrix':
        out.update(title='Matrice des entrées du modèle', description='', matrix=matrix(r['features'], 'result'))
    elif tab == 'learning':
        out.update(title='Précision · ' + r['target'], learning=learning_tab(s, r))
        out['description'] = out['learning']['description']
    elif tab == 'parity':
        if r['type'] == 'categorical':
            out.update(title='Matrice de confusion · ' + r['target'], description='Test indépendant · lignes : classe réelle ; colonnes : classe prédite.')
        else:
            out.update(title='Valeurs réelles et prédites', description=f'{r["target"]} · Les barres représentent l’intervalle prédictif nominal à 95 %.'
                       if (r.get('parity') or {}).get('std') else f'{r["target"]} · {template_label(r["kernel"])} : prédiction ponctuelle, sans intervalle.')
        out['figure'] = charts.encode(charts.parity(r))
    elif tab == 'slices':
        index = s.slice if 0 <= s.slice < len(r['slices']) else 0
        out.update(title='Réponse du modèle selon ' + r['slices'][index]['name'], slice=index, figure=charts.encode(charts.slice_plot(r, index)),
                   description='Les autres entrées sont fixées à leur médiane numérique ou à leur catégorie la plus fréquente dans l’apprentissage.')
    elif tab == 'data':
        ix = int(s.axes['x']) if s.axes['x'].isdigit() and int(s.axes['x']) < len(r['features']) else 0
        y = s.axes['y'] if s.axes['y'] == 'target' or (s.axes['y'].isdigit() and int(s.axes['y']) < len(r['features'])) else 'target'
        z = s.axes['z'] if s.axes['z'] == '' or (s.axes['z'].isdigit() and int(s.axes['z']) < len(r['features'])) else ''
        out.update(title='Répartition des données', description='Choisissez les entrées à représenter. La couleur indique la sortie sélectionnée.',
                   axes=dict(x=str(ix), y=y, z=z), figure=charts.encode(charts.data_plot(r, ix, y, z)))
    elif tab == 'distribution':
        fig, ranges = charts.distribution(r)
        out.update(title='Distribution de ' + r['target'], figure=charts.encode(fig), ranges=ranges,
                   description='Effectifs des classes dans toutes les observations retenues.' if r['type'] == 'categorical' else '')
    else:
        out['kernels'] = kernels_tab(r, result, s.kernel_class, restored)
        out.update(title=out['kernels']['title'], description=out['kernels']['description'])
    return out


# ---------------------------------------------------------------- prédiction
def prediction(s, result):
    values = (s.prediction or {}).get('values') or {}
    fields = []
    for index, r in enumerate(result['input_ranges']):
        categorical = r.get('type') == 'categorical'
        fields.append(dict(index=index, name=r['name'], categorical=categorical, categories=r.get('categories') or [],
                           value=values.get(r['name'], r.get('mode') if categorical else plain(r['median'])),
                           hint='Modalités de l’apprentissage' if categorical else f'Apprentissage : {num(r["minimum"], 6)} à {num(r["maximum"], 6)}'))
    drafts = s.drafts
    tolerance_fields = []
    for o in result.get('outputs') or [result]:
        name, categorical = o['target'], o.get('type') == 'categorical'
        stored = s.tolerances.get(name) or {}
        draft = drafts.get('tolerance:' + name)
        tolerance_fields.append(dict(name=name, categorical=categorical, placeholder='ex. 90' if categorical else 'ex. 0,05',
                                     value=draft if draft is not None else (num(stored['value'], 12).replace(' ', '') if stored.get('value') else ''),
                                     invalid=bool(draft and draft.strip()) and not learning.tolerance(s.tolerances, name),
                                     modes=[('prob', 'Confiance minimale (%)')] if categorical else [('abs', '± valeur absolue'), ('rel', '± % de la prédiction')],
                                     mode=stored.get('mode') or ('prob' if categorical else 'abs')))
    return dict(fields=fields, tolerances=tolerance_fields, output=prediction_output(s, result), error=(s.prediction or {}).get('error'))


def prediction_output(s, result):
    p = (s.prediction or {}).get('result')
    if not p:
        return None
    outputs = p.get('outputs') or {p['target']: {**p, 'type': 'numeric'}}
    by_target = {o['target']: o for o in result.get('outputs') or [{**result, 'type': 'numeric'}]}
    outside = bool(p['outside'])
    cards = []
    for name in result.get('targets') or [p['target']]:
        value, output = outputs[name], by_target.get(name, {'target': name, 'type': 'numeric'})
        if value['type'] == 'categorical':
            title = f'{name} : {value["label"]}'
            detail = ' · '.join(f'{label} : {num(prob * 100, 3)} %' for label, prob in value['probabilities'].items())
        else:
            title = f'{name} prédit = {num(value["mean"], 8)}'
            detail = (f'Prédiction ponctuelle ({template_label(output.get("kernel"))}) : ce modèle ne fournit pas d’intervalle.' if value.get('lower') is None
                      else f'Intervalle prédictif nominal à 95 % : [{num(value["lower"], 8)} ; {num(value["upper"], 8)}]')
        cards.append(dict(title=title, detail=detail, light=learning.light(s.tolerances, output, value, outside)))
    return dict(cards=cards, outside=', '.join(p['outside']) if outside else '')


# ---------------------------------------------------------------- bibliothèque
def library_items(content, dataset_id, busy):
    active = content.get('active_models') or []

    def details(kind, item):
        if kind == 'datasets':
            return [f'{num(item.get("rows"), 6)} lignes · {item.get("columns")} colonnes',
                    (f'{item["models"]} modèle{"s" if item["models"] > 1 else ""} · ' if item.get('models') else '') + short_date(item.get('created'))]
        score = item.get('score') or {}
        score_text = None if score.get('value') is None else f'{score["label"]} {num(score["value"], 3)}' + (f' {score["unit"]}' if score.get('unit') else '')
        return [' · '.join(v for v in ((item.get('kernels') or [None])[0], score_text) if v), f'{item.get("source") or "Modèle"} · {short_date(item.get("created"))}']
    out = {}
    for kind in ('models', 'datasets'):
        out[kind] = [dict(id=item['id'], name=item['name'], details=[d for d in details(kind, item) if d],
                          active=item['id'] in active if kind == 'models' else item['id'] == dataset_id) for item in content.get(kind) or []]
    out['busy'] = busy
    return out


# ---------------------------------------------------------------- page
def tabs_for(s, has_dataset):
    if s.trained or s.pending:
        return MODEL_TABS
    return DATASET_TABS if has_dataset else []


def step_disabled(number, busy, tabs, has_result, feats):
    return busy or number not in [n for n, _, _ in tabs] or (number in (3, 5) and not has_result) or (number == 4 and not feats)


def download_name(core, s, suffix):
    entry = core.dataset_entry(s.dataset_id) if s.dataset_id else None
    base = re.sub(r'[^\w.-]', '-', (entry[1]['filename'] if entry else 'modele').rsplit('.', 1)[0])[:80]
    return f'{base}-{suffix}'


def page(core, s):
    caps = core.capability_data()
    busy = core.running()
    dataset = None
    if s.dataset_id:
        entry = core.dataset_entry(s.dataset_id)
        if entry is None:
            from .state import reset
            reset(s)
            s.error = 'Ce fichier n’est plus disponible. Importez-le à nouveau.'
        else:
            dataset = entry[1]
    job = None
    if s.job_id:
        with core.lock:
            job = core.jobs.get(s.job_id)
        if job is None:
            from .state import forget_result
            forget_result(s)
            s.step, s.error = (2 if dataset else 1), 'Ce modèle n’est plus disponible. Relancez l’analyse depuis vos données.'
    running = bool(job) and job['status'] == 'running'
    result = job['result'] if job and job['status'] == 'done' else None
    columns = [c['name'] for c in dataset['columns']] if dataset else []
    feats = features(s, columns)
    if not dataset:
        s.step = 1
    step = s.step
    tabs = tabs_for(s, bool(dataset))
    if step not in [n for n, _, _ in tabs] and tabs:
        s.step = step = tabs[0][0]
    steps = [dict(number=number, label=label, controls=controls, active=number == step,
                  disabled=step_disabled(number, busy, tabs, bool(result), feats)) for number, label, controls in tabs]
    if not dataset:
        view = 'welcome'
    elif step == 4 and result:
        view = 'planner'
    elif step == 5 and result:
        view = 'predictions'
    elif step == 3 and running:
        view = 'progress'
    elif step == 3 and result:
        view = 'results'
    else:
        view = 'preview'
    status = s.note or ({'planner': 'Modèle disponible', 'predictions': 'Modèle disponible', 'progress': 'Calcul en cours',
                         'results': 'Modèle rouvert' if s.restored else 'Analyse terminée', 'preview': 'Données importées', 'welcome': ''}[view])
    ctx = dict(s=s, busy=busy, mode='model' if tabs is MODEL_TABS else 'dataset' if dataset else 'welcome', step=step, steps=steps, view=view, status=status, trained=s.trained, result=result is not None,
               job_id=s.job_id,
               panel_title={5: 'Prédire', 4: 'Plan d’expériences', 3: 'Entraînement' if running else 'Résultats'}.get(step, 'Données'),
               dataset=dataset, downloads=list(s.downloads), file_name=(dataset or {}).get('filename', ''),
               report_name=download_name(core, s, 'rapport-complet.pdf'), csv_name=download_name(core, s, 'predictions.csv'))
    s.downloads = []
    if dataset:
        ctx['file_meta'] = f'{dataset["rows"]} lignes · {len(dataset["columns"])} colonnes'
        ctx['file_kind'] = 'XLSX' if dataset['filename'].lower().endswith('.xlsx') else 'CSV'
        ctx['config'] = configuration(s, dataset, caps, busy)
    library = core.library_content(s.job_id or '')
    ctx['library'] = library_items(library, s.dataset_id, busy)
    if view == 'preview':
        ctx['table'] = table_window(dataset, s.table_top)
        ctx['headers'] = columns
        ctx['stored'] = stored_results(library, dataset['id'], library.get('active_models') or [], busy, columns, predictions(s))
        if s.input_tab == 'matrix':
            ctx['matrix'] = matrix(feats, 'input')
    if view == 'progress':
        ctx['progress'] = progress(job)
    if view == 'results':
        ctx['results'] = results(s, result, dataset, s.restored)
    if view == 'predictions':
        ctx['prediction'] = prediction(s, result)
        ctx['excel'] = excel(s, result)
    if view == 'planner':
        ctx['planner'] = planner_view(s, result)
    if s.compare:
        ctx['compare'] = compare_view.view(s.compare)
    return ctx


def progress(job):
    return dict(title=job.get('title') or 'Préparation de l’analyse…', detail=job.get('detail') or 'Le calcul s’exécute sur votre machine.',
                percent=job.get('progress', 0), elapsed=duration(time.time() - job.get('started', time.time())))


def excel(s, result):
    state = s.excel or {}
    return dict(state=state, features=result['features'], targets=result.get('targets') or [result['target']])


def planner_view(s, result):
    p = s.planner
    outputs = result.get('outputs') or [{**result, 'type': 'numeric'}]
    focus = planner.focus_output(p, result)
    variables = []
    for j, (r, d) in enumerate(zip(p['schema'], p['domain'])):
        variables.append(dict(index=j, name=r['name'], categorical=r['type'] == 'categorical', domain=d, open=len(p['schema']) <= 8))
    constraints = []
    for k, rule in enumerate(p['constraints']):
        item = dict(index=k, rule=rule, types=planner.available_types(p['schema']))
        if rule['type'] == 'linear':
            item['coefficients'] = [(m, name, rule['coefficients'][name]) for m, name in enumerate(planner.numeric_names(p['schema']))]
            item['operators'] = planner.operators('linear', False)
        else:
            left = planner.entry(p['schema'], rule['left'])
            categorical = left['type'] == 'categorical'
            item.update(lefts=planner.left_choices(rule['type'], p['schema']), operators=planner.operators(rule['type'], categorical),
                        rights=[x['name'] for x in p['schema'] if (x['type'] == 'categorical') == categorical], categorical=categorical,
                        categories=left.get('categories') or [])
        constraints.append(item)
    axes_x = [(f'feature:{j}', r['name']) for j, r in enumerate(p['schema'])]
    axes_y = [('', 'Projection 1D'), *axes_x, *[('output:' + o['target'], o['target'] + ' prédit') for o in outputs]]
    table = planner.table(p) if p['proposals'] else None
    return dict(p=p, variables=variables, constraints=constraints, outputs=[o['target'] for o in outputs],
                active=p['mode'] == 'active', focus_output=focus, classes=(focus or {}).get('classes') or [],
                mode_note=('Le LHS forme un réservoir. Le modèle choisit des points éloignés et incertains, puis diversifie le lot. '
                           'Les distributions décrivent le réservoir, pas nécessairement le lot retenu.') if p['mode'] == 'active'
                else 'Plan LHS indépendant du modèle. Le LHS répartit les quantiles selon la loi choisie pour chaque entrée.',
                count_max='200' if p['mode'] == 'active' else '3000', distributions=planner.DISTRIBUTIONS, axes_x=axes_x, axes_y=axes_y,
                chart=charts.encode(planner.chart(p, result)),
                table=dict(headers=table[0], rows=[[cell(v) for v in row] for row in table[1]]) if table else None,
                diagnostics=(p['proposals'] or {}).get('method') or '')

