"""Ajout de nouveaux résultats (calculs EF) à un modèle déjà entraîné.

1. Le modèle actuel prédit d'abord les nouveaux points : c'est un test
   réellement indépendant, mesuré avant toute intégration.
2. Les points sont ajoutés aux données ; chaque sortie est réajustée avec le
   même noyau, en partant des hyperparamètres actuels (démarrage à chaud).
Aucune nouvelle sélection de noyau n'est faite : relancer une analyse complète
pour cela.
"""
import copy
from datetime import datetime
from time import perf_counter
import numpy as np
import pandas as pd
from models import search_options
from typed_models import InputEncoder, ModelBundle
from study import typed_frame, kernel_template, final_restarts, describe_inputs, slice_plots, output_details
from baselines import refit_point_model
from fitting import run_tasks, fit_model, warm_kernel, regression_metrics, classification_metrics, MAX_POINTS, SEARCH_POINTS, search_limit


def evaluate_before(bundle, raw, ys, types):
    """Erreur du modèle actuel sur les nouveaux points, avant intégration."""
    encoded = bundle.encoder.transform(raw, allow_unknown=True)
    metrics = {}
    for name, entry in bundle.outputs.items():
        if types[name] == 'categorical':
            metrics[name] = classification_metrics(entry['model'], encoded, ys[name])[0]
        else:
            metrics[name] = regression_metrics(entry['model'], encoded, ys[name])[0]
    return metrics


def add_results(job, dataset_frame, new_frame, filename, progress):
    start = perf_counter()
    # Copie profonde : le modèle précédent reste intact et consultable.
    bundle, result, options = job['model'], copy.deepcopy(job['result']), job['options']
    if not isinstance(bundle, ModelBundle):
        raise ValueError('Ce modèle d’ancien format ne peut pas être complété. Relancez une analyse sur le fichier complet.')
    features, targets, types = result['features'], result['targets'], result['column_types']
    missing = [c for c in features+targets if c not in new_frame.columns]
    if missing:
        raise ValueError('Colonnes absentes du fichier ajouté : '+', '.join(missing)+'. Les noms doivent être identiques à ceux du modèle.')
    selected = typed_frame(new_frame, features+targets, types).dropna()
    dropped = len(new_frame)-len(selected)
    if not len(selected):
        raise ValueError('Aucune ligne complète (toutes les entrées et sorties renseignées) dans le fichier ajouté.')
    old_x = np.array(result['data']['x'], dtype=object)
    if len(old_x)+len(selected) > MAX_POINTS:
        raise ValueError(f'Le modèle dépasserait {MAX_POINTS} points ({len(old_x)} + {len(selected)}).')
    new_x = selected[features].to_numpy(dtype=object)
    new_y = {t: selected[t].to_numpy(dtype=str if types[t] == 'categorical' else float) for t in targets}
    progress(5, 'Évaluation avant intégration', f'{len(selected)} nouveau(x) point(s) prédits par le modèle actuel')
    before = evaluate_before(bundle, new_x, new_y, types)
    known = {tuple(map(str, row)) for row in old_x}
    repeated = sum(tuple(map(str, row)) in known for row in new_x)

    raw = np.concatenate([old_x, new_x])
    ys = {t: np.concatenate([np.asarray(result['data']['y_by_target'][t], dtype=str if types[t] == 'categorical' else float), new_y[t]])
          for t in targets}
    schema = [dict(name=e['name'], type=e['type']) for e in result['input_schema']]
    encoder = InputEncoder(schema).fit(raw)
    X = encoder.transform(raw)
    search, bounds = search_options(options)
    device = 'cpu' if job.get('restored') else options['device']
    outputs = {o['target']: o for o in result['outputs']}
    tasks = []
    cold = []
    limit = search_limit(options, SEARCH_POINTS)
    large = len(raw) > limit
    rng = np.random.RandomState(len(raw))
    # KRR/SVR livrées : mêmes hyperparamètres, ajustement direct sur toutes les données.
    point = {t: bundle.outputs[t]['model'] for t in targets if getattr(bundle.outputs[t]['model'], 'uncertainty', True) is False}
    gp_targets = [t for t in targets if t not in point]
    for t in gp_targets:
        categorical = types[t] == 'categorical'
        template = kernel_template(X.shape[1], outputs[t]['kernel'], categorical, search, bounds)
        kernel, restarts = warm_kernel(template, bundle.outputs[t]['model'], final_restarts(result['quality']))
        if restarts:
            cold.append(t)
        ids = np.arange(len(raw))
        if large:  # gros jeu : hyperparamètres réoptimisés sur un sous-échantillon
            for _ in range(20):
                ids = np.sort(rng.choice(len(raw), limit, replace=False))
                if not categorical or len(set(ys[t][ids])) == len(set(ys[t])):
                    break
        tasks.append((categorical, kernel, X[ids], ys[t][ids], restarts, 'cpu' if categorical else device))
    fitted = run_tasks(fit_model, tasks, device, lambda n: progress(int(10+(40 if large else 80)*n/len(tasks)), 'Mise à jour des modèles',
                       f'{n}/{len(tasks)} sortie(s) réajustée(s) à partir des hyperparamètres actuels'
                       + (f' · sous-échantillon de {limit} points' if large else '')), len(tasks[0][2])) if tasks else []
    if large and tasks:  # puis posterior sur tous les points, hyperparamètres fixés
        tasks = [(task[0], warm_kernel(kernel_template(X.shape[1], outputs[t]['kernel'], task[0], search, bounds), model, 0)[0],
                  X, ys[t], None, task[5]) for t, task, (model, _, _) in zip(gp_targets, tasks, fitted)]
        fitted = run_tasks(fit_model, tasks, device, lambda n: progress(int(50+40*n/len(tasks)), 'Mise à jour des modèles',
                           f'{n}/{len(tasks)} sortie(s) ajustée(s) sur les {len(raw)} points'), len(raw))
    models, messages = {}, list(result['warnings'])
    for t, (model, alerts, _) in zip(gp_targets, fitted):
        models[t] = dict(type=types[t], model=model)
        messages.extend(alerts)
    for t, model in point.items():
        models[t] = dict(type=types[t], model=refit_point_model(model, X, ys[t], encoder.names))
    models = {t: models[t] for t in targets}  # ordre des sorties conservé
    if cold:
        messages.append('Nouvelle modalité d’entrée : démarrage standard (sans départ à chaud) pour '+', '.join(cold)+'.')

    progress(92, 'Préparation des graphiques', 'Coupes et plages mises à jour')
    ranges, baseline = describe_inputs(raw, encoder.schema)
    count_before = len(old_x)
    for t in targets:
        categorical = types[t] == 'categorical'
        output = outputs[t]
        output.update(output_details(models[t]['model'], encoder, categorical))
        output['slices'] = slice_plots(models[t]['model'], encoder, ranges, baseline, raw, ys[t], categorical)
        curve = output.setdefault('learning_curve', dict(metric='error_rate' if categorical else 'rmse',
                                  label='Taux d’erreur' if categorical else 'RMSE', points=[], updates=[]))
        curve['updates'].append(dict(n=count_before, value=before[t]['error_rate' if categorical else 'rmse'],
                                     count=len(selected), filename=filename))
    update = dict(filename=filename, date=datetime.now().isoformat(timespec='seconds'), rows=len(selected),
                  dropped=dropped, repeated=repeated, count_before=count_before, count_after=len(raw),
                  metrics_before=before, cold=cold, seconds=perf_counter()-start)
    data = result['data']
    added = list(data.get('added', [])) + list(range(count_before, len(raw)))
    new_result = dict(result, outputs=list(outputs.values()), input_schema=encoder.schema, input_ranges=ranges,
                      data=dict(data, x=raw.tolist(), y=ys[targets[0]].tolist(), y_by_target={t: ys[t].tolist() for t in targets},
                                added=added),
                      model_count=len(raw), fit_scope='all', updates=list(result.get('updates', []))+[update],
                      warnings=list(dict.fromkeys(messages)))
    new_result.update(outputs[result['target']])
    new_result['target'] = result['target']

    # Les nouvelles lignes complètent aussi les données du fichier (tableau, rapport).
    extra = new_frame.loc[selected.index].reindex(columns=dataset_frame.columns)
    merged = pd.concat([dataset_frame, extra], ignore_index=True)
    progress(99, 'Mise à jour terminée', f'{len(selected)} point(s) ajouté(s)')
    return new_result, ModelBundle(encoder, models), merged, update
