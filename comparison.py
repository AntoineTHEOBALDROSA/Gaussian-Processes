"""Comparaison de deux modèles enregistrés sur les lignes d'un même jeu de données.

Deux jeux de points, comme dans le comparateur Excel (une feuille par jeu) :
- « Test commun » : lignes réservées au test par les deux modèles. Les
  prédictions sont celles des modèles évalués (entraînés sans ces lignes),
  relues dans le CSV de test enregistré avec chaque modèle : comparaison juste.
- « Tout le jeu » : toutes les lignes complètes, prédites par les modèles
  livrés (réajustés sur toutes les données) ; la colonne « Jeu de test »
  indique quelles lignes chaque modèle avait réservées.
"""
import io
import json
import numpy as np
import pandas as pd
from study import typed_frame
from typed_models import ModelBundle

ROLE = 'Jeu de test'
LINE = 'Ligne'


def model_label(meta, result, target):
    output = next((o for o in result.get('outputs') or [result] if o.get('target') == target), result)
    kernel, family = output.get('kernel') or meta.get('name') or 'Modèle', output.get('family', 'GP')
    return 'GP · ' + kernel if family == 'GP' else kernel


def test_predictions(csv, target):
    """{indice de ligne du jeu : (réel, prédit)} d'après le CSV de test du modèle."""
    if not csv:
        return {}
    frame = pd.read_csv(io.BytesIO(csv), sep=';', decimal=',', encoding='utf-8-sig')
    actual, predicted = target + ' réel', target + ' prédit'
    if not {'ligne_donnees', actual, predicted} <= set(frame.columns):
        return {}
    out = {}
    for line, y, p in zip(frame['ligne_donnees'], pd.to_numeric(frame[actual], errors='coerce'),
                          pd.to_numeric(frame[predicted], errors='coerce')):
        if np.isfinite(y) and np.isfinite(p):
            out[int(line) - 1] = (float(y), float(p))
    return out


def json_value(value):
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return None
    if isinstance(value, (bool, np.bool_)):
        return str(value)
    if isinstance(value, (int, float, np.integer, np.floating)):
        return float(value)
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    return str(value)


def compare_models(frame, entries, target):
    """entries : deux tuples (meta, manifest, csv, bundle). Renvoie les jeux de points à comparer."""
    if len(entries) != 2:
        raise ValueError('Choisissez exactement deux modèles à comparer.')
    if entries[0][0].get('id') == entries[1][0].get('id'):
        raise ValueError('Choisissez deux modèles différents.')
    models = []
    for meta, manifest, csv, bundle in entries:
        result = manifest['result']
        targets = result.get('targets') or [result['target']]
        name = meta.get('name') or 'Modèle'
        if target not in targets:
            raise ValueError(f'Le modèle « {name} » ne prédit pas la sortie {target}.')
        if result['column_types'].get(target) != 'numeric':
            raise ValueError('La comparaison point par point concerne les sorties numériques (régression).')
        if not isinstance(bundle, ModelBundle):
            raise ValueError(f'Le modèle « {name} » est d’un ancien format : rouvrez-le puis relancez son analyse.')
        missing = [c for c in result['features'] + [target] if c not in frame.columns]
        if missing:
            raise ValueError(f'Colonnes du modèle « {name} » absentes de ce fichier : ' + ', '.join(missing) + '.')
        models.append(dict(meta=meta, result=result, csv=csv, bundle=bundle, features=result['features'],
                           types=result['column_types'], label=model_label(meta, result, target)))
    if models[0]['label'] == models[1]['label']:
        for i, model in enumerate(models):
            model['label'] += f' n°{i + 1}'

    y = typed_frame(frame, [target], {target: 'numeric'})[target]
    full = {}
    for i, model in enumerate(models):
        typed = typed_frame(frame, model['features'] + [target], model['types']).dropna()
        prediction = model['bundle'].predict_all(typed[model['features']].to_numpy(dtype=object), allow_unknown=True)[target]
        full[i] = dict(zip(typed.index, map(float, prediction['mean'])))
        # Lignes de test : on ne garde que celles dont la valeur réelle correspond au fichier (même jeu de données).
        tests = test_predictions(model['csv'], target)
        model['test'] = {k: p for k, (actual, p) in tests.items()
                         if k in y.index and np.isfinite(y[k]) and np.isclose(actual, y[k], rtol=1e-6, atol=1e-9)}
        model['test_rows'] = len(tests)

    inputs = list(dict.fromkeys(models[0]['features'] + models[1]['features']))
    a, b = models[0]['label'], models[1]['label']
    header = [LINE, *inputs, target, a, b]
    shown = typed_frame(frame, inputs, {**models[1]['types'], **models[0]['types']})

    def record(k, pa, pb, extra=()):
        return [int(k) + 1, *(json_value(shown.at[k, c]) for c in inputs), float(y[k]), pa, pb, *extra]

    common = sorted(set(models[0]['test']) & set(models[1]['test']))
    test_recs = [record(k, models[0]['test'][k], models[1]['test'][k]) for k in common]
    both = sorted(set(full[0]) & set(full[1]))
    def role(k):
        flags = [k in models[0]['test'], k in models[1]['test']]
        return 'Test des deux' if all(flags) else f'Test de {a} seul' if flags[0] else f'Test de {b} seul' if flags[1] else 'Aucun'
    all_recs = [record(k, full[0][k], full[1][k], (role(k),)) for k in both]

    notes = []
    for model in models:
        if model['test_rows'] and len(model['test']) < model['test_rows']:
            notes.append(f'{model["label"]} : {model["test_rows"] - len(model["test"])} ligne(s) de test ne correspondent pas à ce fichier (modèle mis à jour ou fichier différent).')
    if not common:
        notes.append('Aucune ligne de test commune : les deux modèles n’ont pas réservé les mêmes lignes (entrées ou sorties différentes). Comparez-les sur « Tout le jeu ».')
    tables = [
        dict(key='test', label='Test commun', header=header, recs=test_recs,
             note='Lignes réservées au test par les deux modèles, prédites par les modèles évalués qui ne les ont jamais vues.'),
        dict(key='all', label='Tout le jeu', header=header + [ROLE], recs=all_recs,
             note='Toutes les lignes complètes, prédites par les modèles livrés, réajustés sur toutes les données : erreurs optimistes, à lire avec « Jeu de test ».'),
    ]
    return dict(target=target, y=target, a=a, b=b, line=LINE, role=ROLE, notes=notes, tables=tables,
                models=[dict(id=m['meta'].get('id'), name=m['meta'].get('name'), label=m['label'], features=m['features'],
                             train_count=m['result'].get('train_count'), test_count=len(m['test'])) for m in models])
