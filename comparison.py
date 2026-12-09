"""Comparaison de deux modèles enregistrés sur les lignes d'un même jeu de données.

Deux jeux de points, comme dans le comparateur Excel (une feuille par jeu) :
- « Test commun » : lignes réservées au test par les deux modèles. Les
  prédictions sont celles des modèles évalués (entraînés sans ces lignes),
  relues dans le CSV de test enregistré avec chaque modèle : comparaison juste.
- « Tout le jeu » : toutes les lignes complètes, prédites par les modèles
  livrés (réajustés sur toutes les données) ; la colonne « Jeu de test »
  indique quelles lignes chaque modèle avait réservées.

Une colonne du fichier désignée comme prédiction existante (méthode
analytique, autre modèle…) peut remplacer l'un des deux modèles : elle
n'a rien appris de ces lignes, elle compte donc comme une prédiction sur
données non vues à chaque ligne ; « Test commun » garde alors les lignes
de test de l'autre modèle.
"""
import io
import json
import numpy as np
import pandas as pd
from study import typed_frame
from typed_models import ModelBundle, category

ROLE = 'Jeu de test'
LINE = 'Ligne'


def model_label(meta, result, target):
    output = next((o for o in result.get('outputs') or [result] if o.get('target') == target), result)
    kernel, family = output.get('kernel') or meta.get('name') or 'Modèle', output.get('family', 'GP')
    return 'GP · ' + kernel if family == 'GP' else kernel


def test_predictions(csv, target, categorical=False):
    """{indice de ligne du jeu : (réel, prédit)} d'après le CSV de test du modèle."""
    if not csv:
        return {}
    actual, predicted = target + ' réel', target + ' prédit'
    frame = pd.read_csv(io.BytesIO(csv), sep=';', decimal=',', encoding='utf-8-sig',
                        dtype={actual: str, predicted: str} if categorical else None, keep_default_na=not categorical)
    if not {'ligne_donnees', actual, predicted} <= set(frame.columns):
        return {}
    out = {}
    if categorical:
        for line, y, p in zip(frame['ligne_donnees'], frame[actual], frame[predicted]):
            if str(y).strip() and str(p).strip():
                out[int(line) - 1] = (category(y), category(p))
        return out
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


def compare_models(frame, entries, target, context=((), {})):
    """entries : deux tuples (meta, manifest, csv, bundle) ou dict(column=nom) pour une prédiction existante du fichier.

    context : (entrées, types) du jeu affiché, montrées dans les tableaux en plus de celles des modèles.
    """
    if len(entries) != 2:
        raise ValueError('Choisissez exactement deux modèles à comparer.')
    keys = [e['column'] if isinstance(e, dict) else e[0].get('id') for e in entries]
    if keys[0] == keys[1]:
        raise ValueError('Choisissez deux modèles différents.')
    models = []
    for entry in entries:
        if isinstance(entry, dict):
            name = entry['column']
            if name not in frame.columns or name == target:
                raise ValueError(f'La colonne {name} n’est pas une prédiction de {target} dans ce fichier.')
            models.append(dict(column=name, meta=dict(id='col:' + name, name=name), result={}, features=[], types={},
                               label=name + ' (fichier)'))
            continue
        meta, manifest, csv, bundle = entry
        result = manifest['result']
        targets = result.get('targets') or [result['target']]
        name = meta.get('name') or 'Modèle'
        if target not in targets:
            raise ValueError(f'Le modèle « {name} » ne prédit pas la sortie {target}.')
        if not isinstance(bundle, ModelBundle):
            raise ValueError(f'Le modèle « {name} » est d’un ancien format : rouvrez-le puis relancez son analyse.')
        missing = [c for c in result['features'] + [target] if c not in frame.columns]
        if missing:
            raise ValueError(f'Colonnes du modèle « {name} » absentes de ce fichier : ' + ', '.join(missing) + '.')
        models.append(dict(column=None, meta=meta, result=result, csv=csv, bundle=bundle, features=result['features'],
                           types=result['column_types'], label=model_label(meta, result, target)))
    names, kinds = context
    trained = [m for m in models if not m['column']]  # une colonne du fichier n'a ni apprentissage ni test
    kind = trained[0]['types'][target] if trained else kinds.get(target, 'numeric')
    if any(m['types'][target] != kind for m in trained):
        raise ValueError(f'Les deux modèles ne traitent pas {target} de la même façon (régression et classification).')
    categorical = kind == 'categorical'
    if models[0]['label'] == models[1]['label']:
        for i, model in enumerate(models):
            model['label'] += f' n°{i + 1}'

    y = typed_frame(frame, [target], {target: kind})[target]
    known = lambda v: not pd.isna(v) if categorical else np.isfinite(v)
    value = str if categorical else float
    full = {}
    for i, model in enumerate(models):
        if model['column']:
            values = typed_frame(frame, [model['column']], {model['column']: kind})[model['column']]
            full[i] = {k: value(v) for k, v in values.items() if known(v)}
            model['test'] = {k: v for k, v in full[i].items() if known(y[k])}  # jamais appris : non vu partout
            model['test_rows'] = len(model['test'])
            continue
        typed = typed_frame(frame, model['features'] + [target], model['types']).dropna()
        prediction = model['bundle'].predict_all(typed[model['features']].to_numpy(dtype=object), allow_unknown=True)[target]
        full[i] = dict(zip(typed.index, map(value, prediction['labels'] if categorical else prediction['mean'])))
        # Lignes de test : on ne garde que celles dont la valeur réelle correspond au fichier (même jeu de données).
        tests = test_predictions(model['csv'], target, categorical)
        same = (lambda actual, k: actual == y[k]) if categorical else (lambda actual, k: np.isclose(actual, y[k], rtol=1e-6, atol=1e-9))
        model['test'] = {k: p for k, (actual, p) in tests.items() if k in y.index and known(y[k]) and same(actual, k)}
        model['test_rows'] = len(tests)

    inputs = [n for n in dict.fromkeys(models[0]['features'] + models[1]['features'] + list(names)) if n in frame.columns]
    a, b = models[0]['label'], models[1]['label']
    header = [LINE, *inputs, target, a, b]
    shown = typed_frame(frame, inputs, {**{n: kinds.get(n, 'numeric') for n in inputs}, **models[1]['types'], **models[0]['types']})

    def record(k, pa, pb, extra=()):
        return [int(k) + 1, *(json_value(shown.at[k, c]) for c in inputs), value(y[k]), pa, pb, *extra]

    common = sorted(set(models[0]['test']) & set(models[1]['test']))
    test_recs = [record(k, models[0]['test'][k], models[1]['test'][k]) for k in common]
    both = sorted(set(full[0]) & set(full[1]))

    def role(k):
        if len(trained) < 2:
            return '—' if not trained else ('Test' if k in trained[0]['test'] else 'Apprentissage') + f' de {trained[0]["label"]}'
        flags = [k in models[0]['test'], k in models[1]['test']]
        return 'Test des deux' if all(flags) else f'Test de {a} seul' if flags[0] else f'Test de {b} seul' if flags[1] else 'Aucun'
    all_recs = [record(k, full[0][k], full[1][k], (role(k),)) for k in both]

    notes = []
    for model in trained:
        if model['test_rows'] and len(model['test']) < model['test_rows']:
            notes.append(f'{model["label"]} : {model["test_rows"] - len(model["test"])} ligne(s) de test ne correspondent pas à ce fichier (modèle mis à jour ou fichier différent).')
    if len(trained) < 2:
        notes.append('Une colonne du fichier n’a rien appris de ces lignes : toutes comptent comme données non vues pour elle.'
                     + (f' « Test commun » garde les lignes de test de {trained[0]["label"]}.' if trained else ''))
    if not common:
        notes.append('Aucune ligne de test commune : les deux modèles n’ont pas réservé les mêmes lignes (entrées ou sorties différentes). Comparez-les sur « Tout le jeu ».')
    tables = [
        dict(key='test', label='Test commun', header=header, recs=test_recs,
             note='Lignes réservées au test par les deux modèles, prédites par les modèles évalués qui ne les ont jamais vues.'),
        dict(key='all', label='Tout le jeu', header=header + [ROLE], recs=all_recs,
             note='Toutes les lignes complètes, prédites par les modèles livrés, réajustés sur toutes les données : erreurs optimistes, à lire avec « Jeu de test ».'),
    ]
    columns = (len(inputs) + 1, len(inputs) + 2, len(inputs) + 3)  # réel, modèle 1, modèle 2
    classes = sorted({r[i] for t in tables for r in t['recs'] for i in columns}) if categorical else []
    return dict(target=target, y=target, a=a, b=b, line=LINE, role=ROLE, notes=notes, tables=tables, categorical=categorical, classes=classes,
                models=[dict(id=m['meta'].get('id'), name=m['meta'].get('name'), label=m['label'], features=m['features'],
                             train_count=m['result'].get('train_count'), test_count=len(m['test'])) for m in models])
