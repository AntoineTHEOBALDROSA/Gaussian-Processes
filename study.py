"""Études mixtes : même partition par configurations, un modèle par sortie.

Déroulé pour chaque sortie :
0. si « Structure composée » est cochée : recherche compositionnelle du noyau
   (structure.py, grammaire SE/LIN/PER/RQ, + et ×, BIC) sur les lignes
   d'apprentissage ; la structure trouvée devient un noyau GP candidat ;
1. validation croisée de chaque modèle candidat sélectionné (noyaux GP, KRR,
   SVR) sur les 80 % d'apprentissage, en parallèle ; le meilleur score est retenu,
   quelle que soit sa famille (KRR/SVR : régression seulement, sans incertitude) ;
2. ajustement du modèle retenu sur ces 80 %, démarré depuis les hyperparamètres
   trouvés dans les plis (au lieu de départs aléatoires) ;
3. évaluation honnête sur les 20 % de test réservés et courbe d'apprentissage ;
4. réentraînement du modèle livré sur 100 % des points, démarré à chaud.
Les métriques affichées restent celles de l'étape 3 : le test n'a jamais servi
au choix ni à l'ajustement évalué.
"""
from time import perf_counter
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, accuracy_score, f1_score, log_loss, confusion_matrix
from sklearn.model_selection import KFold, train_test_split
from models import noyaux_candidats, search_options, bound_diagnostics
from baselines import run_baselines, point_model, refit_point_model, point_details, curve_task as point_curve_task
from point_classes import run_class_baselines, point_classifier, class_details, PointClassifier, curve_task as class_curve_task
from templates import normalize_templates, family, STRUCTURE
from structure import is_structure, structure_kernel, search as structure_search
from typed_models import InputEncoder, ModelBundle, category, infer_type, numeric_column
from fitting import (run_tasks, call, cv_task, curve_task, fit_model, worker_count, cuda_helpers, log_likelihood,
                     theta_from_kernels, distinct_thetas, warm_kernel, search_limit, SEARCH_POINTS)


def typed_frame(frame, names, types):
    """Colonnes converties selon leur type ; cellules vides ou invalides -> NaN."""
    selected = frame[names].copy()
    for name in selected:
        if types[name] == 'numeric':
            selected[name] = numeric_column(selected[name])
        else:
            selected[name] = selected[name].map(lambda v: np.nan if pd.isna(v) or not str(v).strip() else category(v))
    return selected


def prepare_study(frame, options):
    features, targets = options.get('features'), options.get('targets')
    for names, label in ((features, 'entrée'), (targets, 'sortie')):
        if (not isinstance(names, list) or not names or any(not isinstance(n, str) or n not in frame.columns for n in names)
                or len(set(names)) != len(names)):
            raise ValueError('Choisissez au moins une variable d’'+label+' distincte et présente dans le fichier.')
    if set(features) & set(targets):
        raise ValueError('Une colonne ne peut pas être à la fois entrée et sortie.')
    overrides = options.get('column_types', {})
    if not isinstance(overrides, dict) or any(v not in ('numeric', 'categorical') for v in overrides.values()):
        raise ValueError('Types des variables invalides.')
    types = {name: overrides.get(name, infer_type(frame[name])) for name in features+targets}
    selected = typed_frame(frame, features+targets, types).dropna()
    if len(selected) < 10:
        raise ValueError('Il faut au moins 10 lignes complètes pour les entrées et sorties choisies.')
    # Factorize typed row tuples; string and numeric input columns may coexist.
    groups, unique = pd.factorize(pd.MultiIndex.from_frame(selected[features]), sort=False)
    if len(unique) < 8:
        raise ValueError('Il faut au moins 8 configurations d’entrée distinctes.')
    for name in targets:
        if types[name] == 'categorical' and selected[name].nunique() < 2:
            raise ValueError('La sortie catégorielle '+name+' doit contenir au moins deux classes.')
    folds = 3 if options.get('quality') == 'quick' else 5
    limit = search_limit(options, SEARCH_POINTS)
    categories = [n for n in targets if types[n] == 'categorical']
    classes = {n: set(selected[n]) for n in categories}
    for attempt in range(100):
        split_seed = 2025+attempt
        tg, vg = train_test_split(np.arange(len(unique)), test_size=.2, random_state=split_seed)
        train, test = np.flatnonzero(np.isin(groups, tg)), np.flatnonzero(np.isin(groups, vg))
        # Gros jeux : la validation croisée (choix du noyau et des hyperparamètres)
        # se fait sur un sous-échantillon de configurations d'apprentissage.
        search_groups = tg
        if len(train) > limit:
            keep = max(2*folds, int(len(tg)*limit/len(train)))
            search_groups = np.sort(np.random.RandomState(split_seed).choice(tg, keep, replace=False))
        partitions = []
        for fit, valid in KFold(n_splits=folds, shuffle=True, random_state=split_seed).split(search_groups):
            partitions.append((np.flatnonzero(np.isin(groups, search_groups[fit])), np.flatnonzero(np.isin(groups, search_groups[valid]))))
        if all(set(selected.iloc[ids][name]) == classes[name] for name in categories for ids in [train]+[p[0] for p in partitions]):
            break
    else:
        raise ValueError('Certaines classes sont présentes dans trop peu de configurations pour la validation croisée. Ajoutez des observations de ces classes ou utilisez le mode rapide.')
    return selected, types, train, test, partitions, split_seed


def kernel_template(encoder, name, categorical, search, bounds):
    """Noyau neuf (banque fixe ou structure composée) pour les colonnes d'encoder ; sans bruit blanc en classification."""
    if is_structure(name):
        kernel = structure_kernel(name, encoder.schema, bounds)
    else:
        kernel = noyaux_candidats(len(encoder.names), search == 'extended', bounds)[name]
    return kernel.k1 if categorical else kernel


def structure_settings(quality):
    """(profondeur, relances, points) de la recherche de structure."""
    return (3, 0, 300) if quality == 'quick' else (5, 1, 600)


def final_restarts(quality):
    return 1 if quality == 'quick' else 10


def describe_inputs(raw, schema):
    """Plages, médianes et modalités des entrées (pour coupes et extrapolation)."""
    ranges, baseline = [], []
    for j, entry in enumerate(schema):
        values = pd.Series(raw[:, j])
        if entry['type'] == 'numeric':
            values = values.astype(float)
            r = dict(name=entry['name'], type='numeric', minimum=float(values.min()), maximum=float(values.max()),
                     median=float(values.median()))
            baseline.append(r['median'])
        else:
            r = dict(name=entry['name'], type='categorical', categories=entry['categories'], mode=str(values.mode().iloc[0]))
            baseline.append(r['mode'])
        ranges.append(r)
    return ranges, baseline


def interval(mean, std):
    """Bornes à 95 % ; None pour un modèle sans incertitude (KRR, SVR)."""
    if std is None:
        return None, None
    return (mean-1.96*std).tolist(), (mean+1.96*std).tolist()


def slice_plots(model, encoder, ranges, baseline, raw, y, categorical):
    plots = []
    for j, r in enumerate(ranges):
        grid = np.linspace(r['minimum'], r['maximum'], 100).tolist() if r['type'] == 'numeric' else r['categories']
        points = np.tile(np.array(baseline, dtype=object), (len(grid), 1)); points[:, j] = grid
        encoded = encoder.transform(points)
        plot = dict(name=r['name'], type=r['type'], x=grid, train_x=raw[:, j].tolist(), train_y=y.tolist())
        if categorical:
            plot.update(classes=model.classes, probabilities=model.predict_proba(encoded).tolist())
        else:
            mean, std = model.predict(encoded, return_std=True)
            lower, upper = interval(mean, std)
            plot.update(mean=mean.tolist(), lower=lower, upper=upper)
        plots.append(plot)
    return plots


def output_details(model, encoder, categorical):
    """Noyau optimisé et diagnostics de bornes du modèle livré."""
    if isinstance(model, PointClassifier):  # KRR/SVM de classification
        return class_details(model, encoder.names)
    if getattr(model, 'uncertainty', True) is False:  # KRR/SVR
        return point_details(model, encoder.names)
    if categorical:
        return dict(optimized_kernel=' ; '.join(str(b['kernel']) for b in model.binaries), bound_diagnostics=[],
                    kernel_variants=[dict(label=model.classes[1] if len(model.binaries) == 1 else model.classes[j],
                                          bound_diagnostics=bound_diagnostics(binary['kernel'], encoder.names))
                                     for j, binary in enumerate(model.binaries)])
    kernel = model.model.kernel_
    return dict(optimized_kernel=str(kernel), bound_diagnostics=bound_diagnostics(kernel, encoder.names))


def learning_sizes(n):
    """Tailles croissantes d'apprentissage, de ~20 % à 100 % des points."""
    low = min(n, max(8, int(round(.2*n))))
    return sorted({int(round(v)) for v in np.linspace(low, n, 5)})


def run_study(frame, options, progress):
    start = perf_counter()
    selected, types, train, test, partitions, split_seed = prepare_study(frame, options)
    features, targets, device = options['features'], options['targets'], options['device']
    quality = options['quality']
    raw = selected[features].to_numpy(dtype=object)
    schema = [dict(name=n, type=types[n]) for n in features]
    encoder = InputEncoder(schema).fit(raw[train])
    train_X, test_X = encoder.transform(raw[train]), encoder.transform(raw[test], allow_unknown=True)
    cv_restarts = 0 if quality == 'quick' else 2
    templates = normalize_templates(options, types)
    search, bounds = search_options(options)
    names = [n for n in templates if family(n) == 'GP']  # noyaux GP candidats
    point_names = [n for n in templates if family(n) != 'GP']  # KRR / SVR candidates
    # Lignes d'apprentissage vues par la validation croisée (toutes, sauf gros jeu).
    search_rows = np.unique(np.concatenate([np.concatenate(p) for p in partitions]))
    large = len(search_rows) < len(train)
    in_search = np.flatnonzero(np.isin(train, search_rows))
    fixed = None if large else 0  # gros jeu : ajustements sur tous les points sans réoptimiser
    folds = []
    for fit, valid in partitions:
        enc = InputEncoder(schema).fit(raw[fit])
        folds.append((fit, valid, enc, enc.transform(raw[fit]), enc.transform(raw[valid], allow_unknown=True)))
    cat = {t: types[t] == 'categorical' for t in targets}
    ys = {t: selected[t].to_numpy(dtype=str if cat[t] else float) for t in targets}
    classes = {t: sorted(set(ys[t])) if cat[t] else None for t in targets}
    messages = []

    # 0. Recherche de structure : un noyau composé par sortie, choisi par BIC sur l'apprentissage.
    structures, gp_names = {}, {t: list(names) for t in targets}
    if STRUCTURE in names:
        depth, restarts, limit = structure_settings(quality)
        rng = np.random.RandomState(split_seed)
        for k, t in enumerate(targets):
            ids = np.arange(len(in_search))
            if len(ids) > limit:
                for _ in range(20):
                    ids = np.sort(rng.choice(len(in_search), limit, replace=False))
                    if not cat[t] or len(set(ys[t][train][in_search][ids])) == len(classes[t]):
                        break
            rows = in_search[ids]
            report = lambda done, detail, k=k, t=t: progress(int(1 + 19 * (k + done) / len(targets)), 'Recherche de structure', f'{t} · {detail}'
                                                             + (f' · sortie {k + 1}/{len(targets)}' if len(targets) > 1 else ''))
            try:
                found, steps = structure_search(train_X[rows], ys[t][train][rows], encoder.schema, cat[t], bounds, depth, restarts, report)
            except ValueError as exc:
                messages.append(f'Recherche de structure impossible pour {t} : {exc}')
                gp_names[t].remove(STRUCTURE)
                continue
            structures[t] = dict(kernel=found, steps=steps, points=len(rows), depth=depth)
            gp_names[t] = [found if n == STRUCTURE else n for n in gp_names[t]]
            gp_names[t] = list(dict.fromkeys(gp_names[t]))

    # 1. Validation croisée : toutes les combinaisons sortie × noyau × pli en parallèle.
    keys, tasks = [], []
    for t in targets:
        for name in gp_names[t]:
            for f, (fit, valid, enc, xf, xv) in enumerate(folds):
                keys.append((t, name, f))
                tasks.append((cat[t], kernel_template(enc, name, cat[t], search, bounds), xf, ys[t][fit],
                              xv, ys[t][valid], classes[t], cv_restarts, device))
    cv_points = max(len(p[0]) for p in partitions)
    workers = worker_count(device, max(1, len(tasks)), cv_points)
    if device == 'cuda':
        helpers = cuda_helpers(len(tasks), cv_points)
        workers = 1 + helpers
        where = 'GPU' + (f' + {helpers} processus CPU' if helpers else '')
    else:
        where = f'{workers} processus'
    cv_start = 20 if structures else 1  # après la recherche de structure
    progress(cv_start, 'Validation croisée', f'{len(tasks)} ajustements (sortie × noyau × pli) répartis sur {where}'
             + (f' · sous-échantillon de {len(search_rows)} points' if large else ''))
    cv = run_tasks(cv_task, tasks, device, lambda n: progress(int(cv_start+(60-cv_start)*n/len(tasks)), 'Validation croisée',
                   f'{n}/{len(tasks)} ajustements terminés · {where}'), cv_points) if tasks else []
    rankings, winners = {}, {}
    for t in targets:
        ranking = []
        for name in gp_names[t]:
            rows = [cv[i] for i, k in enumerate(keys) if k[0] == t and k[1] == name]
            scores = [r['score'] for r in rows]
            alerts = [m for r in rows for m in r['messages']]
            row = dict(name=name, family='GP', score=float(np.mean(scores)), std=float(np.std(scores)),
                       seconds=float(sum(r['seconds'] for r in rows)), warnings=len(alerts))
            if not cat[t]:
                row['rmse'] = row['score']
            ranking.append(row)
            messages.extend(alerts)
        rankings[t] = ranking

    # KRR / SVR candidates : mêmes plis, même test réservé ; classées avec les noyaux GP.
    baselines, hyper = {}, {}
    numeric = [t for t in targets if not cat[t]]
    categorical = [t for t in targets if cat[t]]
    positions = [(np.searchsorted(train, fit), np.searchsorted(train, valid)) for fit, valid in partitions]
    if numeric and point_names:
        progress(60, 'KRR et SVR', 'Apprentissage des hyperparamètres dans chaque pli')
        try:
            baselines, hyper = run_baselines(train_X, {t: ys[t][train] for t in numeric}, test_X, {t: ys[t][test] for t in numeric},
                                             positions, in_search, encoder.names,
                                             lambda detail: progress(65, 'KRR et SVR', detail), point_names)
        except Exception as exc:
            if not any(gp_names.values()):  # aucun autre candidat : l'étude ne peut pas continuer
                raise
            messages.append(f'Candidats KRR/SVR indisponibles : {exc}')
    if categorical and point_names:  # détection de mode : KRR un contre tous et SVM, classés par log-loss
        progress(66, 'KRR et SVM', 'Classification : apprentissage des hyperparamètres dans chaque pli')
        try:
            found, learned = run_class_baselines(train_X, {t: ys[t][train] for t in categorical}, test_X,
                                                 {t: ys[t][test] for t in categorical}, positions, in_search, encoder.names,
                                                 classes, lambda detail: progress(68, 'KRR et SVM', detail), point_names)
            baselines.update(found); hyper.update(learned)
        except Exception as exc:
            if not any(gp_names.values()):
                raise
            messages.append(f'Candidats KRR/SVM de classification indisponibles : {exc}')
    for t in targets:
        rankings[t] = sorted(rankings[t] + baselines.get(t, []), key=lambda row: row['score'])
        if not rankings[t]:
            raise ValueError(f'Aucun modèle candidat applicable à la sortie {t}.')
        winners[t] = rankings[t][0]['name']
    gp_targets = [t for t in targets if family(winners[t]) == 'GP']
    point_targets = [t for t in targets if t not in gp_targets]

    # 2. Ajustement sur les 80 % (ou sur le sous-échantillon d'un gros jeu),
    #    démarré depuis les hyperparamètres de chaque pli.
    search_X = train_X[in_search]
    final_keys, final_tasks = [], []
    for t in gp_targets:
        template = kernel_template(encoder, winners[t], cat[t], search, bounds)
        starts = distinct_thetas([theta_from_kernels(template, cv[i]['kernels'])
                                  for i, k in enumerate(keys) if k[0] == t and k[1] == winners[t]])
        if starts:
            for theta in starts:
                final_keys.append(t)
                final_tasks.append((cat[t], template.clone_with_theta(theta), search_X, ys[t][train][in_search], 0, device))
        else:  # dimensions différentes dans tous les plis : départ standard
            final_keys.append(t)
            final_tasks.append((cat[t], template, search_X, ys[t][train][in_search], final_restarts(quality), device))
    fitted = run_tasks(fit_model, final_tasks, device, lambda n: progress(int(70+10*n/len(final_tasks)),
                       'Ajustement du noyau retenu', f'Départs depuis les plis : {n}/{len(final_tasks)}'), len(search_X)) if final_tasks else []
    train_models = {}
    for t in point_targets:  # KRR/SVR : hyperparamètres appris, ajustement sur les 80 %
        train_models[t] = (point_classifier(winners[t], hyper[t][winners[t]], train_X, ys[t][train], classes[t]) if cat[t]
                           else point_model(winners[t], hyper[t][winners[t]], train_X, ys[t][train]))
    for t in gp_targets:
        candidates = [f for f, key in zip(fitted, final_keys) if key == t]
        for _, alerts, _ in candidates:
            messages.extend(alerts)
        train_models[t] = max(candidates, key=lambda f: log_likelihood(f[0]))[0]
    if large and gp_targets:
        # Mêmes hyperparamètres, posterior calculé sur tous les points d'apprentissage.
        tasks = [(cat[t], warm_kernel(kernel_template(encoder, winners[t], cat[t], search, bounds), train_models[t], 0)[0],
                  train_X, ys[t][train], None, device) for t in gp_targets]
        progress(78, 'Ajustement du noyau retenu', f'Modèle évalué : {len(train)} points d’apprentissage, hyperparamètres fixés')
        refit = run_tasks(fit_model, tasks, device, None, len(train))
        for t, (model, alerts, _) in zip(gp_targets, refit):
            train_models[t] = model; messages.extend(alerts)

    # 3. Courbe d'apprentissage (lot parallèle), puis 4. réentraînement sur 100 %.
    #    Le modèle final, le plus gros ajustement, passe à part : seul, il dispose
    #    de tous les cœurs (BLAS multi-fils) au lieu d'un seul fil en fin de lot.
    all_encoder = InputEncoder(schema).fit(raw)
    all_X = all_encoder.transform(raw)
    rng = np.random.RandomState(split_seed)
    sizes = learning_sizes(len(train))
    repeats = 2 if quality == 'quick' else 3
    batch, batch_keys, final_tasks = [], [], []
    for t in targets:
        y_train = ys[t][train]
        if t in point_targets:
            for size in sizes[:-1]:
                for _ in range(repeats):
                    ids = rng.choice(len(train), size, replace=False)
                    batch.append((class_curve_task, winners[t], hyper[t][winners[t]], train_X[ids], y_train[ids], test_X, ys[t][test], classes[t])
                                 if cat[t] else
                                 (point_curve_task, winners[t], hyper[t][winners[t]], train_X[ids], y_train[ids], test_X, ys[t][test]))
                    batch_keys.append(('curve', t, size))
            continue
        template = kernel_template(all_encoder, winners[t], cat[t], search, bounds)
        kernel, restarts = warm_kernel(template, train_models[t], final_restarts(quality))
        final_tasks.append((cat[t], kernel, all_X, ys[t], fixed if fixed is None else restarts, device))
        curve_template = kernel_template(encoder, winners[t], cat[t], search, bounds)
        curve_kernel, _ = warm_kernel(curve_template, train_models[t], 0)
        for size in sizes[:-1]:
            for _ in range(repeats):
                for _attempt in range(20):
                    ids = rng.choice(len(train), size, replace=False)
                    if not cat[t] or len(set(y_train[ids])) == len(classes[t]):
                        break
                else:
                    continue
                batch.append((curve_task, cat[t], curve_kernel, train_X[ids], y_train[ids], test_X, ys[t][test], device, fixed))
                batch_keys.append(('curve', t, size))
    done = run_tasks(call, batch, device, lambda n: progress(int(80+10*n/len(batch)), 'Courbe d’apprentissage',
                     f'{n}/{len(batch)} ajustements sur des sous-échantillons'), len(train) if large else None)
    progress(90, 'Modèle final', f'Réentraînement sur 100 % des points ({len(raw)})')
    final_models = {}
    finals = run_tasks(fit_model, final_tasks, device, lambda n: progress(
        int(90+5*n/len(final_tasks)), 'Modèle final', f'{n}/{len(final_tasks)} sortie(s) réentraînée(s) sur 100 % des points'), len(raw)) if final_tasks else []
    for t, (model, alerts, _) in zip(gp_targets, finals):
        final_models[t] = model
        messages.extend(alerts)
    for t in point_targets:  # mêmes hyperparamètres, ajustement sur tous les points
        final_models[t] = refit_point_model(train_models[t], all_X, ys[t], all_encoder.names)

    progress(96, 'Préparation des graphiques', 'Prédictions, coupes et intervalles prédictifs')
    ranges, baseline = describe_inputs(raw, all_encoder.schema)
    outputs = []
    for t in targets:
        categorical, model, y = cat[t], train_models[t], ys[t]
        output = dict(target=t, type=types[t], kernel=winners[t], family=family(winners[t]), uncertainty=t in gp_targets,
                      ranking=rankings[t], structure_search=structures.get(t), score_name='Log-loss' if categorical else 'RMSE',
                      device='cpu' if categorical or t in point_targets else device)
        if categorical:
            probabilities = model.predict_proba(test_X)
            prediction = np.asarray(model.classes)[probabilities.argmax(axis=1)]
            output.update(classes=model.classes, metrics=dict(accuracy=float(accuracy_score(y[test], prediction))*100,
                f1=float(f1_score(y[test], prediction, labels=classes[t], average='macro', zero_division=0)),
                log_loss=float(log_loss(y[test], probabilities, labels=classes[t]))),
                confusion=confusion_matrix(y[test], prediction, labels=classes[t]).tolist(),
                parity=dict(actual=y[test].tolist(), predicted=prediction.tolist(), probabilities=probabilities.tolist()))
            final_value = 1-output['metrics']['accuracy']/100
        else:
            prediction, sd = model.predict(test_X, return_std=True)
            coverage = None if sd is None else float(np.mean(np.abs(y[test]-prediction) <= 1.96*sd))*100
            output.update(metrics=dict(mae=float(mean_absolute_error(y[test], prediction)),
                rmse=float(np.sqrt(mean_squared_error(y[test], prediction))), coverage=coverage),
                parity=dict(actual=y[test].tolist(), predicted=prediction.tolist(), std=None if sd is None else sd.tolist()))
            final_value = output['metrics']['rmse']
        points = []
        for size in sizes[:-1]:
            values = [v for (kind, name, n), v in zip(batch_keys, done) if kind == 'curve' and name == t and n == size and v is not None]
            if values:
                points.append(dict(n=size, mean=float(np.mean(values)), std=float(np.std(values)), values=[float(v) for v in values]))
        points.append(dict(n=len(train), mean=float(final_value), std=0., values=[float(final_value)]))
        output['learning_curve'] = dict(metric='error_rate' if categorical else 'rmse',
                                        label='Taux d’erreur' if categorical else 'RMSE', points=points, updates=[])
        if t in baselines:
            output['baselines'] = baselines[t]
        output.update(output_details(final_models[t], all_encoder, categorical))
        output['slices'] = slice_plots(final_models[t], all_encoder, ranges, baseline, raw, y, categorical)
        outputs.append(output)

    # Le CSV de test utilise les modèles évalués (80 %), jamais le modèle livré.
    evaluated = ModelBundle(encoder, {t: dict(type=types[t], model=train_models[t]) for t in targets})
    test_predictions = evaluated.predict_all(raw[test], allow_unknown=True)
    exported = selected.iloc[test][features].copy()
    exported.insert(0, 'ligne_donnees', selected.index[test].to_numpy()+1)
    for name, prediction in test_predictions.items():
        exported[name+' réel'] = selected.iloc[test][name].to_numpy()
        if prediction['type'] == 'numeric':
            mean, std = prediction['mean'], prediction['std']
            exported[name+' prédit'] = mean
            if std is not None:  # KRR/SVR : pas d'intervalle
                exported[name+' sigma'] = std
                exported[name+' IC95 bas'] = mean-1.96*std; exported[name+' IC95 haut'] = mean+1.96*std
        else:
            exported[name+' prédit'] = prediction['labels']
            for j, label in enumerate(prediction['classes']):
                exported[name+' P('+label+')'] = prediction['probabilities'][:, j]
    unknown = [entry['name'] for j, entry in enumerate(encoder.schema) if entry['type'] == 'categorical'
               and not set(raw[test, j]) <= set(entry['categories'])]
    if unknown:
        messages.append('Modalités absentes de l’apprentissage dans le test : '+', '.join(unknown)+'. Elles sont encodées par un vecteur nul pour cette évaluation.')
    bundle = ModelBundle(all_encoder, {t: dict(type=types[t], model=final_models[t]) for t in targets})
    result = dict(**outputs[0], targets=targets, outputs=outputs, features=features, input_schema=all_encoder.schema,
        column_types=types, input_ranges=ranges, quality=quality, kernel_search=search, templates=templates, length_bounds=list(bounds['length']),
        kernel_bounds={k: list(v) for k, v in bounds.items()},
        data=dict(x=raw.tolist(), y=selected[targets[0]].tolist(), y_by_target={n: selected[n].tolist() for n in targets},
                  train=train.tolist(), test=test.tolist(), added=[]),
        train_count=len(train), test_count=len(test), model_count=len(raw), fit_scope='all', updates=[],
        search_count=len(search_rows) if large else None,
        dropped=len(frame)-len(selected), warnings=list(dict.fromkeys(messages)), workers=workers,
        seconds=perf_counter()-start, folds=len(folds), seed=2025, split_seed=split_seed)
    progress(99, 'Préparation des résultats', f'{len(targets)} sortie(s), {len(features)} entrée(s)')
    return result, exported.to_csv(index=False, sep=';', decimal=',').encode('utf-8-sig'), bundle
