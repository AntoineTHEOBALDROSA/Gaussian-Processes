"""Interface web avec Datastar : le serveur garde l'état de chaque navigateur et renvoie le HTML à afficher.

Chaque action (/ui/...) modifie l'état de la session puis renvoie #app ; Datastar ne remplace
dans la page que ce qui a changé. Le suivi d'un calcul est un flux SSE (/ui/progress).
"""
import functools
import hashlib
import json
import time
import uuid
from collections import OrderedDict
from pathlib import Path

from flask import Response, request, render_template, stream_with_context
from jinja2 import FileSystemLoader

from excel_prediction import inspect_sheet
from . import compare_view, kernel, learning, planner, view
from .state import (Sessions, TEMPLATE_PRESETS, apply_configuration, configuration_changed, features, forget_result, predictions,
                    reset, set_dataset, show_result, targets, types)

COOKIE = 'gp_ui'
MODEL_SUFFIXES = ('.onnx.zst', '.onnx', '.zst', '.gpmodel')


def sse(fragment):
    """Événement Datastar qui remplace dans la page les éléments du fragment (par id)."""
    lines = ''.join('data: elements ' + line + '\n' for line in fragment.splitlines())
    return 'event: datastar-patch-elements\n' + lines + '\n'


def register_ui(app, core):
    sessions = Sessions()
    files = OrderedDict()  # fichiers produits pour un téléchargement : jeton -> (nom, type, contenu)
    app.jinja_loader = FileSystemLoader(Path(__file__).parent / 'views')
    app.jinja_env.filters['digest'] = lambda value: hashlib.sha1(str(value).encode()).hexdigest()[:10]

    def session():
        s = sessions.get(request.cookies.get(COOKIE))
        request.environ['gp.session'] = s
        return s

    @app.after_request
    def keep_cookie(response):
        s = request.environ.get('gp.session')
        if s is not None and request.cookies.get(COOKIE) != s.id:
            response.set_cookie(COOKIE, s.id, httponly=True, samesite='Strict')
        return response

    def render(s, template='app.html'):
        return render_template(template, **view.page(core, s))

    def page_error(message):
        """Erreur hors action (fichier trop gros…) : affichée dans la page."""
        s = session()
        s.error = message
        return render(s)

    app.extensions['gp_ui_error'] = page_error

    def action(fn):
        """Action de l'interface : une erreur de saisie s'affiche dans la page au lieu d'interrompre."""
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            s = session()
            s.error = ''
            try:
                out = fn(s, *args, **kwargs)
            except ValueError as exc:
                s.error, out = str(exc), None
            return out if out is not None else render(s)
        return wrapper

    def post(path):
        return lambda fn: app.post(path, endpoint='ui_' + fn.__name__)(action(fn))

    def offer(s, raw, name, mimetype):
        token = uuid.uuid4().hex
        files[token] = (name, mimetype, raw)
        while len(files) > 20:
            files.popitem(last=False)
        s.downloads.append((f'/ui/file/{token}', name, token))

    def dataset(s):
        entry = core.dataset_entry(s.dataset_id) if s.dataset_id else None
        if entry is None:
            raise ValueError('Importez un fichier avant cette action.')
        return entry[1]

    def job(s, done=True):
        with core.lock:
            entry = core.jobs.get(s.job_id or '')
        if entry is None or (done and entry['status'] != 'done'):
            raise ValueError('Entraînez ou ouvrez un modèle avant de lancer cette action.')
        return entry

    def idle():
        if core.running():
            raise ValueError('Attendez la fin du calcul en cours.')

    def uploaded(field='file'):
        file = request.files.get(field)
        if file is None or not file.filename:
            raise ValueError('Choisissez un fichier.')
        return file.read(), file.filename

    def sync(s):
        """Fin d'un calcul suivi : résultats affichés, ou retour à l'état précédent avec le message d'erreur."""
        if not s.pending:
            return
        with core.lock:
            entry = core.jobs.get(s.job_id or '')
        if entry is None or entry['status'] == 'running':
            return
        if entry['status'] == 'done':
            message = 'Résultats ajoutés : le modèle a été mis à jour.' if entry.get('parent') else ''
            show_result(s, entry['result'])
            s.restored, s.transfer = bool(entry.get('restored')), message
            return
        s.error, s.pending = entry.get('error') or 'Le calcul n’a pas abouti.', False
        if entry.get('parent'):
            s.job_id, s.step = entry['parent'], 3
        else:
            forget_result(s)
            s.step, s.note = 2, 'Analyse interrompue'

    def show_job(s, entry, message):
        """Modèle rouvert (fichier ou bibliothèque) : configuration et résultats sans entraînement."""
        set_dataset(s, entry['dataset'])
        apply_configuration(s, entry['dataset'], entry['options'])
        s.job_id = entry['id']
        show_result(s, entry['result'])
        s.restored, s.transfer = True, message

    # ------------------------------------------------------------ page
    @app.get('/')
    def index():
        s = session()
        sync(s)
        return render(s, 'page.html')

    @app.get('/ui/progress')
    def progress():
        """Suivi du calcul en SSE : barre mise à jour chaque seconde, puis page complète à la fin."""
        s = session()

        def events():
            while True:
                with core.lock:
                    entry = core.jobs.get(s.job_id or '')
                if entry is None or entry['status'] != 'running' or not s.pending:
                    break
                yield sse(render_template('progress.html', progress=view.progress(entry)))
                time.sleep(1)
            sync(s)
            yield sse(render(s))
        return Response(stream_with_context(events()), mimetype='text/event-stream', headers={'Cache-Control': 'no-store'})

    @app.get('/ui/file/<token>')
    def download_file(token):
        if token not in files:
            return 'Fichier expiré : relancez l’export.', 404
        name, mimetype, raw = files[token]
        from urllib.parse import quote
        return Response(raw, mimetype=mimetype, headers={'Content-Disposition': "attachment; filename*=UTF-8''" + quote(name)})

    @app.get('/ui/table')
    def table():
        s = session()
        entry = core.dataset_entry(s.dataset_id) if s.dataset_id else None
        if entry is None:
            return '', 204
        top = request.args.get('top', '0')
        s.table_top = float(top) if top.replace('.', '', 1).isdigit() else 0
        return render_template('table.html', table=view.table_window(entry[1], s.table_top))

    @app.get('/ui/matrix/<scope>/<key>/<int:i>/<int:j>')
    def matrix_cell(scope, key, i, j):
        s = session()
        entry = core.dataset_entry(s.dataset_id) if s.dataset_id else None
        if entry is None:
            return '', 204
        if scope == 'result':
            with core.lock:
                done = core.jobs.get(s.job_id or '')
            if not done or done['status'] != 'done':
                return '', 204
            names = done['result']['features']
            kinds = {r['name']: r.get('type', 'numeric') for r in done['result']['input_ranges']}
        else:
            names, kinds = features(s, [c['name'] for c in entry[1]['columns']]), types(s)
        matrix = view.matrix(names, scope)
        if matrix['key'] != key or not (0 <= i < len(names) and 0 <= j < len(names)):
            return '', 204
        return render_template('matrix_cell.html', matrix=matrix, cell=view.matrix_cell(entry[1], names, kinds, i, j))

    # ------------------------------------------------------------ données et configuration
    @post('/ui/upload')
    def upload(s):
        idle()
        raw, filename = uploaded()
        metadata = core.store_dataset(raw, filename)
        reset(s)  # nouveau fichier : la sélection précédente est fermée
        set_dataset(s, metadata)

    @post('/ui/clear')
    def clear(s):
        idle()
        reset(s)

    @post('/ui/step/<int:number>')
    def step(s, number):
        sync(s)
        with core.lock:
            entry = core.jobs.get(s.job_id or '')
        has_result = bool(entry) and entry['status'] == 'done'
        columns = [c['name'] for c in dataset(s)['columns']] if s.dataset_id else []
        if view.step_disabled(number, core.running(), view.tabs_for(s, bool(s.dataset_id)), has_result, features(s, columns)):
            return None
        s.step, s.note, s.transfer = number, '', ''
        if number == 4:
            ensure_planner(s)

    @post('/ui/config')
    def config(s):
        idle()
        metadata = dataset(s)
        form = request.form
        saved = json.dumps(s.config, sort_keys=True)
        before = (analysis_columns(s), s.quality, s.device, list(s.templates), s.search_points)
        for i, column in enumerate(metadata['columns']):
            current = s.config[column['name']]
            if form.get(f'role-{i}') in ('ignore', 'input', 'output', 'prediction'):
                current['role'] = form[f'role-{i}']
            if form.get(f'type-{i}') in ('numeric', 'categorical'):
                current['type'] = form[f'type-{i}']
            if form.get(f'of-{i}'):
                current['of'] = form[f'of-{i}']
        link_predictions(s)
        if form.get('quality') in ('quick', 'standard'):
            s.quality = form['quality']
        if form.get('device') in ('cpu', 'cuda'):
            s.device = form['device']
        if 'templates' in form:
            known = [n for _, _, names in view.TEMPLATE_GROUPS for n in names]
            s.templates = [n for n in known if n in form.getlist('template')]
        text = form.get('search_points', '').strip()
        if text:
            s.search_points = int(text) if text.isdigit() else s.search_points
        if json.dumps(s.config, sort_keys=True) != saved:
            core.save_roles(s.dataset_id, s.config)
        if (analysis_columns(s), s.quality, s.device, list(s.templates), s.search_points) != before:
            configuration_changed(s)  # une prédiction existante désignée ne change pas l'analyse

    def analysis_columns(s):
        return json.dumps({n: c for n, c in s.config.items() if c['role'] in ('input', 'output')}, sort_keys=True)

    def link_predictions(s):
        """Une prédiction existante suit le type de sa sortie ; sans sortie valide, elle prend la première sortie (ou redevient ignorée)."""
        outputs = [n for n, c in s.config.items() if c['role'] == 'output']
        for name, current in s.config.items():
            if current['role'] != 'prediction':
                current.pop('of', None)
            elif not outputs:
                current['role'] = 'ignore'
                current.pop('of', None)
            else:
                if current.get('of') not in outputs:  # YAnalyt -> Y, ModeAnalyt -> MODE ; sinon même type
                    current['of'] = max(outputs, key=lambda o: (name.lower().startswith(o.lower()) * len(o), s.config[o]['type'] == current['type']))
                current['type'] = s.config[current['of']]['type']

    @post('/ui/config/inputs/<mode>')
    def inputs(s, mode):
        idle()
        for current in s.config.values():
            if mode == 'all' and current['role'] == 'ignore':
                current['role'] = 'input'
            elif mode == 'none' and current['role'] == 'input':
                current['role'] = 'ignore'
        core.save_roles(s.dataset_id, s.config)
        configuration_changed(s)

    @post('/ui/templates/<preset>')
    def template_preset(s, preset):
        idle()
        if preset in TEMPLATE_PRESETS:
            s.templates = list(TEMPLATE_PRESETS[preset])
            configuration_changed(s)

    @post('/ui/bounds/reset')
    def bounds_reset(s):
        idle()
        s.kernel_bounds = None
        configuration_changed(s)

    @post('/ui/gpu/refresh')
    def gpu_refresh(s):
        core.capability_data(refresh=True)

    def analyze(s, **extra):
        metadata = dataset(s)
        columns = [c['name'] for c in metadata['columns']]
        feats, outs = features(s, columns), targets(s, columns)
        if not feats or not outs:
            raise ValueError('Sélectionnez au moins une entrée et une sortie.')
        problem = view.template_problem(s, columns)
        if problem:
            raise ValueError(problem)
        caps = core.capability_data()
        points = s.search_points or caps['search_points']
        if not caps['min_search_points'] <= points <= caps['max_points']:
            raise ValueError(f'Le sous-échantillon de recherche doit être un entier entre {caps["min_search_points"]} et {caps["max_points"]} points.')
        options = dict(dataset_id=s.dataset_id, target=outs[0], targets=outs, column_types=types(s), features=feats, quality=s.quality,
                       device=s.device, templates=list(s.templates), search_points=points)
        if s.kernel_bounds:
            options['kernel_bounds'] = s.kernel_bounds
        job_id = core.start_analysis({**options, **extra})
        forget_result(s)
        s.job_id, s.pending, s.step, s.note, s.transfer = job_id, True, 3, '', ''

    @post('/ui/analyze')
    def run(s):
        analyze(s)

    @post('/ui/retrain')
    def retrain(s):
        result = job(s)['result']
        bounds, changes = kernel.proposed_bounds(result)
        if not changes:
            return None
        previous = s.kernel_bounds
        s.kernel_bounds = bounds
        try:
            analyze(s)
        except ValueError:
            s.kernel_bounds = previous
            raise

    # ------------------------------------------------------------ résultats
    @post('/ui/target')
    def target(s):
        s.target = request.form.get('target', s.target)
        s.slice, s.kernel_class = 0, 0

    @post('/ui/tab/<name>')
    def tab(s, name):
        if name in dict(view.TABS):
            s.tab = name

    @post('/ui/input-tab/<name>')
    def input_tab(s, name):
        if name in ('table', 'matrix', 'results'):
            s.input_tab, s.table_top = name, 0

    @post('/ui/chart')
    def chart_options(s):
        form = request.form
        if form.get('slice', '').isdigit():
            s.slice = int(form['slice'])
        if form.get('kernel_class', '').isdigit():
            s.kernel_class = int(form['kernel_class'])
        for axis in ('x', 'y', 'z'):
            if axis in form:
                s.axes[axis] = form[axis]

    @post('/ui/accuracy')
    def accuracy(s):
        result = view.current(job(s)['result'], s.target)
        text = request.form.get('accuracy', '')
        learning.set_accuracy(s.tolerances, result, text)
        s.drafts['accuracy:' + result['target']] = text
        s.drafts.pop('tolerance:' + result['target'], None)

    @post('/ui/tolerances')
    def tolerances(s):
        result = job(s)['result']
        for k, output in enumerate(result.get('outputs') or [{**result, 'type': 'numeric'}]):
            name, text = output['target'], request.form.get(f'tol-{k}')
            if text is None:
                continue
            categorical = output.get('type') == 'categorical'
            mode = request.form.get(f'mode-{k}', 'abs')
            learning.set_tolerance(s.tolerances, name, categorical, text, mode if mode in ('abs', 'rel') else 'abs')
            if s.drafts.get('tolerance:' + name) != text:
                s.drafts.pop('accuracy:' + name, None)
            s.drafts['tolerance:' + name] = text

    @post('/ui/predict')
    def predict(s):
        entry = job(s)
        values, texts = {}, {}
        for index, r in enumerate(entry['result']['input_ranges']):
            text = request.form.get(f'x-{index}', '').strip()
            texts[r['name']] = text
            if r.get('type') == 'categorical':
                values[r['name']] = text
            else:
                values[r['name']] = learning.parse_number(text)
        s.prediction = dict(values=texts)
        missing = [name for name, value in values.items() if value is None]
        if missing:
            s.prediction['error'] = 'Saisissez une valeur numérique pour ' + ', '.join(missing) + '.'
            return None
        try:
            s.prediction['result'] = core.predict_point(entry, values)
        except ValueError as exc:
            s.prediction['error'] = str(exc)

    # ------------------------------------------------------------ fichiers de modèle
    @post('/ui/open-model')
    def open_model(s):
        idle()
        raw, filename = uploaded()
        if not filename.lower().endswith(MODEL_SUFFIXES):
            raise ValueError('Choisissez un modèle au format .onnx.zst (ou une ancienne sauvegarde .gpmodel).')
        show_job(s, core.open_archive(raw, from_disk=True),
                 'Modèle rouvert et ajouté à la bibliothèque. Les résultats et les prédictions sont disponibles sans nouvel entraînement.')

    @post('/ui/add-results')
    def add_results(s):
        idle()
        raw, filename = uploaded()
        new_id = core.start_add_results(job(s)['id'], raw, filename)
        s.job_id, s.pending, s.step, s.transfer = new_id, True, 3, ''

    @post('/ui/save')
    def save(s):
        entry = job(s)
        found = core.model_files(entry)
        for i, (_, name, _) in enumerate(found):
            s.downloads.append((f'/api/jobs/{entry["id"]}/models/{i}', name, uuid.uuid4().hex))
        s.transfer = (f'{len(found)} fichiers ONNX téléchargés, un par sortie ({", ".join(t for t, _, _ in found)}). Rouvrez-les avec « Ouvrir un modèle ».'
                      if len(found) > 1 else 'Modèle ONNX téléchargé. Vous pouvez le rouvrir avec « Ouvrir un modèle » ou l’utiliser avec ONNX Runtime.')

    # ------------------------------------------------------------ bibliothèque
    @post('/ui/library/datasets/<item_id>/open')
    def library_dataset(s, item_id):
        idle()
        core.library.meta('datasets', item_id)
        with core.lock:
            core.datasets.pop(item_id, None)  # relu depuis le disque
        entry = core.dataset_entry(item_id)
        if entry is None:
            raise ValueError('Ce jeu de données n’est plus dans la bibliothèque.')
        reset(s)
        set_dataset(s, entry[1])
        if any(m.get('dataset_ref') == item_id for m in core.library_content().get('models', [])):
            s.input_tab = 'results'

    @post('/ui/library/models/<item_id>/open')
    def library_model(s, item_id):
        idle()
        _, path = core.library.model_file(item_id)
        show_job(s, core.open_archive(path.read_bytes(), library_id=item_id), 'Modèle ouvert depuis la bibliothèque, sans nouvel entraînement.')

    @post('/ui/library/models/<item_id>/relaunch')
    def library_relaunch(s, item_id):
        """Relance l'analyse d'un modèle enregistré (mêmes entrées, sorties, types et noyaux candidats) sur le jeu affiché."""
        idle()
        metadata = dataset(s)
        meta, manifest = core.model_manifest(item_id)
        options = manifest['options']
        names = options['features'] + (options.get('targets') or [options['target']])
        columns = [c['name'] for c in metadata['columns']]
        missing = [n for n in names if n not in columns]
        if missing:
            raise ValueError(f'Colonnes du modèle « {meta["name"]} » absentes de ce fichier : ' + ', '.join(missing) + '.')
        model = next((m for m in core.library_content()['models'] if m['id'] == item_id), {})
        if model.get('dataset_ref') != s.dataset_id:
            core.library.link(item_id, s.dataset_id)
        apply_configuration(s, metadata, options)
        s.planner = None
        analyze(s, relaunched_from=item_id)

    @post('/ui/library/models/<item_id>/link')
    def library_link(s, item_id):
        dataset(s)
        core.library.link(item_id, s.dataset_id)

    @post('/ui/library/models/<item_id>/unlink')
    def library_unlink(s, item_id):
        dataset(s)
        core.library.link(item_id, s.dataset_id, linked=False)

    @post('/ui/library/<kind>/<item_id>/rename')
    def library_rename(s, kind, item_id):
        name = (request.get_json(silent=True) or {}).get('name')
        if isinstance(name, str) and name.strip():
            core.library.rename(kind, item_id, name)

    @post('/ui/library/<kind>/<item_id>/delete')
    def library_delete(s, kind, item_id):
        idle()
        core.library.delete(kind, item_id)
        if kind == 'datasets' and item_id == s.dataset_id and not s.trained:
            reset(s)

    # ------------------------------------------------------------ comparaison
    def comparison(s, target, ids):
        stored = view.stored_results(core.library_content(), s.dataset_id, [], False, existing=predictions(s))
        section = next((x for x in stored['sections'] if x['target'] == target), None)
        if section is None or len(section['choices']) < 2:
            raise ValueError('Il faut au moins deux modèles ou prédictions existantes pour cette sortie.')
        known = [c[0] for c in section['choices']]
        if not (ids and len(ids) == 2 and all(i in known for i in ids)):
            models, columns = [i for i in known if not i.startswith('col:')], [i for i in known if i.startswith('col:')]
            ids = (models[:1] + columns[:1]) if models and columns else known[:2]  # par défaut : meilleur modèle contre la prédiction existante
        metadata = dataset(s)
        data = core.compare(s.dataset_id, ids, target, (features(s, [c['name'] for c in metadata['columns']]), types(s)))
        return compare_view.new(metadata, target, section['choices'], ids, data)

    @post('/ui/compare/open')
    def compare_open(s):
        target_name = (request.get_json(silent=True) or {}).get('target')
        s.compare = comparison(s, target_name, None)

    @post('/ui/compare/models')
    def compare_models(s):
        if s.compare:
            ids = [request.form.get('a'), request.form.get('b')]
            s.compare = comparison(s, s.compare['target'], ids)

    @post('/ui/compare/update')
    def compare_update(s):
        if s.compare:
            compare_view.update(s.compare, request.form)

    @post('/ui/compare/tab/<int:index>')
    def compare_tab(s, index):
        if s.compare and 0 <= index < len(s.compare['data']['tables']):
            s.compare.update(cur=index, limit=100, grp=None)

    @post('/ui/compare/clear')
    def compare_clear(s):
        if s.compare:
            s.compare.update(filters={}, limit=100)

    @post('/ui/compare/more')
    def compare_more(s):
        if s.compare:
            s.compare['limit'] += 200

    @post('/ui/compare/close')
    def compare_close(s):
        s.compare = None

    # ------------------------------------------------------------ prédictions depuis Excel
    @post('/ui/excel/upload')
    def excel_upload(s):
        job(s)
        raw, filename = uploaded()
        workbook = core.store_workbook(raw, filename)
        s.excel = dict(workbook=workbook, sheet=workbook['sheets'][0]['name'], header='1', info=None, message='')
        excel_read(s)

    def excel_read(s):
        e = s.excel
        header = int(e['header']) if str(e['header']).isdigit() else 1
        info = inspect_sheet(core.workbook_entry(e['workbook']['id']), e['sheet'], header)
        result = job(s)['result']
        lower = {c['name'].strip().lower(): str(c['index']) for c in info['columns']}
        e.update(info=info, first=str(info['first_row']), last=str(info['last_row']), overwrite=False, message='',
                 mapping={name: lower.get(name.strip().lower(), '') for name in result['features']},
                 outputs={name: 'new' for name in result.get('targets') or [result['target']]})

    @post('/ui/excel/settings')
    def excel_settings(s):
        if s.excel:
            excel_form(s)

    def excel_form(s):
        e, form = s.excel, request.form
        if form.get('sheet', e['sheet']) != e['sheet'] or form.get('header', e['header']) != e['header']:
            e.update(sheet=form.get('sheet', e['sheet']), header=form.get('header', e['header']), info=None,
                     message='Cliquez sur « Lire les colonnes » pour cette feuille.')
        elif e.get('info'):
            for name in e['mapping']:
                e['mapping'][name] = form.get('in-' + name, e['mapping'][name])
            for name in e['outputs']:
                e['outputs'][name] = form.get('out-' + name, e['outputs'][name])
            e.update(first=form.get('first', e['first']), last=form.get('last', e['last']), overwrite=form.get('overwrite') == 'on')

    @post('/ui/excel/inspect')
    def excel_inspect(s):
        if s.excel:
            excel_read(s)

    @post('/ui/excel/predict')
    def excel_predict(s):
        e = s.excel
        if not e or not e.get('info'):
            return None
        excel_form(s)
        if not e.get('info'):
            return None
        mapping = {}
        for name, column in e['mapping'].items():
            if not column:
                raise ValueError('Choisissez la colonne de ' + name + '.')
            mapping[name] = int(column)
        following = len(e['info']['columns']) + 1
        outputs = {}
        for name, column in e['outputs'].items():
            outputs[name] = dict(column=following if column == 'new' else int(column), name=name + ' prédit')
            following += column == 'new'
        first = next(iter(outputs.values()))
        payload = dict(workbook_id=e['workbook']['id'], sheet=e['info']['sheet'], header_row=e['info']['header_row'],
                       first_row=int(e['first']) if e['first'].isdigit() else 0, last_row=int(e['last']) if e['last'].isdigit() else 0,
                       mapping=mapping, outputs=outputs, output_column=first['column'], output_name=first['name'], overwrite=e['overwrite'])
        raw, summary = core.excel_predict(s.job_id, payload)
        offer(s, raw, e['workbook']['filename'].rsplit('.', 1)[0] + '-predictions.xlsx',
              'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet')
        e['message'] = (f'{summary["predicted"]} cellule(s) de prédiction écrite(s). {summary["skipped_existing"]} cellules existantes conservées. '
                        f'{summary["skipped_invalid"]} entrée(s) de ligne invalides ou catégories inconnues. Colonnes : {summary["output"]}.')

    # ------------------------------------------------------------ plan d'expériences
    def ensure_planner(s):
        metadata = dataset(s)
        with core.lock:
            entry = core.jobs.get(s.job_id or '')
        if not entry or entry['status'] != 'done':
            raise ValueError('Le plan d’expériences demande un modèle entraîné.')
        result = entry['result']
        chosen = features(s, [c['name'] for c in metadata['columns']])
        key = json.dumps([s.dataset_id, s.job_id, chosen, types(s)], sort_keys=True)
        if s.planner is None or s.planner['key'] != key:
            s.planner = planner.new_planner(key, planner.schema_for(result), result, metadata)
        return metadata, result, chosen

    @post('/ui/planner')
    def planner_update(s):
        ensure_planner(s)
        planner.update(s.planner, request.form)

    @post('/ui/planner/constraint')
    def planner_add(s):
        ensure_planner(s)
        planner.add_constraint(s.planner)

    @post('/ui/planner/constraint/<int:index>/remove')
    def planner_remove(s, index):
        ensure_planner(s)
        planner.remove_constraint(s.planner, index)

    @post('/ui/planner/generate')
    def planner_generate(s):
        idle()
        metadata, result, chosen = ensure_planner(s)
        if request.form:
            planner.update(s.planner, request.form)
        columns = [c['name'] for c in metadata['columns']]
        data = planner.payload(s.planner, result, s.job_id, s.dataset_id, chosen, targets(s, columns), types(s))
        design = core.propose(s.job_id, data) if s.planner['mode'] == 'active' else core.design_plan(data)
        s.planner['proposals'], s.planner['message'] = design, design.get('warning') or ''

    @app.get('/ui/planner/plan.csv')
    def planner_csv():
        s = session()
        if not s.planner or not s.planner['proposals']:
            return 'Générez le plan avant de le télécharger.', 404
        from urllib.parse import quote
        return Response(planner.csv_bytes(s.planner), mimetype='text/csv',
                        headers={'Content-Disposition': "attachment; filename*=UTF-8''" + quote(view.download_name(core, s, 'plan-experiences.csv'))})
