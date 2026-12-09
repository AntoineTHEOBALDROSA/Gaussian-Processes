"""Fichiers et résultats en mémoire, un seul calcul à la fois."""
import io
import json
import threading
import time
import uuid
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote, urlsplit
import numpy as np
import pandas as pd
from flask import jsonify, request, Response
from werkzeug.exceptions import HTTPException
from analysis import prepare_data, run_analysis
from model_io import open_model
import onnx_io
from models import search_options
from excel_prediction import describe_workbook, inspect_sheet, predict_workbook
from acquisition import suggestions
from typed_models import ModelBundle, infer_type, numeric_column, category
from study import prepare_study
from design import generate_design
from hardware import gpu_capabilities
from fitting import MAX_POINTS, MIN_SEARCH_POINTS, SEARCH_POINTS, search_limit
from types import SimpleNamespace
from library import Library, model_summary, result_digest, link_models
from templates import normalize_templates
from comparison import compare_models

MAX_ROWS = MAX_POINTS
LARGE_UPLOADS = ('/api/models/open', '/ui/open-model')
# Mémoire gardée pour les modèles des analyses précédentes (factorisations n × n).
MODEL_MEMORY = 4 * 1024**3


def model_memory(job):
    """Taille approximative des factorisations d'un modèle en mémoire."""
    model, result = job.get('model'), job.get('result') or {}
    n = result.get('model_count') or result.get('train_count') or 0
    if not isinstance(model, ModelBundle):
        return 8 * n * n if model is not None else 0
    matrices = sum(len(getattr(e['model'], 'binaries', [None])) for e in model.outputs.values())
    return 8 * n * n * matrices


def prune_jobs(jobs):
    """Au plus 10 analyses, et les plus anciennes libérées si les modèles pèsent trop."""
    while len(jobs) > 10:
        jobs.popitem(last=False)
    while len(jobs) > 2 and sum(model_memory(j) for j in jobs.values()) > MODEL_MEMORY:
        oldest = next((k for k, j in jobs.items() if j.get('status') != 'running'), None)
        if oldest is None or oldest == next(reversed(jobs)):
            break
        jobs.pop(oldest)


def read_frame(source, filename):
    suffix = Path(filename).suffix.lower()
    if suffix not in ('.csv', '.xlsx'):
        raise ValueError('Format non pris en charge. Choisissez un fichier CSV ou Excel (.xlsx).')
    try:
        if suffix == '.xlsx':
            frame = pd.read_excel(source, nrows=MAX_ROWS + 1, dtype=object)
        else:
            raw = source.read()
            try:
                content = raw.decode('utf-8-sig')
            except UnicodeDecodeError:
                content = raw.decode('cp1252')
            frame = pd.read_csv(io.StringIO(content), sep=None, engine='python', nrows=MAX_ROWS + 1, dtype=object)
            # Keep category labels (including codes and punctuation) intact.
            # Numeric conversion, including French decimals, is column-specific.
            for column in frame.select_dtypes(include=['object', 'str']).columns:
                frame[column] = frame[column].map(lambda v:v.strip() if isinstance(v,str) else v)
    except Exception as exc:
        raise ValueError('Impossible de lire ce fichier. Vérifiez son format et la présence des noms de colonnes sur la première ligne.') from exc
    if frame.empty or len(frame.columns) < 2:
        raise ValueError('Le fichier doit contenir des données et au moins deux colonnes.')
    if len(frame) > MAX_ROWS:
        raise ValueError(f'Cette interface accepte jusqu’à {MAX_ROWS:,} lignes par fichier.'.replace(',', '\u202f'))
    frame.columns = [str(c) for c in frame.columns]
    if len(set(frame.columns)) != len(frame.columns):
        raise ValueError('Les noms de colonnes doivent être distincts.')
    return frame.reset_index(drop=True)


def describe(frame, filename, dataset_id):
    columns, numeric_data = [], {}
    for c in frame.columns:
        converted = numeric_column(frame[c])
        numeric_data[c] = json.loads(converted.to_json(orient='values'))
        kind=infer_type(frame[c])
        columns.append(dict(name=c, numeric=bool(converted.notna().any()), invalid=int(converted.isna().sum()),
                            type=kind, missing=int(frame[c].isna().sum()), categories=sorted({category(v) for v in frame[c].dropna()}) if kind=='categorical' else []))
    numeric = [c['name'] for c in columns if c['numeric']]
    target = 'F' if 'F' in frame.columns else frame.columns[-1]
    def is_id(name):
        return name.lower().strip() in ('id', 'index', 'num', 'numero', 'numéro', 'n°') or name.lower().startswith('unnamed:')
    features = [c for c in frame.columns if c != target and not is_id(c)]
    return dict(id=dataset_id, filename=filename, rows=len(frame), columns=columns, target=target,
                targets=[target], features=features, records=json.loads(frame.to_json(orient='values')), numeric_data=numeric_data)


class Conflict(ValueError):
    """Action refusée tant qu'un calcul est en cours (HTTP 409)."""


def register_api(app):
    """Routes JSON et fonctions du serveur ; renvoie ces fonctions (core), utilisées aussi par l'interface web."""
    datasets, jobs, workbooks = OrderedDict(), OrderedDict(), OrderedDict()
    lock = threading.RLock()
    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='gp-analysis')
    capability_cache = None
    library = Library(app.config.get('GP_LIBRARY'))

    @app.before_request
    def local_origin():
        request.max_content_length = (100 if request.path in LARGE_UPLOADS else 20) * 1024 * 1024
        if request.method in ('POST', 'PATCH', 'DELETE'):
            origin = request.headers.get('Origin')
            if origin and urlsplit(origin).netloc != request.host:
                return jsonify(error='Cette action doit être lancée depuis l’interface locale.'), 403
            if request.headers.get('Sec-Fetch-Site') == 'cross-site':
                return jsonify(error='Requête externe refusée.'), 403

    @app.after_request
    def headers(response):
        response.headers['X-Content-Type-Options'] = 'nosniff'
        response.headers['Referrer-Policy'] = 'same-origin'
        response.headers['X-Frame-Options'] = 'DENY'
        if request.path.startswith('/api/'):
            response.headers['Cache-Control'] = 'no-store'
        return response

    @app.errorhandler(413)
    def too_large(_):
        limit = 100 if request.path in LARGE_UPLOADS else 20
        message = f'Le fichier dépasse la limite de {limit} Mo.'
        if request.path.startswith('/ui/') and 'gp_ui_error' in app.extensions:
            return app.extensions['gp_ui_error'](message)  # affiché dans la page
        return jsonify(error=message), 413

    @app.errorhandler(ValueError)
    def invalid(error):
        return jsonify(error=str(error)), 409 if isinstance(error, Conflict) else 400

    @app.errorhandler(HTTPException)
    def http_error(error):
        return jsonify(error=error.description), error.code

    def capability_data(refresh=False):
        nonlocal capability_cache
        if capability_cache is None or time.monotonic()-capability_cache[0]>30 or refresh:
            capability_cache = (time.monotonic(),gpu_capabilities())
        return dict(**capability_cache[1], search_points=SEARCH_POINTS, min_search_points=MIN_SEARCH_POINTS, max_points=MAX_POINTS)

    def remember_dataset(dataset_id, frame, metadata):
        with lock:
            datasets[dataset_id] = (frame, metadata)
            datasets.move_to_end(dataset_id)
            while len(datasets) > 10:
                datasets.popitem(last=False)

    def apply_roles(metadata, saved):
        """Description du jeu mise à jour avec les rôles et types choisis par l'utilisateur (gardés dans la bibliothèque)."""
        if not isinstance(saved, dict) or not saved:
            return metadata
        names = [c['name'] for c in metadata['columns']]
        for column in metadata['columns']:
            kind = (saved.get(column['name']) or {}).get('type')
            if kind in ('numeric', 'categorical'):
                column['type'] = kind
        role = lambda name: (saved.get(name) or {}).get('role')
        metadata['features'] = [n for n in names if role(n) == 'input']
        metadata['targets'] = [n for n in names if role(n) == 'output']
        metadata['target'] = metadata['targets'][0] if metadata['targets'] else None
        metadata['predictions'] = {n: saved[n]['of'] for n in names if role(n) == 'prediction' and saved[n].get('of') in metadata['targets']}
        return metadata

    def save_roles(dataset_id, config):
        """Rôles (entrée, sortie, ignorée, prédiction existante d'une sortie) et types : enregistrés avec le jeu de données dans la bibliothèque."""
        saved = {name: dict(role=c['role'], type=c['type'], **({'of': c['of']} if c['role'] == 'prediction' else {})) for name, c in config.items()}
        try:
            library.update_meta('datasets', dataset_id, {'roles': saved})
        except ValueError:
            return  # jeu de données d'un modèle rouvert, hors bibliothèque
        with lock:
            entry = datasets.get(dataset_id)
        if entry is not None:
            apply_roles(entry[1], saved)

    def store_dataset(raw, filename):
        """Lit un fichier importé et l'enregistre dans la bibliothèque (identifiant = empreinte du contenu)."""
        filename = filename.replace('\\', '/').split('/')[-1]
        if Path(filename).suffix.lower() not in ('.csv', '.xlsx'):
            raise ValueError('Format non pris en charge. Choisissez un fichier CSV ou Excel (.xlsx).')
        frame = read_frame(io.BytesIO(raw), filename)
        meta = library.save_dataset(raw, filename, len(frame), len(frame.columns))
        dataset_id = meta['id']
        metadata = apply_roles(describe(frame, filename, dataset_id), meta.get('roles'))
        remember_dataset(dataset_id, frame, metadata)
        return metadata

    def add_dataset(raw, filename):
        return jsonify(store_dataset(raw, filename))

    def dataset_entry(dataset_id):
        """Jeu de données en mémoire, sinon relu depuis la bibliothèque ; None s'il est introuvable."""
        if not isinstance(dataset_id, str):
            return None
        with lock:
            entry = datasets.get(dataset_id)
        if entry is not None:
            return entry
        try:
            meta, path = library.dataset_file(dataset_id)
        except ValueError:
            return None
        with path.open('rb') as stream:
            frame = read_frame(stream, meta['filename'])
        metadata = apply_roles(describe(frame, meta['filename'], dataset_id), meta.get('roles'))
        remember_dataset(dataset_id, frame, metadata)
        return frame, metadata

    @app.post('/api/upload')
    def upload():
        uploaded = request.files.get('file')
        if uploaded is None or not uploaded.filename:
            raise ValueError('Choisissez un fichier à importer.')
        return add_dataset(uploaded.read(), uploaded.filename)

    @app.get('/api/datasets/<dataset_id>')
    def dataset(dataset_id):
        entry = dataset_entry(dataset_id)
        if entry is None:
            return jsonify(error='Ce fichier n’est plus disponible. Importez-le à nouveau.'), 404
        return jsonify(entry[1])

    def model_files(job):
        """Fichiers .onnx.zst du modèle (un par sortie), calculés une fois par analyse."""
        if job.get('onnx') is None:
            job['onnx'] = onnx_io.output_files(job)
        return job['onnx']

    def archive_model(job, source):
        """Enregistre chaque sortie d'un modèle terminé dans la bibliothèque ; renvoie leurs identifiants."""
        if not isinstance(job.get('model'), ModelBundle):
            return []  # ancien modèle à une sortie (API seule) : pas d'export ONNX
        try:
            return [library.save_model(raw, model_summary(onnx_io.target_job(job, target), source))['id']
                    for target, _, raw in model_files(job)]
        except Exception:  # la bibliothèque ne doit jamais faire échouer un calcul
            app.logger.exception('Modèle non enregistré dans la bibliothèque')
            return []

    def worker(job_id, frame, options):
        def progress(percent, title, detail):
            with lock:
                jobs[job_id].update(progress=percent, title=title, detail=detail)
        try:
            result, csv, model = run_analysis(frame, options, progress)
            with lock:
                jobs[job_id].update(progress=99, title='Enregistrement', detail='Ajout du modèle à la bibliothèque')
                snapshot = dict(jobs[job_id], result=result, csv=csv, model=model)
            library_ids = archive_model(snapshot, 'Analyse')
            with lock:
                jobs[job_id].update(status='done', progress=100, title='Analyse terminée', result=result, csv=csv, model=model,
                                    library_ids=library_ids, onnx=snapshot.get('onnx'))
        except Exception as exc:
            app.logger.exception('Échec du calcul local')
            with lock:
                jobs[job_id].update(status='error', error=f'Le calcul n’a pas abouti : {exc}')

    def running():
        with lock:
            return any(j['status'] == 'running' for j in jobs.values())

    def start_analysis(options):
        """Valide les options et lance l'analyse en arrière-plan ; renvoie l'identifiant du calcul."""
        if not isinstance(options, dict):
            raise ValueError('Paramètres d’analyse invalides.')
        if options.get('quality') not in ('quick', 'standard') or options.get('device') not in ('cpu', 'cuda'):
            raise ValueError('Choisissez un mode de recherche et un moteur de calcul valides.')
        if 'targets' in options:
            normalize_templates(options)  # fixe aussi kernel_search avant search_options
        search_options(options)
        search_limit(options)
        dataset_id = options.get('dataset_id')
        if not isinstance(dataset_id, str):
            raise ValueError('Importez un fichier avant de lancer le calcul.')
        if options['device'] == 'cuda':
            if not capability_data()['cuda']:
                raise ValueError('CUDA n’est pas disponible dans cet environnement Python. Choisissez CPU.')
        with lock:
            if any(j['status'] == 'running' for j in jobs.values()):
                raise Conflict('Une analyse est déjà en cours. Attendez sa fin avant d’en relancer une.')
            entry = dataset_entry(dataset_id)
            if entry is None:
                raise ValueError('Ce fichier n’est plus disponible. Importez-le à nouveau.')
            frame = entry[0]
            if 'targets' in options:
                _,types,_,_,_,_ = prepare_study(frame,options)
                normalize_templates(options, types)
                options['target']=options['targets'][0]
                if options['device']=='cuda' and all(types[t]=='categorical' for t in options['targets']):
                    raise ValueError('Les sorties catégorielles utilisent la classification GP sur CPU. Choisissez CPU pour cette étude.')
            else:
                prepare_data(frame, options.get('target'), options.get('features'))
            job_id = uuid.uuid4().hex
            jobs[job_id] = dict(id=job_id, status='running', progress=0, title='Préparation', detail='Initialisation du modèle', started=time.time(), dataset=entry[1], options=options)
            prune_jobs(jobs)
            executor.submit(worker, job_id, frame, options)
        return job_id

    @app.post('/api/analyze')
    def analyze():
        return jsonify(id=start_analysis(request.get_json(silent=True))), 202

    @app.get('/api/jobs/<job_id>')
    def job(job_id):
        with lock:
            job = jobs.get(job_id)
            if job is None:
                return jsonify(error='Cette analyse n’est plus disponible. Relancez-la depuis vos données.'), 404
            excluded = {'csv', 'model', 'design', 'onnx'}
            if request.args.get('details') != '1':
                excluded.add('dataset')
            return jsonify({k: v for k, v in job.items() if k not in excluded})

    @app.get('/api/jobs/<job_id>/predictions.csv')
    def download(job_id):
        with lock:
            job = jobs.get(job_id)
            if job is None or job['status'] != 'done':
                return jsonify(error='Les prédictions ne sont pas encore disponibles.'), 404
            return Response(job['csv'], mimetype='text/csv', headers={'Content-Disposition': 'attachment; filename=predictions.csv'})

    @app.post('/api/jobs/<job_id>/predict')
    def predict(job_id):
        with lock:
            job = jobs.get(job_id)
            if job is None:
                return jsonify(error='Ce modèle n’est plus disponible. Relancez l’analyse.'), 404
            if job['status'] != 'done':
                return jsonify(error='Attendez la fin de l’analyse avant de prédire un point.'), 409
        payload = request.get_json(silent=True)
        return jsonify(predict_point(job, payload.get('values') if isinstance(payload, dict) else None))

    def predict_point(job, values):
        """Prédiction de toutes les sorties pour un point (dict entrée -> valeur)."""
        model, result = job['model'], job['result']
        features = result['features']
        if not isinstance(values, dict) or set(values) != set(features):
            raise ValueError('Renseignez exactement les variables d’entrée du modèle : ' + ', '.join(features))
        if isinstance(model,ModelBundle):
            point=np.array([[values[c] for c in features]],dtype=object)
            prediction=model.predict_all(point)
            outputs={}
            for name,p in prediction.items():
                if p['type']=='numeric' and p['std'] is None:  # KRR/SVR : prédiction sans intervalle
                    outputs[name]=dict(type='numeric',mean=float(p['mean'][0]),std=None,lower=None,upper=None)
                elif p['type']=='numeric':
                    mu,sigma=float(p['mean'][0]),float(p['std'][0])
                    outputs[name]=dict(type='numeric',mean=mu,std=sigma,lower=mu-1.96*sigma,upper=mu+1.96*sigma)
                else:
                    outputs[name]=dict(type='categorical',label=str(p['labels'][0]),
                        probabilities={c:float(p['probabilities'][0,j]) for j,c in enumerate(p['classes'])})
            outside=[r['name'] for r in result['input_ranges'] if r['type']=='numeric' and not r['minimum']<=float(values[r['name']])<=r['maximum']]
            primary=outputs[result['target']]
            return dict(target=result['target'],outputs=outputs,outside=outside,**primary)
        if any(isinstance(values[c], bool) or not isinstance(values[c], (int, float)) for c in features):
            raise ValueError('Chaque entrée doit être un nombre fini.')
        try:
            point = np.array([[values[c] for c in features]], dtype=float)
        except (OverflowError, TypeError):
            raise ValueError('Chaque entrée doit être un nombre fini.')
        if not np.isfinite(point).all():
            raise ValueError('Chaque entrée doit être un nombre fini.')
        try:
            mean, std = model.predict(point, return_std=True)
        except (ValueError, OverflowError, FloatingPointError):
            raise ValueError('Ces valeurs ne permettent pas un calcul numérique stable. Vérifiez leur échelle.')
        mu, sigma = float(mean[0]), float(std[0])
        if not np.isfinite([mu, sigma, mu - 1.96*sigma, mu + 1.96*sigma]).all():
            raise ValueError('La prédiction n’est pas finie. Vérifiez l’échelle des entrées.')
        outside = [r['name'] for r in result['input_ranges'] if not r['minimum'] <= values[r['name']] <= r['maximum']]
        return dict(target=result['target'], mean=mu, std=sigma, lower=mu-1.96*sigma, upper=mu+1.96*sigma, outside=outside)

    def done_job(job_id):
        with lock:
            entry = jobs.get(job_id)
            if entry is None or entry['status'] != 'done':
                return None
            return entry

    @app.get('/api/jobs/<job_id>/models')
    def list_model_files(job_id):
        """Un fichier ONNX par sortie : liste des téléchargements."""
        entry = done_job(job_id)
        if entry is None:
            return jsonify(error='Le modèle entraîné n’est pas disponible.'), 404
        files = model_files(entry)
        return jsonify(files=[dict(target=t, filename=name, size=len(raw), url=f'/api/jobs/{job_id}/models/{i}')
                              for i, (t, name, raw) in enumerate(files)])

    @app.get('/api/jobs/<job_id>/models/<int:index>')
    def download_model(job_id, index):
        entry = done_job(job_id)
        if entry is None:
            return jsonify(error='Le modèle entraîné n’est pas disponible.'), 404
        files = model_files(entry)
        if not 0 <= index < len(files):
            return jsonify(error='Sortie inconnue.'), 404
        _, name, raw = files[index]
        return Response(raw, mimetype='application/zstd', headers={'Content-Disposition': 'attachment; filename*=UTF-8\'\'' + quote(name)})

    @app.post('/api/models/open')
    def restore_model():
        uploaded = request.files.get('file')
        name = (uploaded.filename or '').lower() if uploaded is not None else ''
        if not name.endswith(('.onnx.zst', '.onnx', '.zst', '.gpmodel')):
            raise ValueError('Choisissez un modèle au format .onnx.zst (ou une ancienne sauvegarde .gpmodel).')
        return jsonify(open_archive(uploaded.read(), from_disk=True))

    def read_model(raw):
        """ONNX (compressé ou non) ou ancienne archive .gpmodel (zip)."""
        if raw[:2] == b'PK':
            return open_model(io.BytesIO(raw))
        return onnx_io.open_onnx(raw)

    def open_archive(raw, from_disk=False, library_id=None):
        """Rouvre un modèle (fichier importé ou bibliothèque) sans entraînement."""
        manifest, csv, model = read_model(raw)
        data = manifest['dataset']
        frame = pd.DataFrame(data['records'], columns=[c['name'] for c in data['columns']])
        dataset_id, job_id = uuid.uuid4().hex, uuid.uuid4().hex
        metadata = describe(frame, data['filename'], dataset_id)
        options = {**manifest['options'], 'dataset_id': dataset_id, 'device': 'cpu'}
        metadata.update(target=options['target'], targets=options.get('targets',[options['target']]), features=options['features'])
        entry = dict(id=job_id, status='done', progress=100, title='Modèle rouvert', detail='',
                     started=time.time(), dataset=metadata, options=options, result=manifest['result'],
                     csv=csv, model=model, restored=True, library_ids=[library_id] if library_id else [],
                     library_dataset=data.get('source_id') or data.get('id'))
        with lock:
            if any(j['status'] == 'running' for j in jobs.values()):
                raise Conflict('Attendez la fin de l’analyse avant d’ouvrir un modèle.')
        if from_disk:  # fichier ouvert depuis le disque : ajouté à la bibliothèque, une entrée ONNX par sortie
            if raw[:2] != b'PK':
                try:
                    stored = raw if raw.startswith(onnx_io.ZSTD_MAGIC) else onnx_io.compress(raw)
                    entry['library_ids'] = [library.save_model(stored, model_summary(entry, 'Fichier ouvert'))['id']]
                except Exception:
                    app.logger.exception('Modèle rouvert non enregistré dans la bibliothèque')
            else:  # ancienne archive : convertie et découpée par sortie
                entry['library_ids'] = archive_model(entry, 'Fichier ouvert')
        with lock:
            datasets[dataset_id] = (frame, metadata)
            jobs[job_id] = entry
            while len(datasets) > 10:
                datasets.popitem(last=False)
            prune_jobs(jobs)
        return {k: v for k, v in entry.items() if k not in ('csv', 'model', 'onnx')}

    def backfill_results(content):
        """Entrées antérieures sans métriques détaillées : relues une fois depuis leur fichier ONNX."""
        for meta in content['models']:
            if 'outputs' in meta or meta.get('suffix') != '.onnx.zst':
                continue
            try:
                _, path = library.model_file(meta['id'])
                meta.update(library.update_meta('models', meta['id'], result_digest(onnx_io.read_result(path.read_bytes()))))
            except Exception:
                app.logger.exception('Résultats non relus pour le modèle %s', meta.get('id'))

    def library_content(job_id=''):
        content = library.list()
        backfill_results(content)
        link_models(content)
        with lock:
            job = jobs.get(job_id or '')
            content['active_models'] = job.get('library_ids', []) if job else []
        return content

    @app.get('/api/library')
    def library_list():
        return jsonify(library_content(request.args.get('job', '')))

    @app.post('/api/library/datasets/<item_id>/open')
    def library_open_dataset(item_id):
        library.meta('datasets', item_id)  # identifiant validé avant toute lecture
        with lock:
            datasets.pop(item_id, None)  # relu depuis le disque : état exact du fichier enregistré
        entry = dataset_entry(item_id)
        if entry is None:
            raise ValueError('Ce jeu de données n’est plus dans la bibliothèque.')
        return jsonify(entry[1])

    @app.post('/api/library/models/<item_id>/open')
    def library_open_model(item_id):
        _, path = library.model_file(item_id)
        return jsonify(open_archive(path.read_bytes(), library_id=item_id))

    @app.post('/api/library/datasets/<item_id>/compare')
    def library_compare(item_id):
        """Deux modèles de la bibliothèque comparés point par point sur ce jeu de données."""
        library.meta('datasets', item_id)
        payload = request.get_json(silent=True)
        payload = payload if isinstance(payload, dict) else {}
        return jsonify(compare(item_id, payload.get('models'), payload.get('target')))

    def model_manifest(model_id):
        """(résumé, manifeste) d'un modèle de la bibliothèque : options d'analyse et résultats, sans le rouvrir."""
        meta, path = library.model_file(model_id)
        return meta, read_model(path.read_bytes())[0]

    def compare(item_id, ids, target, context=((), {})):
        """Deux modèles de la bibliothèque, ou « col:<nom> » pour une colonne de prédiction existante du fichier."""
        library.meta('datasets', item_id)
        if not isinstance(ids, list) or len(ids) != 2 or not isinstance(target, str):
            raise ValueError('Choisissez deux modèles et une sortie à comparer.')
        entry = dataset_entry(item_id)
        if entry is None:
            raise ValueError('Ce jeu de données n’est plus dans la bibliothèque.')
        models = []
        for model_id in ids:
            if isinstance(model_id, str) and model_id.startswith('col:'):
                models.append(dict(column=model_id[4:]))
                continue
            meta, path = library.model_file(model_id)
            models.append((meta, *read_model(path.read_bytes())))
        try:
            return compare_models(entry[0], models, target, context)
        except (OverflowError, FloatingPointError, np.linalg.LinAlgError):
            raise ValueError('Ces modèles ne donnent pas de prédiction finie sur ce fichier.')

    @app.patch('/api/library/<kind>/<item_id>')
    def library_rename(kind, item_id):
        payload = request.get_json(silent=True)
        return jsonify(library.rename(kind, item_id, payload.get('name') if isinstance(payload, dict) else None))

    @app.delete('/api/library/<kind>/<item_id>')
    def library_delete(kind, item_id):
        return jsonify(library.delete(kind, item_id))

    def update_worker(job_id, parent, dataset_frame, new_frame, filename):
        from updates import add_results
        def progress(percent, title, detail):
            with lock:
                jobs[job_id].update(progress=percent, title=title, detail=detail)
        try:
            result, model, merged, update = add_results(parent, dataset_frame, new_frame, filename, progress)
            dataset_id = uuid.uuid4().hex
            metadata = describe(merged, parent['dataset']['filename'], dataset_id)
            options = {**parent['options'], 'dataset_id': dataset_id}
            metadata.update(target=options['target'], targets=options.get('targets', [options['target']]), features=options['features'])
            with lock:
                datasets[dataset_id] = (merged, metadata)
                while len(datasets) > 10:
                    datasets.popitem(last=False)
                snapshot = dict(jobs[job_id], result=result, model=model, dataset=metadata, options=options)
            library_ids = archive_model(snapshot, 'Ajout de résultats')
            with lock:
                jobs[job_id].update(status='done', progress=100, title='Résultats ajoutés', result=result, model=model,
                                    dataset=metadata, options=options, update=update, library_ids=library_ids,
                                    onnx=snapshot.get('onnx'))
        except Exception as exc:
            app.logger.exception('Échec de la mise à jour du modèle')
            with lock:
                jobs[job_id].update(status='error', error=f'L’ajout des résultats n’a pas abouti : {exc}')

    @app.post('/api/jobs/<job_id>/add-results')
    def add_results_route(job_id):
        """Nouvelle version du modèle : données complétées et réajustement à chaud."""
        uploaded = request.files.get('file')
        if uploaded is None or not uploaded.filename:
            raise ValueError('Choisissez un fichier CSV ou Excel contenant les nouveaux résultats.')
        return jsonify(id=start_add_results(job_id, uploaded.read(), uploaded.filename)), 202

    def start_add_results(job_id, raw, filename):
        parent = trained_job(job_id)
        filename = filename.replace('\\', '/').split('/')[-1]
        new_frame = read_frame(io.BytesIO(raw), filename)
        with lock:
            if any(j['status'] == 'running' for j in jobs.values()):
                raise Conflict('Un calcul est déjà en cours. Attendez sa fin.')
            dataset = datasets.get(parent['options'].get('dataset_id'))
            dataset_frame = dataset[0] if dataset else pd.DataFrame(parent['dataset']['records'], columns=[c['name'] for c in parent['dataset']['columns']])
            new_id = uuid.uuid4().hex
            jobs[new_id] = dict(id=new_id, status='running', progress=0, title='Ajout des résultats', detail=filename,
                                started=time.time(), dataset=parent['dataset'], options=parent['options'], csv=parent['csv'],
                                library_dataset=parent.get('library_dataset') or parent['dataset'].get('id'),
                                restored=parent.get('restored', False), parent=job_id)
            prune_jobs(jobs)
            executor.submit(update_worker, new_id, parent, dataset_frame, new_frame, filename)
        return new_id

    def trained_job(job_id):
        with lock:
            entry = jobs.get(job_id)
            if entry is None or entry['status'] != 'done':
                raise ValueError('Entraînez ou ouvrez un modèle avant de lancer cette action.')
            return entry

    def workbook_entry(workbook_id):
        with lock:
            entry = workbooks.get(workbook_id) if isinstance(workbook_id,str) else None
            if entry is None:
                raise ValueError('Ce classeur n’est plus disponible. Importez-le à nouveau.')
            return entry

    @app.post('/api/workbooks')
    def upload_workbook():
        uploaded = request.files.get('file')
        if uploaded is None or not uploaded.filename:
            raise ValueError('Choisissez un classeur .xlsx pour les prédictions.')
        return jsonify(store_workbook(uploaded.read(), uploaded.filename))

    def store_workbook(raw, filename):
        filename = filename.replace('\\','/').split('/')[-1]
        if not filename.lower().endswith('.xlsx'):
            raise ValueError('Choisissez un classeur .xlsx pour les prédictions.')
        workbook_id = uuid.uuid4().hex
        metadata = describe_workbook(raw, filename, workbook_id)
        with lock:
            workbooks[workbook_id] = raw
            while len(workbooks)>10:
                workbooks.popitem(last=False)
        return metadata

    @app.post('/api/workbooks/<workbook_id>/inspect')
    def inspect_workbook(workbook_id):
        payload = request.get_json(silent=True)
        if not isinstance(payload,dict):
            raise ValueError('Paramètres de feuille invalides.')
        return jsonify(inspect_sheet(workbook_entry(workbook_id), payload.get('sheet'), payload.get('header_row',1)))

    def excel_predict(job_id, options):
        entry = trained_job(job_id)
        if not isinstance(options,dict):
            raise ValueError('Paramètres Excel invalides.')
        raw = workbook_entry(options.get('workbook_id'))
        return predict_workbook(raw, entry['model'], entry['result']['features'], options)

    @app.post('/api/jobs/<job_id>/predict-excel')
    def excel_predictions(job_id):
        output, summary = excel_predict(job_id, request.get_json(silent=True))
        return Response(output, mimetype='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
                        headers={'Content-Disposition':'attachment; filename=predictions.xlsx',
                                 'X-GP-Summary':json.dumps(summary)})

    @app.post('/api/jobs/<job_id>/suggestions')
    def propose_points(job_id):
        return jsonify(propose(job_id, request.get_json(silent=True)))

    def propose(job_id, payload):
        entry = trained_job(job_id)
        design=suggestions(entry['model'],entry['result'],payload)
        with lock: entry['design']=design
        return design

    @app.post('/api/design')
    def make_design():
        return jsonify(design_plan(request.get_json(silent=True)))

    def design_plan(payload):
        if not isinstance(payload,dict): raise ValueError('Paramètres du plan invalides.')
        entry=dataset_entry(payload.get('dataset_id'))
        if entry is None: raise ValueError('Importez un jeu de données pour définir les variables du plan.')
        frame,metadata=entry
        features=payload.get('features'); overrides=payload.get('column_types',{})
        if (not isinstance(features,list) or not features
                or any(not isinstance(n,str) or n not in frame.columns for n in features) or len(set(features))!=len(features)
                or not isinstance(overrides,dict)):
            raise ValueError('Choisissez des entrées distinctes et présentes dans le fichier.')
        schema=[]; selected=frame[features].copy()
        for name in features:
            kind=overrides.get(name,infer_type(frame[name]))
            if kind not in ('numeric','categorical'): raise ValueError('Type d’entrée invalide.')
            column=dict(name=name,type=kind)
            if kind=='categorical':
                selected[name]=selected[name].map(lambda v:np.nan if pd.isna(v) else category(v))
                column['categories']=sorted(selected[name].dropna().unique().tolist())
            else: selected[name]=numeric_column(selected[name])
            schema.append(column)
        exclude=payload.get('exclude_known',True)
        if type(exclude) is not bool: raise ValueError('Option d’exclusion des observations invalide.')
        design=generate_design(payload,schema,selected.dropna().to_numpy(dtype=object).tolist() if exclude else None)
        design['targets']=payload.get('targets',[])
        if not isinstance(design['targets'],list) or any(not isinstance(n,str) or n not in frame.columns or n in features for n in design['targets']):
            raise ValueError('Les sorties du plan doivent être des colonnes distinctes des entrées.')
        with lock:
            model_job=jobs.get(payload.get('job_id')) if isinstance(payload.get('job_id'),str) else None
            if model_job is not None and model_job['status']=='done' and model_job['result']['features']==features:
                model_job['design']=design
        return design

    @app.get('/api/jobs/<job_id>/report.pdf')
    def report(job_id):
        from report_export import make_report
        return Response(make_report(trained_job(job_id)),mimetype='application/pdf',headers={'Content-Disposition':'attachment; filename=rapport-complet.pdf'})

    # Toutes les fonctions ci-dessus restent accessibles (interface web, scripts, tests).
    core = SimpleNamespace(**{name: value for name, value in locals().items() if not name.startswith('_')})
    app.extensions['gp'] = core
    return core
