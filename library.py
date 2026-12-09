"""Bibliothèque persistante des jeux de données et des modèles.

Tout est conservé sur disque (dossier library/ du projet, ou GP_LIBRARY) :
- datasets/<id>.csv|.xlsx : fichier importé tel quel, <id>.json : description ;
- models/<id>.onnx.zst : un modèle ONNX autonome par sortie, compressé zstd
  (les anciennes entrées <id>.gpmodel restent lisibles),
  <id>.json : résumé affiché dans la barre latérale.
L'identifiant d'un jeu de données est l'empreinte de son contenu : réimporter
le même fichier ne crée pas de doublon. Rouvrir un modèle passe par les mêmes
contrôles qu'un fichier téléchargé puis rouvert.
"""
import hashlib
import json
import os
import re
import threading
import time
import uuid
from pathlib import Path

KINDS = ('datasets', 'models')
_ID = re.compile(r'^[0-9a-f]{16,32}$')
MAX_NAME = 120
MODEL_SUFFIX = '.onnx.zst'


def model_suffix(meta):
    """Extension du fichier d'un modèle : .onnx.zst, ou .gpmodel pour les entrées antérieures."""
    suffix = meta.get('suffix', '.gpmodel')
    if suffix not in (MODEL_SUFFIX, '.gpmodel'):
        raise ValueError('Format du modèle inconnu.')
    return suffix


def default_root():
    return Path(__file__).resolve().parent / 'library'


class Library:
    def __init__(self, root=None):
        self.root = Path(root or os.environ.get('GP_LIBRARY') or default_root())
        self.lock = threading.RLock()
        for kind in KINDS:
            (self.root / kind).mkdir(parents=True, exist_ok=True)

    # Chemins et métadonnées
    def _check(self, kind, item_id):
        if kind not in KINDS or not isinstance(item_id, str) or not _ID.match(item_id):
            raise ValueError('Élément de bibliothèque inconnu.')

    def _meta_path(self, kind, item_id):
        self._check(kind, item_id)
        return self.root / kind / (item_id + '.json')

    def _write_meta(self, kind, meta):
        path = self._meta_path(kind, meta['id'])
        temporary = path.with_suffix('.json.tmp')
        temporary.write_text(json.dumps(meta, ensure_ascii=False), encoding='utf-8')
        os.replace(temporary, path)  # jamais de fichier à moitié écrit

    def meta(self, kind, item_id):
        path = self._meta_path(kind, item_id)
        if not path.is_file():
            raise ValueError('Cet élément n’est plus dans la bibliothèque.')
        return json.loads(path.read_text(encoding='utf-8'))

    def list(self):
        out = {}
        with self.lock:
            for kind in KINDS:
                items = []
                for path in (self.root / kind).glob('*.json'):
                    try:
                        items.append(json.loads(path.read_text(encoding='utf-8')))
                    except (OSError, ValueError):
                        continue  # entrée illisible : ignorée plutôt que bloquante
                out[kind] = sorted(items, key=lambda m: m.get('created', 0), reverse=True)
        return out

    # Jeux de données
    def dataset_id(self, raw):
        return hashlib.sha256(raw).hexdigest()[:24]

    def save_dataset(self, raw, filename, rows, columns):
        item_id = self.dataset_id(raw)
        suffix = Path(filename).suffix.lower()
        with self.lock:
            path = self.root / 'datasets' / (item_id + suffix)
            if self._meta_path('datasets', item_id).is_file():
                meta = self.meta('datasets', item_id)
                meta['used'] = time.time()
            else:
                path.write_bytes(raw)
                meta = dict(id=item_id, name=Path(filename).stem[:MAX_NAME], filename=filename, suffix=suffix,
                            rows=int(rows), columns=int(columns), size=len(raw), created=time.time(), used=time.time())
            self._write_meta('datasets', meta)
        return meta

    def dataset_file(self, item_id):
        meta = self.meta('datasets', item_id)
        if meta.get('suffix') not in ('.csv', '.xlsx'):
            raise ValueError('Format du jeu de données inconnu.')
        path = self.root / 'datasets' / (item_id + meta['suffix'])
        if not path.is_file():
            raise ValueError('Le fichier de ce jeu de données a disparu de la bibliothèque.')
        return meta, path

    # Modèles
    def save_model(self, archive, summary, suffix=MODEL_SUFFIX):
        digest = hashlib.sha256(archive).hexdigest()
        with self.lock:
            # Le même fichier ouvert deux fois ne crée pas de doublon.
            existing = next((m for m in self.list()['models'] if m.get('hash') == digest), None)
            if existing is not None:
                return existing
            item_id = uuid.uuid4().hex
            (self.root / 'models' / (item_id + suffix)).write_bytes(archive)
            meta = dict(id=item_id, created=time.time(), size=len(archive), hash=digest, suffix=suffix, **summary)
            meta['name'] = str(meta.get('name') or 'Modèle')[:MAX_NAME]
            self._write_meta('models', meta)
        return meta

    def model_file(self, item_id):
        meta = self.meta('models', item_id)
        path = self.root / 'models' / (item_id + model_suffix(meta))
        if not path.is_file():
            raise ValueError('Le fichier de ce modèle a disparu de la bibliothèque.')
        return meta, path

    # Gestion
    def update_meta(self, kind, item_id, fields):
        with self.lock:
            meta = self.meta(kind, item_id)
            meta.update(fields)
            self._write_meta(kind, meta)
        return meta

    def link(self, model_id, dataset_id, linked=True):
        """Associe (ou dissocie) un modèle et un autre jeu de données : il apparaît dans ses résultats enregistrés."""
        self.meta('datasets', dataset_id)
        with self.lock:
            meta = self.meta('models', model_id)
            others = [d for d in meta.get('linked_datasets', []) if d != dataset_id]
            meta['linked_datasets'] = others + [dataset_id] if linked else others
            self._write_meta('models', meta)
        return meta

    def rename(self, kind, item_id, name):
        if not isinstance(name, str) or not name.strip():
            raise ValueError('Donnez un nom non vide.')
        with self.lock:
            meta = self.meta(kind, item_id)
            meta['name'] = name.strip()[:MAX_NAME]
            self._write_meta(kind, meta)
        return meta

    def delete(self, kind, item_id):
        with self.lock:
            meta = self.meta(kind, item_id)
            suffix = meta.get('suffix', '') if kind == 'datasets' else model_suffix(meta)
            for path in (self.root / kind / (item_id + suffix), self._meta_path(kind, item_id)):
                try:
                    path.unlink()
                except FileNotFoundError:
                    pass
        return meta


def model_summary(job, source):
    """Résumé affiché dans la bibliothèque pour un modèle entraîné ou mis à jour."""
    result, dataset = job['result'], job['dataset']
    outputs = result.get('outputs') or [result]
    first = outputs[0]
    metrics = first.get('metrics', {})
    if first.get('type') == 'categorical':
        score = dict(label='Exactitude', value=metrics.get('accuracy'), unit='%')
    else:
        score = dict(label='RMSE', value=metrics.get('rmse'))
    stem = Path(dataset.get('filename') or 'données').stem
    targets = result.get('targets') or [result['target']]
    # Jeu de données d'origine dans la bibliothèque, conservé à travers « Ajouter des résultats » et la réouverture.
    origin = job.get('library_dataset') or dataset.get('id')
    relaunched = job.get('options', {}).get('relaunched_from')
    return dict(name=f"{stem} · {', '.join(targets)}", source=source, dataset=dataset.get('filename'),
                dataset_id=origin, targets=targets, features=result['features'],
                **(dict(relaunched_from=relaunched) if relaunched else {}),
                kernels=[o.get('kernel') for o in outputs], score=score,
                points=result.get('model_count') or result.get('train_count'), **result_digest(result))


def result_digest(result):
    """Résultats comparables d'un modèle : métriques de test et score de validation de chaque sortie."""
    outputs = []
    for o in result.get('outputs') or [result]:
        chosen = next((r for r in o.get('ranking', []) if r.get('name') == o.get('kernel')), {})
        outputs.append(dict(target=o.get('target'), type=o.get('type', 'numeric'), family=o.get('family', 'GP'),
                            kernel=o.get('kernel'), metrics=o.get('metrics', {}), cv=chosen.get('score', chosen.get('rmse')),
                            score_name=o.get('score_name', 'RMSE'), candidates=len(o.get('ranking', []))))
    return dict(outputs=outputs, train_count=result.get('train_count'), test_count=result.get('test_count'),
                added=len(result.get('data', {}).get('added', [])), updates=len(result.get('updates', [])))


def link_models(content):
    """Rattache chaque modèle à son jeu de données de la bibliothèque (dataset_ref) et compte les modèles par jeu.

    Identifiant d'origine d'abord ; à défaut (anciennes entrées, fichiers ouverts), même nom de fichier s'il est unique.
    linked : autres jeux de données auxquels l'utilisateur a associé le modèle.
    """
    datasets = {d['id']: d for d in content['datasets']}
    for model in content['models']:
        ref = model.get('dataset_id') if model.get('dataset_id') in datasets else None
        if ref is None and model.get('dataset'):
            same = [d['id'] for d in content['datasets'] if d.get('filename') == model['dataset']]
            ref = same[0] if len(same) == 1 else None
        model['dataset_ref'] = ref
        model['linked'] = [d for d in model.get('linked_datasets', []) if d in datasets and d != ref]
    for dataset in content['datasets']:
        dataset['models'] = sum(m['dataset_ref'] == dataset['id'] or dataset['id'] in m['linked'] for m in content['models'])
    return content
