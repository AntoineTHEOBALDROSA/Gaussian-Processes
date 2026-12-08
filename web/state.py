"""État de l'interface d'un navigateur, gardé sur le serveur (cookie gp_ui).

Chaque action modifie cet état puis la page est rendue à nouveau ; Datastar ne
remplace dans le navigateur que ce qui a changé. Les données lourdes (fichiers,
résultats, modèles) restent dans le serveur JSON (core) : l'état n'en garde que
les identifiants.
"""
import threading
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field

from templates import CATALOG, GP_BASE, GP_EXTENDED, BASELINES

TEMPLATE_PRESETS = {'default': GP_BASE + BASELINES, 'all': [e['name'] for e in CATALOG], 'gp': GP_BASE}
MAX_SESSIONS = 50


@dataclass
class Session:
    id: str
    dataset_id: str | None = None
    config: dict = field(default_factory=dict)  # colonne -> {role: ignore|input|output, type: numeric|categorical}
    quality: str = 'standard'
    device: str = 'cpu'
    templates: list = field(default_factory=lambda: list(TEMPLATE_PRESETS['default']))
    search_points: int | None = None
    kernel_bounds: dict | None = None
    job_id: str | None = None
    trained: bool = False
    restored: bool = False
    step: int = 1
    note: str = ''  # état affiché à la place du statut par défaut (« Configuration modifiée »…)
    target: str | None = None
    tab: str = 'parity'
    slice: int = 0
    axes: dict = field(default_factory=lambda: {'x': '0', 'y': '1', 'z': ''})
    kernel_class: int = 0
    input_tab: str = 'table'
    table_top: float = 0  # défilement du tableau des données (px)
    tolerances: dict = field(default_factory=dict)
    prediction: dict = field(default_factory=dict)  # values, result, error
    transfer: str = ''
    error: str = ''
    downloads: list = field(default_factory=list)  # [(url, nom)] téléchargés automatiquement au prochain rendu
    planner: dict | None = None
    excel: dict | None = None
    compare: dict | None = None
    design_id: str | None = None
    pending: bool = False  # calcul lancé : résultats affichés dès qu'il se termine
    drafts: dict = field(default_factory=dict)  # texte des tolérances en cours de saisie


class Sessions:
    def __init__(self):
        self.items, self.lock = OrderedDict(), threading.Lock()

    def get(self, sid):
        with self.lock:
            session = self.items.get(sid) if sid else None
            if session is None:
                session = Session(uuid.uuid4().hex)
                self.items[session.id] = session
                while len(self.items) > MAX_SESSIONS:
                    self.items.popitem(last=False)
            self.items.move_to_end(session.id)
            return session


# ---------------------------------------------------------------- sélection
def features(s, columns):
    return [c for c in columns if s.config.get(c, {}).get('role') == 'input']


def targets(s, columns):
    return [c for c in columns if s.config.get(c, {}).get('role') == 'output']


def types(s):
    return {name: c['type'] for name, c in s.config.items()}


def templates_from_options(options):
    if isinstance(options.get('templates'), list):
        return list(options['templates'])
    return list(TEMPLATE_PRESETS['all' if options.get('kernel_search') == 'extended' else 'default'])


# ---------------------------------------------------------------- transitions
def forget_result(s):
    s.job_id, s.trained, s.restored, s.target = None, False, False, None
    s.prediction, s.planner, s.excel, s.design_id, s.downloads, s.pending = {}, None, None, None, [], False


def set_dataset(s, metadata):
    """Nouveau fichier : rôles proposés (sortie = dernière colonne ou F, entrées = les autres sauf identifiants)."""
    forget_result(s)
    s.dataset_id, s.error, s.note, s.input_tab, s.compare, s.table_top = metadata['id'], '', '', 'table', None, 0
    s.config = {c['name']: {'role': 'output' if c['name'] == metadata['target'] else 'input' if c['name'] in metadata['features'] else 'ignore',
                            'type': c.get('type') or ('numeric' if c.get('numeric') else 'categorical')} for c in metadata['columns']}
    s.step = 2


def apply_configuration(s, metadata, options):
    outputs = options.get('targets') or [options['target']]
    column_types = options.get('column_types') or {}
    s.config = {c['name']: {'role': 'output' if c['name'] in outputs else 'input' if c['name'] in options['features'] else 'ignore',
                            'type': column_types.get(c['name']) or c.get('type') or ('numeric' if c.get('numeric') else 'categorical')}
                for c in metadata['columns']}
    s.quality, s.device = options.get('quality', 'standard'), options.get('device', 'cpu')
    s.templates = templates_from_options(options)
    s.kernel_bounds = options.get('kernel_bounds') or ({'length': options['length_bounds']} if options.get('length_bounds') else None)
    s.search_points = options.get('search_points')


def configuration_changed(s):
    """Une configuration modifiée rend le modèle affiché caduc."""
    if s.job_id:
        forget_result(s)
        s.note, s.step = 'Configuration modifiée', 2
    s.planner, s.design_id = None, None


def reset(s):
    keep = s.id, s.tolerances
    s.__dict__.update(Session(keep[0]).__dict__)
    s.tolerances = keep[1]


def show_result(s, result):
    """Résultats affichés : sortie active conservée si elle existe encore."""
    outputs = result.get('targets') or [result['target']]
    s.trained, s.step, s.note, s.pending = True, 3, '', False
    s.target = s.target if s.target in outputs else result['target']
    s.prediction, s.planner, s.excel = {}, None, None
    s.slice, s.kernel_class = 0, 0
    s.axes = {'x': '0', 'y': '1' if len(result['features']) > 1 else 'target', 'z': ''}
