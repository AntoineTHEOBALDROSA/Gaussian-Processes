"""Modèles au format ONNX compressé zstd (.onnx.zst), un fichier par sortie.

Chaque fichier est autonome : n'importe quel moteur ONNX (onnxruntime en C++,
C#, Java, Python…) calcule les prédictions à partir des entrées brutes.
- Entrées : une par variable, tenseur [N, 1] ; double pour une entrée
  numérique, chaîne pour une catégorie (modalité inconnue -> vecteur nul).
- Le graphe applique l'encodage (indicatrices), la standardisation, le noyau
  appris et le posterior du GP.
- Régression : sorties « mean » et « std » (écart-type prédictif, bruit
  compris), dans les unités de la sortie. « std » demande l'inverse du facteur
  de Cholesky (n × n) : il n'est exporté que jusqu'à GP_ONNX_STD_POINTS points
  (3 000 par défaut), au-delà le fichier deviendrait très lourd.
- Classification : sorties « probabilities » [N, classes] (Laplace +
  quadrature de Gauss-Hermite à 32 points, comme l'application) et « label ».
Les propriétés personnalisées ONNX (metadata_props) contiennent en JSON tout ce
qu'il faut à l'application pour rouvrir l'étude : schéma des entrées, noyau,
données d'apprentissage utilisées, partage, résultats et graphiques. Le graphe
n'est jamais exécuté par l'application : elle reconstruit le modèle à partir
des tableaux du fichier, avec des contrôles stricts.
"""
import copy
import io
import json
import math
import os
import numpy as np
import pandas as pd
import onnx
import zstandard
from onnx import TensorProto, helper, numpy_helper
from scipy.linalg import solve_triangular

FORMAT = 'processus-gaussiens-onnx'
VERSION = 1
SUFFIX = '.onnx.zst'
OPSET, ML_OPSET, IR_VERSION = 17, 3, 8  # versions largement prises en charge
PREFIX = '__gp__/'  # noms internes du graphe, distincts des noms de variables
MAX_BYTES = 768 * 1024 * 1024  # taille décompressée maximale acceptée à l'ouverture
ZSTD_MAGIC = b'\x28\xb5\x2f\xfd'
HERMITE_POINTS = 32


def std_points():
    try:
        return max(0, int(os.environ.get('GP_ONNX_STD_POINTS', '3000')))
    except ValueError:
        return 3000


# ---------------------------------------------------------------- graphe ONNX
class Graph:
    def __init__(self):
        self.nodes, self.initializers, self.count = [], [], 0

    def name(self, base):
        self.count += 1
        return f'{PREFIX}{base}_{self.count}'

    def tensor(self, value, name=None, dtype=np.float64):
        name = name or self.name('const')
        array = np.asarray(value, dtype=dtype) if dtype is not object else np.asarray(value, dtype=object)
        self.initializers.append(numpy_helper.from_array(array, name))
        return name

    def op(self, op_type, inputs, outputs=None, domain='', **attributes):
        outputs = outputs or [self.name(op_type.lower())]
        self.nodes.append(helper.make_node(op_type, list(inputs), list(outputs), domain=domain, **attributes))
        return outputs[0]

    def sum_rows(self, value, keep=True):
        return self.op('ReduceSum', [value, self.tensor([1], dtype=np.int64)], keepdims=1 if keep else 0)


def encode_inputs(g, schema):
    """Entrées brutes -> matrice encodée [N, D], dans l'ordre d'InputEncoder."""
    inputs, blocks = [], []
    for entry in schema:
        if entry['type'] == 'categorical':
            categories = entry['categories']
            inputs.append(helper.make_tensor_value_info(entry['name'], TensorProto.STRING, ['N', 1]))
            # Modalité inconnue -> indice hors plage -> ligne d'indicatrices nulle.
            index = g.op('LabelEncoder', [entry['name']], domain='ai.onnx.ml', keys_strings=categories,
                         values_int64s=list(range(len(categories))), default_int64=len(categories))
            hot = g.op('Equal', [index, g.tensor([list(range(len(categories)))], dtype=np.int64)])  # [N, K]
            blocks.append(g.op('Cast', [hot], to=TensorProto.DOUBLE))
        else:
            inputs.append(helper.make_tensor_value_info(entry['name'], TensorProto.DOUBLE, ['N', 1]))
            blocks.append(entry['name'])
    encoded = blocks[0] if len(blocks) == 1 else g.op('Concat', blocks, axis=1)
    return inputs, encoded


def _scaled_sqdist(g, A, B, length):
    """Distances au carré entre A [N, D] et B [M, D], divisées par les longueurs ; [N, M] ≥ 0."""
    lengths = g.tensor(length)
    As, Bs = g.op('Div', [A, lengths]), g.op('Div', [B, lengths])
    a2 = g.sum_rows(g.op('Mul', [As, As]))                                   # [N, 1]
    b2 = g.op('Transpose', [g.sum_rows(g.op('Mul', [Bs, Bs]))], perm=[1, 0])  # [1, M]
    cross = g.op('MatMul', [As, g.op('Transpose', [Bs], perm=[1, 0])])
    d2 = g.op('Sub', [g.op('Add', [a2, b2]), g.op('Mul', [cross, g.tensor(2.)])])
    return g.op('Max', [d2, g.tensor(0.)])


def kernel_graph(g, desc, A, B, need_diag):
    """Noyau décrit par model_io.encode_kernel : (covariance croisée [N, M], diagonale de k(A, A)).

    La diagonale est un scalaire (noyaux stationnaires) ou un vecteur [N].
    """
    kind = desc['type']
    if kind in ('Sum', 'Product'):
        left = kernel_graph(g, desc['left'], A, B, need_diag)
        right = kernel_graph(g, desc['right'], A, B, need_diag)
        op = 'Add' if kind == 'Sum' else 'Mul'
        return g.op(op, [left[0], right[0]]), (g.op(op, [left[1], right[1]]) if need_diag else None)
    if kind == 'Exponentiation':
        inner = kernel_graph(g, desc['kernel'], A, B, need_diag)
        power = g.tensor(float(desc['exponent']))
        return g.op('Pow', [inner[0], power]), (g.op('Pow', [inner[1], power]) if need_diag else None)
    if kind == 'Projection':  # noyau d'une entrée : colonnes sélectionnées dans A et B
        columns = g.tensor(desc['columns'], dtype=np.int64)
        return kernel_graph(g, desc['kernel'], g.op('Gather', [A, columns], axis=1), g.op('Gather', [B, columns], axis=1), need_diag)
    if kind == 'ExpSineSquared':  # exp(-2 sin²(π d / p) / ℓ²)
        d = g.op('Sqrt', [_scaled_sqdist(g, A, B, np.ones(1))])
        s = g.op('Sin', [g.op('Mul', [d, g.tensor(math.pi / float(desc['periodicity']))])])
        k = g.op('Exp', [g.op('Mul', [g.op('Mul', [s, s]), g.tensor(-2. / float(desc['length_scale']) ** 2)])])
        return k, (g.tensor(1.) if need_diag else None)
    if kind == 'ConstantKernel':
        value = g.tensor(float(desc['value']))
        return value, value
    if kind == 'WhiteKernel':  # bruit : nul entre points distincts, présent sur la diagonale
        return g.tensor(0.), g.tensor(float(desc['value']))
    if kind == 'DotProduct':
        offset = g.tensor(float(desc['value']) ** 2)
        cross = g.op('Add', [g.op('MatMul', [A, g.op('Transpose', [B], perm=[1, 0])]), offset])
        diag = g.op('Add', [g.sum_rows(g.op('Mul', [A, A]), keep=False), offset]) if need_diag else None
        return cross, diag
    def one():  # constante créée seulement si elle sert (pas d'initialiseur inutilisé)
        return g.tensor(1.)
    diag = one() if need_diag else None
    d2 = _scaled_sqdist(g, A, B, np.asarray(desc['length_scale'], dtype=float))
    if kind == 'RBF':
        return g.op('Exp', [g.op('Mul', [d2, g.tensor(-.5)])]), diag
    if kind == 'RationalQuadratic':
        alpha = float(desc['alpha'])
        base = g.op('Add', [one(), g.op('Div', [d2, g.tensor(2 * alpha)])])
        return g.op('Pow', [base, g.tensor(-alpha)]), diag
    if kind == 'Matern':
        nu = float(desc['nu'])
        d = g.op('Sqrt', [d2])
        if nu == .5:
            return g.op('Exp', [g.op('Neg', [d])]), diag
        t = g.op('Mul', [d, g.tensor(math.sqrt(3.) if nu == 1.5 else math.sqrt(5.))])
        poly = g.op('Add', [one(), t])
        if nu == 2.5:
            poly = g.op('Add', [poly, g.op('Div', [g.op('Mul', [t, t]), g.tensor(3.)])])
        return g.op('Mul', [poly, g.op('Exp', [g.op('Neg', [t])])]), diag
    raise ValueError('Noyau non exportable en ONNX : ' + str(kind))


def _cholesky_inverse_t(cholesky):
    """(L⁻¹)ᵀ : K Linvᵀ donne directement les lignes de L⁻¹ Kᵀ."""
    inverse = solve_triangular(cholesky, np.eye(len(cholesky)), lower=True, check_finite=False)
    return inverse.T.copy()


def _variance(g, cross, diag, inverse_t):
    v = g.op('MatMul', [cross, inverse_t])
    reduced = g.sum_rows(g.op('Mul', [v, v]), keep=False)
    return g.op('Max', [g.op('Sub', [diag, reduced]), g.tensor(0.)])


def output_names(schema, wanted):
    taken = {e['name'] for e in schema}
    return {w: (w if w not in taken else w + '_output') for w in wanted}


def regression_graph(schema, state, arrays, with_std):
    from model_io import encode_kernel
    g = Graph()
    inputs, encoded = encode_inputs(g, schema)
    Z = g.op('Div', [g.op('Sub', [encoded, g.tensor(arrays['input_mean'], PREFIX + 'input_mean')]),
                     g.tensor(arrays['input_scale'], PREFIX + 'input_scale')])
    x_train = g.tensor(arrays['x_train'], PREFIX + 'x_train')
    desc = encode_kernel(state['kernel'])
    cross, diag = kernel_graph(g, desc, Z, x_train, with_std)
    names = output_names(schema, ['mean', 'std'])
    y_std, y_mean = g.tensor(state['y_std']), g.tensor(state['y_mean'])
    latent = g.op('MatMul', [cross, g.tensor(arrays['coefficients'], PREFIX + 'coefficients')])
    if state.get('intercept'):  # SVR
        latent = g.op('Add', [latent, g.tensor(float(state['intercept']))])
    g.op('Add', [g.op('Mul', [latent, y_std]), y_mean], [names['mean']])
    outputs = [helper.make_tensor_value_info(names['mean'], TensorProto.DOUBLE, ['N'])]
    if with_std:
        inverse_t = g.tensor(_cholesky_inverse_t(arrays['cholesky']), PREFIX + 'cholesky_inverse_t')
        g.op('Mul', [g.op('Sqrt', [_variance(g, cross, diag, inverse_t)]), y_std], [names['std']])
        outputs.append(helper.make_tensor_value_info(names['std'], TensorProto.DOUBLE, ['N']))
    return g, inputs, outputs, names, dict(type='numeric', kernel=desc, y_mean=state['y_mean'], y_std=state['y_std'])


def classification_graph(schema, model, with_variance=True):
    from model_io import encode_kernel
    g = Graph()
    inputs, encoded = encode_inputs(g, schema)
    Z = g.op('Div', [g.op('Sub', [encoded, g.tensor(model.scaler_x.mean_, PREFIX + 'input_mean')]),
                     g.tensor(model.scaler_x.scale_, PREFIX + 'input_scale')])
    nodes, weights = np.polynomial.hermite.hermgauss(HERMITE_POINTS)
    nodes_name, weights_name = g.tensor(nodes[None, :]), g.tensor(weights / math.sqrt(math.pi))
    probabilities, binaries = [], []
    for j, binary in enumerate(model.binaries):
        prefix = f'{PREFIX}binary{j}/'
        desc = encode_kernel(binary['kernel'])
        binaries.append(dict(kernel=desc))
        x_train = g.tensor(binary['x_train'], prefix + 'x_train')
        cross, diag = kernel_graph(g, desc, Z, x_train, with_variance)
        mean = g.op('MatMul', [cross, g.tensor(binary['coefficients'], prefix + 'coefficients')])
        weights = g.tensor(binary['weights'], prefix + 'weights')
        if with_variance:
            weighted = g.op('Mul', [cross, weights])
            variance = _variance(g, weighted, diag, g.tensor(_cholesky_inverse_t(binary['cholesky']), prefix + 'cholesky_inverse_t'))
        else:  # modèle trop grand : probabilité au mode latent (même classe prédite en binaire)
            variance = g.op('Mul', [mean, g.tensor(0.)])
        axis = g.tensor([1], dtype=np.int64)
        spread = g.op('Sqrt', [g.op('Mul', [g.op('Unsqueeze', [variance, axis]), g.tensor(2.)])])
        argument = g.op('Add', [g.op('Unsqueeze', [mean, axis]), g.op('Mul', [spread, nodes_name])])
        probabilities.append(g.op('Unsqueeze', [g.op('MatMul', [g.op('Sigmoid', [argument]), weights_name]), axis]))
    if len(model.classes) == 2:
        probabilities = [g.op('Sub', [g.tensor(1.), probabilities[0]]), probabilities[0]]
    stacked = g.op('Concat', probabilities, axis=1)
    clipped = g.op('Min', [g.op('Max', [stacked, g.tensor(1e-12)]), g.tensor(1.)])
    names = output_names(schema, ['probabilities', 'label'])
    g.op('Div', [clipped, g.sum_rows(clipped)], [names['probabilities']])
    index = g.op('ArgMax', [names['probabilities']], axis=1, keepdims=0)
    g.op('Gather', [g.tensor(model.classes, dtype=object), index], [names['label']], axis=0)
    outputs = [helper.make_tensor_value_info(names['probabilities'], TensorProto.DOUBLE, ['N', len(model.classes)]),
               helper.make_tensor_value_info(names['label'], TensorProto.STRING, ['N'])]
    return g, inputs, outputs, names, dict(type='categorical', classes=list(model.classes), binaries=binaries,
                                           variance_included=with_variance)


def point_classification_graph(schema, model):
    """KRR/SVM de classification : probabilités = softmax(T · (k(z, X) · coefficients + intercept))."""
    from model_io import encode_kernel
    g = Graph()
    inputs, encoded = encode_inputs(g, schema)
    a = model.arrays
    Z = g.op('Div', [g.op('Sub', [encoded, g.tensor(a['input_mean'], PREFIX + 'input_mean')]), g.tensor(a['input_scale'], PREFIX + 'input_scale')])
    desc = encode_kernel(model.kernel)
    cross, _ = kernel_graph(g, desc, Z, g.tensor(a['x_train'], PREFIX + 'x_train'), False)
    scores = g.op('Add', [g.op('MatMul', [cross, g.tensor(a['coefficients'], PREFIX + 'coefficients')]),
                          g.tensor(model.intercept, PREFIX + 'intercept')])
    names = output_names(schema, ['probabilities', 'label'])
    soft = g.op('Softmax', [g.op('Mul', [scores, g.tensor(model.temperature)])], axis=1)
    clipped = g.op('Max', [soft, g.tensor(1e-12)])
    g.op('Div', [clipped, g.sum_rows(clipped)], [names['probabilities']])
    index = g.op('ArgMax', [names['probabilities']], axis=1, keepdims=0)
    g.op('Gather', [g.tensor(model.classes, dtype=object), index], [names['label']], axis=0)
    outputs = [helper.make_tensor_value_info(names['probabilities'], TensorProto.DOUBLE, ['N', len(model.classes)]),
               helper.make_tensor_value_info(names['label'], TensorProto.STRING, ['N'])]
    return g, inputs, outputs, names, dict(type='categorical', classes=list(model.classes), kernel=desc, family=model.family,
                                           template=model.name, hyper=model.hyper, temperature=model.temperature)


# ------------------------------------------------------- résultats par sortie
def output_keys(result):
    return set().union(*(o.keys() for o in result['outputs']))


def split_result(result, target):
    """Résultats d'une seule sortie, sans les copies : données des coupes et doublon de niveau supérieur."""
    output = copy.deepcopy(next(o for o in result['outputs'] if o['target'] == target))
    output['slices'] = [{k: v for k, v in s.items() if k not in ('train_x', 'train_y')} for s in output.get('slices', [])]
    core = {k: copy.deepcopy(v) for k, v in result.items() if k not in output_keys(result) and k != 'outputs'}
    features = result['features']
    data = core['data']
    data['y_by_target'] = {target: data['y_by_target'][target]}
    data['y'] = data['y_by_target'][target]
    core['targets'] = [target]
    core['column_types'] = {k: v for k, v in result['column_types'].items() if k in features or k == target}
    return dict(core=core, output=output)


def join_result(stored):
    """Inverse de split_result : reconstruit les coupes et le niveau supérieur attendu par l'interface."""
    core, output = copy.deepcopy(stored['core']), copy.deepcopy(stored['output'])
    data, target = core['data'], output['target']
    for j, plot in enumerate(output.get('slices', [])):
        plot['train_x'] = [row[j] for row in data['x']]
        plot['train_y'] = data['y_by_target'][target]
    return {**core, **output, 'outputs': [output], 'target': target, 'targets': [target]}


def split_predictions(csv, result, target):
    """Colonnes du CSV de test propres à une sortie (entrées comprises)."""
    frame = pd.read_csv(io.BytesIO(csv), sep=';', dtype=str, keep_default_na=False, encoding='utf-8-sig')
    targets = sorted(result['targets'], key=len, reverse=True)
    def owner(column):
        return next((t for t in targets if column.startswith(t + ' ')), None)
    keep = [c for c in frame.columns if c == 'ligne_donnees' or c in result['features'] or owner(c) == target]
    return frame[keep].to_csv(index=False, sep=';').encode('utf-8-sig')


def read_result(raw):
    """Résultats de l'étude stockés dans un .onnx(.zst), sans reconstruire le modèle."""
    model = onnx.load_model_from_string(decompress(raw))
    props = {p.key: p.value for p in model.metadata_props}
    if props.get('gp.format') != FORMAT:
        raise ValueError('Fichier ONNX d’une autre application.')
    return join_result(json.loads(props['gp.study'])['result'])


def target_job(job, target):
    """Vue d'une analyse limitée à une sortie (résumé de bibliothèque)."""
    return dict(job, result=join_result(split_result(job['result'], target)))


# ------------------------------------------------------------- enregistrement
def output_files(job):
    """[(sortie, nom de fichier suggéré, octets .onnx.zst)] : un fichier par sortie du modèle."""
    from typed_models import ModelBundle
    bundle, result = job['model'], job['result']
    if not isinstance(bundle, ModelBundle):
        raise ValueError('Ce modèle d’ancien format ne peut pas être exporté en ONNX. Relancez l’analyse.')
    stem = os.path.splitext(job['dataset'].get('filename') or 'modele')[0]
    files = []
    for target in bundle.outputs:
        files.append((target, f'{stem}-{target}{SUFFIX}', compress(build_model(job, target).SerializeToString())))
    return files


def build_model(job, target):
    from bundle_io import regression_state
    bundle, result, options = job['model'], job['result'], job['options']
    schema = [dict(name=e['name'], type=e['type'], **({'categories': e['categories']} if e['type'] == 'categorical' else {}))
              for e in bundle.encoder.schema]
    entry = bundle.outputs[target]
    point = getattr(entry['model'], 'uncertainty', True) is False
    if point and entry['type'] == 'categorical':  # KRR / SVM de classification
        m = entry['model']
        g, inputs, outputs, names, model_state = point_classification_graph(schema, m)
        description = (f'Classification {m.family} ({m.name}) de « {target} ». Sorties : {names["probabilities"]} '
                       f'(probabilités calibrées par température, classes dans l’ordre de gp.classes), {names["label"]} (classe prédite).')
        points = len(m.arrays['x_train'])
    elif point:  # KRR / SVR : même graphe, sans écart-type
        m = entry['model']
        state = dict(kernel=m.kernel, y_mean=m.y_mean, y_std=m.y_std, intercept=m.intercept)
        g, inputs, outputs, names, model_state = regression_graph(schema, state, m.arrays, False)
        model_state.update(family=m.family, template=m.name, hyper=m.hyper, intercept=m.intercept, std_included=False)
        description = (f'{m.family} ({m.name}) de « {target} ». Sortie : {names["mean"]} (prédiction ponctuelle) ; '
                       'pas d’écart-type : ce modèle ne fournit pas d’incertitude.')
        points = len(m.arrays['x_train'])
    elif entry['type'] == 'numeric':
        kernel, arrays = regression_state(entry['model'])
        if 'cholesky' not in arrays:
            from bundle_io import regression_cholesky
            arrays = dict(arrays, cholesky=regression_cholesky(kernel, arrays['x_train']))
        with_std = len(arrays['x_train']) <= std_points()
        state = dict(kernel=kernel, y_mean=float(entry['model'].y_mean), y_std=float(entry['model'].y_std))
        g, inputs, outputs, names, model_state = regression_graph(schema, state, arrays, with_std)
        model_state['std_included'] = with_std
        description = ('Régression GP de « {t} ». Sorties : {m} (moyenne prédite){s}.').format(
            t=target, m=names['mean'], s=f', {names["std"]} (écart-type prédictif, bruit compris)' if with_std else
            ' ; écart-type non exporté (modèle trop grand : rouvrir le fichier dans l’application)')
        points = len(arrays['x_train'])
    else:
        binaries = entry['model'].binaries
        points = len(binaries[0]['x_train'])
        # Une matrice n × n par classe : même budget total que l'écart-type en régression.
        with_variance = len(binaries) * points ** 2 <= std_points() ** 2
        g, inputs, outputs, names, model_state = classification_graph(schema, entry['model'], with_variance)
        description = (f'Classification GP de « {target} ». Sorties : {names["probabilities"]} (probabilités, classes dans l’ordre de gp.classes), '
                       f'{names["label"]} (classe prédite).' + ('' if with_variance else
                       ' Modèle trop grand pour la correction de variance : probabilités au mode latent '
                       '(rouvrir le fichier dans l’application pour les probabilités complètes).'))
    model_state.update(schema=schema, outputs=names, points=points)
    graph = helper.make_graph(g.nodes, f'gp_{target}', inputs, outputs, g.initializers,
                              doc_string='Entrées : une par variable, tenseur [N, 1] (double ou chaîne pour une catégorie).')
    model = helper.make_model(graph, producer_name='processus-gaussiens', doc_string=description,
                              opset_imports=[helper.make_opsetid('', OPSET), helper.make_opsetid('ai.onnx.ml', ML_OPSET)])
    model.ir_version = IR_VERSION
    stored = split_result(result, target)
    dataset = job['dataset']
    ranges = {r['name']: r for r in result.get('input_ranges', [])}
    properties = {
        'gp.format': FORMAT, 'gp.version': str(VERSION), 'gp.target': target,
        'gp.task': 'regression' if entry['type'] == 'numeric' else 'classification',
        'gp.family': model_state.get('family', 'GP'),
        'gp.inputs': [dict(e, **{k: ranges[e['name']][k] for k in ('minimum', 'maximum') if k in ranges.get(e['name'], {})}) for e in schema],
        'gp.outputs': names,
        'gp.classes': model_state.get('classes'),
        'gp.model': model_state,
        'gp.study': dict(dataset=dict(id=job.get('library_dataset') or dataset.get('id'), filename=dataset.get('filename')),
                         options=dict(options, target=target, targets=[target],
                                      column_types={k: v for k, v in options.get('column_types', {}).items()
                                                    if k in result['features'] or k == target}),
                         result=stored),
        'gp.predictions_csv': split_predictions(job['csv'], result, target).decode('utf-8-sig'),
    }
    for key, value in properties.items():
        if value is not None:
            entry_prop = model.metadata_props.add()
            entry_prop.key, entry_prop.value = key, value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, allow_nan=False)
    onnx.checker.check_model(model)
    return model


def compress(raw):
    return zstandard.ZstdCompressor(level=10, threads=-1).compress(raw)


def decompress(raw):
    if not raw.startswith(ZSTD_MAGIC):
        return raw  # .onnx non compressé, accepté aussi
    reader = zstandard.ZstdDecompressor().stream_reader(io.BytesIO(raw))
    data = reader.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise ValueError('Modèle décompressé trop volumineux.')
    return data


# ------------------------------------------------------------------ ouverture
def _array(initializers, name, ndim):
    if name not in initializers:
        raise ValueError('Tableau manquant : ' + name)
    array = numpy_helper.to_array(initializers[name])
    if array.dtype != np.float64 or array.ndim != ndim or not np.isfinite(array).all():
        raise ValueError('Tableau numérique invalide : ' + name)
    return np.ascontiguousarray(array)


def open_onnx(raw):
    """(manifest, csv, ModelBundle) comme model_io.open_model, à partir d'un .onnx(.zst)."""
    from model_io import decode_kernel, SavedModel
    from typed_models import InputEncoder, GaussianClassifier, ModelBundle
    from bundle_io import regression_cholesky, classification_cholesky
    from fitting import MAX_POINTS
    from baselines import PointModel, hyper_from_json, NAMES as BASELINE_NAMES
    import point_classes
    try:
        model = onnx.load_model_from_string(decompress(raw))
        props = {p.key: p.value for p in model.metadata_props}
        if props.get('gp.format') != FORMAT or props.get('gp.version') != str(VERSION):
            raise ValueError('Ce fichier ONNX ne vient pas de cette application ou sa version n’est pas prise en charge.')
        state, study = json.loads(props['gp.model']), json.loads(props['gp.study'])
        target, schema = props['gp.target'], state['schema']
        initializers = {i.name: i for i in model.graph.initializer}
        names, encoded = [], []
        for entry in schema:
            if not isinstance(entry.get('name'), str) or not entry['name'] or entry.get('type') not in ('numeric', 'categorical'):
                raise ValueError('Schéma des entrées invalide.')
            names.append(entry['name'])
            if entry['type'] == 'categorical':
                cats = entry.get('categories')
                if not isinstance(cats, list) or not cats or any(not isinstance(c, str) or not c for c in cats) or len(set(cats)) != len(cats):
                    raise ValueError('Modalités des entrées invalides.')
                encoded.extend(entry['name'] + ' = ' + c for c in cats)
            else:
                encoded.append(entry['name'])
        if len(set(names)) != len(names) or not 1 <= len(encoded) <= 30000 or not isinstance(target, str) or target in names:
            raise ValueError('Variables du modèle invalides.')
        input_mean, input_scale = _array(initializers, PREFIX + 'input_mean', 1), _array(initializers, PREFIX + 'input_scale', 1)
        if input_mean.shape != (len(encoded),) or input_scale.shape != (len(encoded),) or (input_scale <= 0).any():
            raise ValueError('Standardisation des entrées invalide.')
        if state.get('type') == 'numeric':
            arrays = dict(input_mean=input_mean, input_scale=input_scale,
                          x_train=_array(initializers, PREFIX + 'x_train', 2), coefficients=_array(initializers, PREFIX + 'coefficients', 1))
            count, dim = arrays['x_train'].shape
            if dim != len(encoded) or not 1 <= count <= MAX_POINTS or arrays['coefficients'].shape != (count,):
                raise ValueError('Posterior de régression invalide.')
            y_mean, y_std = float(state['y_mean']), float(state['y_std'])
            if not np.isfinite([y_mean, y_std]).all() or y_std <= 0:
                raise ValueError('Normalisation de la sortie invalide.')
            kernel = decode_kernel(state['kernel'], dim)
            if state.get('family', 'GP') == 'GP':
                arrays['cholesky'] = regression_cholesky(kernel, arrays['x_train'])  # recalculée, jamais lue
                fitted = SavedModel(kernel, arrays, y_mean, y_std)
            elif state['family'] in ('KRR', 'SVR') and state.get('template') in BASELINE_NAMES:
                intercept = float(state.get('intercept', 0.))
                if not np.isfinite(intercept) or state['template'].startswith('SVR') != (state['family'] == 'SVR'):
                    raise ValueError('Modèle KRR/SVR invalide.')
                hyper_from_json(state['template'], state['hyper'], dim)  # contrôlés pour un ajout de résultats
                fitted = PointModel(state['template'], state['hyper'], kernel, arrays, intercept, y_mean, y_std)
                if state['family'] == 'SVR':
                    count = None  # vecteurs supports seulement : pas un point par observation
            else:
                raise ValueError('Famille de modèle inconnue.')
        elif state.get('type') == 'categorical' and state.get('family') in ('KRR', 'SVM'):
            classes = state.get('classes')
            if (not isinstance(classes, list) or len(classes) < 2 or len(set(classes)) != len(classes) or any(not isinstance(c, str) for c in classes)
                    or state.get('template') not in point_classes.NAMES or (state['template'] == point_classes.SVM_NAME) != (state['family'] == 'SVM')):
                raise ValueError('Modèle de classification KRR/SVM invalide.')
            arrays = dict(input_mean=input_mean, input_scale=input_scale,
                          x_train=_array(initializers, PREFIX + 'x_train', 2), coefficients=_array(initializers, PREFIX + 'coefficients', 2))
            intercept = _array(initializers, PREFIX + 'intercept', 1)
            count, dim = arrays['x_train'].shape
            if (dim != len(encoded) or not 1 <= count <= MAX_POINTS or arrays['coefficients'].shape != (count, len(classes))
                    or intercept.shape != (len(classes),) or not np.isfinite(intercept).all()):
                raise ValueError('Modèle de classification KRR/SVM invalide.')
            hyper = point_classes.hyper_from_json(state['template'], state['hyper'], dim)
            fitted = point_classes.PointClassifier(state['template'], state['hyper'], decode_kernel(state['kernel'], dim), arrays,
                                                   intercept, hyper['temperature'], classes)
            if state['family'] == 'SVM':
                count = None  # sous-échantillon possible : pas un point par observation
        elif state.get('type') == 'categorical':
            classes, binaries = state.get('classes'), state.get('binaries')
            if (not isinstance(classes, list) or len(classes) < 2 or len(set(classes)) != len(classes) or any(not isinstance(c, str) for c in classes)
                    or not isinstance(binaries, list) or len(binaries) != (1 if len(classes) == 2 else len(classes))):
                raise ValueError('Classes de sortie invalides.')
            fitted = GaussianClassifier(); fitted.classes = classes; fitted.binaries = []
            count = None
            for j, binary in enumerate(binaries):
                prefix = f'{PREFIX}binary{j}/'
                a = dict(x_train=_array(initializers, prefix + 'x_train', 2), coefficients=_array(initializers, prefix + 'coefficients', 1),
                         weights=_array(initializers, prefix + 'weights', 1))
                rows, dim = a['x_train'].shape
                if (dim != len(encoded) or not 1 <= rows <= MAX_POINTS or (count is not None and rows != count)
                        or a['coefficients'].shape != (rows,) or a['weights'].shape != (rows,) or (a['weights'] < 0).any()):
                    raise ValueError('Posterior de classification invalide.')
                count = rows
                kernel = decode_kernel(binary['kernel'], dim)
                a['cholesky'] = classification_cholesky(kernel, a['x_train'], a['weights'])
                fitted.binaries.append(dict(kernel=kernel, **a))
            fitted.scaler_x.mean_, fitted.scaler_x.scale_, fitted.scaler_x.n_features_in_ = input_mean, input_scale, len(encoded)
        else:
            raise ValueError('Type de sortie inconnu.')
        result = join_result(study['result'])
        options = study['options']
        data = result['data']
        train, test, added = data['train'], data['test'], data.get('added', [])
        length = len(data['x'])
        expected = length if result.get('fit_scope') == 'all' else len(train)
        if (result['features'] != names or options['features'] != names or options.get('targets') != [target]
                or result['target'] != target or not isinstance(added, list) or (count is not None and count != expected)
                or not len(train) < length <= MAX_POINTS or sorted(train + test + added) != list(range(length))
                or any(len(row) != len(names) for row in data['x']) or len(data['y_by_target'][target]) != length
                or result['column_types'].get(target) != state['type']):
            raise ValueError('Description de l’étude incohérente.')
        encoder = InputEncoder(schema); encoder.names = encoded
        bundle = ModelBundle(encoder, {target: dict(type=state['type'], model=fitted)})
        bundle.predict_all(np.array(data['x'], dtype=object)[train[:1]])  # contrôle numérique léger
        # Jeu de données reconstitué à partir des points du modèle (entrées et sortie utilisées).
        columns = names + [target]
        records = [list(row) + [y] for row, y in zip(data['x'], data['y_by_target'][target])]
        manifest = dict(dataset=dict(filename=study['dataset'].get('filename') or 'modele.csv', rows=length,
                                     source_id=study['dataset'].get('id'),
                                     columns=[dict(name=c) for c in columns], records=records),
                        options=options, result=result)
        return manifest, props.get('gp.predictions_csv', '').encode('utf-8-sig'), bundle
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError('Impossible d’ouvrir ce modèle ONNX : fichier invalide, incomplet ou incompatible.') from exc


# ------------------------------------------------ conversion de la bibliothèque
def convert_library(library, log=print):
    """Remplace les entrées .gpmodel de la bibliothèque par un .onnx.zst par sortie.

    Les originaux sont déplacés dans models/legacy/ (jamais effacés). Nom, origine et
    date sont conservés ; une entrée à plusieurs sorties devient une entrée par sortie.
    Renvoie {ancien identifiant: [nouveaux identifiants]} des entrées converties.
    """
    from library import model_summary
    from model_io import open_model
    from typed_models import ModelBundle
    converted = {}
    backup = library.root / 'models' / 'legacy'
    for meta in library.list()['models']:
        if meta.get('suffix', '.gpmodel') != '.gpmodel':
            continue
        try:
            _, path = library.model_file(meta['id'])
            with path.open('rb') as stream:
                manifest, csv, model = open_model(stream)
            if not isinstance(model, ModelBundle):
                log(f'Ignoré (ancien modèle v1, non exportable) : {meta.get("name")}')
                continue
            dataset = dict(manifest['dataset'], id=meta.get('dataset_id') or manifest['dataset'].get('id'))
            job = dict(model=model, csv=csv, dataset=dataset, options=manifest['options'], result=manifest['result'])
            ids = []
            for target, _, raw in output_files(job):
                new = library.save_model(raw, model_summary(target_job(job, target), meta.get('source') or 'Modèle'))
                if len(model.outputs) == 1:
                    new['name'] = meta.get('name') or new['name']  # nom choisi par l'utilisateur conservé
                new['created'] = meta.get('created', new['created'])
                library._write_meta('models', new)
                ids.append(new['id'])
        except Exception as exc:  # une entrée illisible n'arrête pas les autres
            log(f'Échec pour {meta.get("name")} : {exc}')
            continue
        backup.mkdir(exist_ok=True)
        with library.lock:
            for source in (path, library.root / 'models' / (meta['id'] + '.json')):
                os.replace(source, backup / source.name)
        converted[meta['id']] = ids
        log(f'Converti : {meta.get("name")} -> {len(ids)} fichier(s) ONNX')
    return converted
