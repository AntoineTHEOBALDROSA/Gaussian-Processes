import os, tempfile; os.environ.setdefault('GP_LIBRARY', tempfile.mkdtemp(prefix='gp-library-test-'))  # jamais la vraie bibliothèque
import io
import json
import unittest
import warnings
from unittest.mock import patch
import numpy as np
import pandas as pd
import onnx
import onnxruntime as ort
from onnx import helper
import onnx_io
from api import describe
from bundle_io import regression_state
from model_io import save_model
from models import GPRWrapper, noyaux_candidats
from study import run_study
from templates import GP_BASE
from test_library import client_for


def session(raw):
    return ort.InferenceSession(onnx_io.decompress(raw), providers=['CPUExecutionProvider'])


def feeds(points, schema):
    """Entrées ONNX : une colonne [N, 1] par variable, double ou chaîne."""
    return {e['name']: (points[:, [j]].astype(str) if e['type'] == 'categorical' else points[:, [j]].astype(float))
            for j, e in enumerate(schema)}


class OnnxExportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        warnings.simplefilter('ignore')
        rng = np.random.RandomState(3)
        x, z = np.linspace(-3, 3, 45), rng.uniform(0, 1, 45)
        cls.frame = pd.DataFrame(dict(X=x, Z=z, Matiere=np.resize(['acier', 'alu', 'bois'], 45),
                                      Force=np.sin(x) + z + .01 * rng.randn(45), Etat=np.where(x < 0, 'bas', 'haut'),
                                      Classe=np.resize(['a', 'b', 'c'], 45), Note=np.arange(45)))
        # Noyaux GP seulement : ces tests portent sur les graphes GP et l'ancien format .gpmodel.
        cls.options = dict(features=['X', 'Z', 'Matiere'], targets=['Force', 'Etat', 'Classe'], target='Force',
                           quality='quick', device='cpu', templates=list(GP_BASE),
                           column_types={'Matiere': 'categorical', 'Etat': 'categorical', 'Classe': 'categorical'})
        cls.result, cls.csv, cls.model = run_study(cls.frame, cls.options, lambda *a: None)
        cls.job = dict(result=cls.result, csv=cls.csv, model=cls.model, options=cls.options,
                       dataset=describe(cls.frame, 'essais.csv', 'fixture'))
        cls.files = onnx_io.output_files(cls.job)
        cls.points = np.array([[.3, .2, 'acier'], [-2.1, .9, 'alu'], [1.7, .5, 'bois'], [5., -1., 'acier']], dtype=object)

    def test_one_valid_compressed_file_per_output(self):
        self.assertEqual([(t, name) for t, name, _ in self.files],
                         [('Force', 'essais-Force.onnx.zst'), ('Etat', 'essais-Etat.onnx.zst'), ('Classe', 'essais-Classe.onnx.zst')])
        for target, _, raw in self.files:
            self.assertTrue(raw.startswith(onnx_io.ZSTD_MAGIC))
            model = onnx.load_model_from_string(onnx_io.decompress(raw))
            onnx.checker.check_model(model, full_check=True)
            props = {p.key: p.value for p in model.metadata_props}
            self.assertEqual((props['gp.format'], props['gp.target']), ('processus-gaussiens-onnx', target))
            inputs = json.loads(props['gp.inputs'])
            self.assertEqual([i['name'] for i in inputs], ['X', 'Z', 'Matiere'])
            self.assertEqual(inputs[2]['categories'], ['acier', 'alu', 'bois'])
            self.assertIn('minimum', inputs[0])
            # Le CSV de test ne garde que les colonnes de cette sortie.
            header = props['gp.predictions_csv'].splitlines()[0].split(';')
            self.assertTrue(any(c.startswith(target + ' ') for c in header))
            self.assertFalse(any(c.startswith(other + ' ') for other in ('Force', 'Etat', 'Classe') if other != target for c in header))

    def test_onnx_runtime_matches_the_application(self):
        expected = self.model.predict_all(self.points)
        for target, _, raw in self.files:
            with self.subTest(target=target):
                s = session(raw)
                out = dict(zip([o.name for o in s.get_outputs()], s.run(None, feeds(self.points, self.model.encoder.schema))))
                if target == 'Force':
                    np.testing.assert_allclose(out['mean'], expected[target]['mean'], rtol=1e-9, atol=1e-9)
                    np.testing.assert_allclose(out['std'], expected[target]['std'], rtol=1e-6, atol=1e-9)
                else:
                    np.testing.assert_allclose(out['probabilities'], expected[target]['probabilities'], atol=1e-9)
                    self.assertEqual(out['label'].tolist(), expected[target]['labels'].tolist())

    def test_unknown_category_gives_a_null_indicator_row(self):
        raw = self.files[0][2]
        points = np.array([[.3, .2, 'plastique']], dtype=object)
        out = session(raw).run(['mean'], feeds(points, self.model.encoder.schema))[0]
        expected = self.model.predict_all(points, allow_unknown=True)['Force']['mean']
        np.testing.assert_allclose(out, expected, rtol=1e-9, atol=1e-9)

    def test_reopening_restores_one_output_without_training(self):
        for target, _, raw in self.files:
            with self.subTest(target=target), \
                 patch('typed_models.GaussianClassifier.fit', side_effect=AssertionError('No fit')), \
                 patch('models.GPRWrapper.fit', side_effect=AssertionError('No fit')):
                manifest, csv, bundle = onnx_io.open_onnx(raw)
                self.assertEqual(list(bundle.outputs), [target])
                self.assertEqual(manifest['options']['targets'], [target])
                self.assertEqual([c['name'] for c in manifest['dataset']['columns']], ['X', 'Z', 'Matiere', target])
                original = next(o for o in self.result['outputs'] if o['target'] == target)
                reopened = manifest['result']['outputs'][0]
                self.assertEqual(reopened, original)
                before, after = self.model.predict_all(self.points)[target], bundle.predict_all(self.points)[target]
                for key in ('mean', 'std', 'probabilities'):
                    if key in before:
                        np.testing.assert_allclose(after[key], before[key], rtol=1e-9, atol=1e-10)
                self.assertTrue(csv.decode('utf-8-sig').startswith('ligne_donnees;'))

    def test_every_kernel_of_the_bank_matches_scikit_learn(self):
        rng = np.random.RandomState(0)
        X = rng.uniform(-2, 2, (30, 2)); y = np.sin(X[:, 0]) + X[:, 1] ** 2
        schema = [dict(name='a', type='numeric'), dict(name='b', type='numeric')]
        points = rng.uniform(-3, 3, (7, 2))
        kernels = noyaux_candidats(2, True)
        self.assertGreater(len(kernels), 6)
        for name, kernel in kernels.items():
            with self.subTest(kernel=name):
                model = GPRWrapper(kernel, 0).fit(X, y)
                fitted, arrays = regression_state(model)
                state = dict(kernel=fitted, y_mean=model.y_mean, y_std=model.y_std)
                g, inputs, outputs, names, _ = onnx_io.regression_graph(schema, state, arrays, True)
                graph = helper.make_graph(g.nodes, 'k', inputs, outputs, g.initializers)
                onnx_model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', onnx_io.OPSET), helper.make_opsetid('ai.onnx.ml', onnx_io.ML_OPSET)])
                onnx_model.ir_version = onnx_io.IR_VERSION
                mean, std = session(onnx_model.SerializeToString()).run(None, {'a': points[:, :1], 'b': points[:, 1:]})
                expected = model.predict(points, return_std=True)
                np.testing.assert_allclose(mean, expected[0], rtol=1e-8, atol=1e-8)
                np.testing.assert_allclose(std, expected[1], rtol=1e-5, atol=1e-6)  # L⁻¹ explicite : arrondi ~1e-7

    def test_large_models_skip_the_standard_deviation(self):
        with patch.dict(os.environ, GP_ONNX_STD_POINTS='10'):
            model = onnx_io.build_model(self.job, 'Force')
        self.assertEqual([o.name for o in model.graph.output], ['mean'])
        self.assertFalse(any(i.name.endswith('cholesky_inverse_t') for i in model.graph.initializer))
        self.assertFalse(json.loads({p.key: p.value for p in model.metadata_props}['gp.model'])['std_included'])
        # L'application rouvre quand même le modèle complet (écart-type recalculé).
        _, _, bundle = onnx_io.open_onnx(onnx_io.compress(model.SerializeToString()))
        np.testing.assert_allclose(bundle.predict_all(self.points)['Force']['std'], self.model.predict_all(self.points)['Force']['std'], rtol=1e-8)

    def test_large_classifiers_skip_the_variance_but_keep_binary_labels(self):
        with patch.dict(os.environ, GP_ONNX_STD_POINTS='10'):
            raw = onnx_io.compress(onnx_io.build_model(self.job, 'Etat').SerializeToString())
        s = session(raw)
        self.assertFalse(any(i.name.endswith('cholesky_inverse_t') for i in onnx.load_model_from_string(onnx_io.decompress(raw)).graph.initializer))
        probabilities, labels = s.run(None, feeds(self.points, self.model.encoder.schema))
        expected = self.model.predict_all(self.points)['Etat']
        self.assertEqual(labels.tolist(), expected['labels'].tolist())
        np.testing.assert_allclose(probabilities.sum(axis=1), 1)
        _, _, bundle = onnx_io.open_onnx(raw)  # l'application garde les probabilités complètes
        np.testing.assert_allclose(bundle.predict_all(self.points)['Etat']['probabilities'], expected['probabilities'], atol=1e-9)

    def test_feature_named_like_an_output_is_renamed(self):
        self.assertEqual(onnx_io.output_names([dict(name='mean', type='numeric')], ['mean', 'std']), {'mean': 'mean_output', 'std': 'std'})

    def test_legacy_multi_output_archive_is_split_in_the_library(self):
        client = client_for(tempfile.mkdtemp(prefix='gp-library-'))
        response = client.post('/api/models/open', data={'file': (io.BytesIO(save_model(self.job)), 'ancien.gpmodel')})
        self.assertEqual(response.status_code, 200, response.get_json())
        job = response.get_json()
        models = client.get('/api/library?job=' + job['id']).get_json()
        self.assertEqual(sorted(m['targets'][0] for m in models['models']), ['Classe', 'Etat', 'Force'])
        self.assertTrue(all(m['suffix'] == '.onnx.zst' for m in models['models']))
        self.assertEqual(sorted(models['active_models']), sorted(m['id'] for m in models['models']))
        # Chaque entrée se rouvre seule.
        one = next(m for m in models['models'] if m['targets'] == ['Etat'])
        opened = client.post(f"/api/library/models/{one['id']}/open").get_json()
        self.assertEqual(opened['result']['targets'], ['Etat'])
        prediction = client.post(f"/api/jobs/{opened['id']}/predict", json={'values': {'X': .1, 'Z': .5, 'Matiere': 'alu'}})
        self.assertEqual(prediction.status_code, 200, prediction.get_json())
        self.assertEqual(set(prediction.get_json()['outputs']), {'Etat'})


class LibraryConversionTests(unittest.TestCase):
    def test_gpmodel_entries_become_onnx_entries_and_originals_are_kept(self):
        from library import Library, model_summary
        job = OnnxExportTests  # étude à trois sorties déjà calculée
        if not hasattr(job, 'job'):
            job.setUpClass()
        root = tempfile.mkdtemp(prefix='gp-library-')
        library = Library(root)
        multi = library.save_model(save_model(job.job), model_summary(job.job, 'Analyse'), suffix='.gpmodel')
        single_job = dict(job.job, result=onnx_io.join_result(onnx_io.split_result(job.result, 'Force')))
        single_job['model'] = type(job.model)(job.model.encoder, {'Force': job.model.outputs['Force']})
        single_job['options'] = dict(job.options, targets=['Force'])
        single_job['dataset'] = dict(job.job['dataset'], filename='autre.csv')  # contenu distinct : pas de dédoublonnage
        single = library.save_model(save_model(single_job), model_summary(single_job, 'Fichier ouvert'), suffix='.gpmodel')
        library.rename('models', single['id'], 'Mon modèle')
        converted = onnx_io.convert_library(library, log=lambda *a: None)
        self.assertEqual({k: len(v) for k, v in converted.items()}, {multi['id']: 3, single['id']: 1})
        models = {m['id']: m for m in library.list()['models']}
        self.assertEqual(len(models), 4)
        self.assertTrue(all(m['suffix'] == '.onnx.zst' for m in models.values()))
        renamed = models[converted[single['id']][0]]
        self.assertEqual((renamed['name'], renamed['source'], renamed['created']), ('Mon modèle', 'Fichier ouvert', single['created']))
        self.assertEqual(sorted(models[i]['targets'][0] for i in converted[multi['id']]), ['Classe', 'Etat', 'Force'])
        legacy = sorted(p.name for p in (library.root / 'models' / 'legacy').iterdir())
        self.assertEqual(legacy, sorted(f'{i}{ext}' for i in (multi['id'], single['id']) for ext in ('.gpmodel', '.json')))
        # Les nouvelles entrées s'ouvrent et prédisent comme avant ; relancer ne fait rien.
        client = client_for(root)
        opened = client.post(f"/api/library/models/{converted[multi['id']][0]}/open")
        self.assertEqual(opened.status_code, 200, opened.get_json())
        self.assertEqual(onnx_io.convert_library(library, log=lambda *a: None), {})


if __name__ == '__main__':
    unittest.main()
