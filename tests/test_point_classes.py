import os, tempfile; os.environ.setdefault('GP_LIBRARY', tempfile.mkdtemp(prefix='gp-library-test-'))  # jamais la vraie bibliothèque
import unittest
import warnings
import numpy as np
import onnx
import onnxruntime as ort
import onnx_io
from point_classes import SVM_NAME, PointClassifier, SVMClassifier, softmax_probabilities
from updates import add_results
from web import kernel as display
from test_templates import study, POINTS
from test_updates import frame_for

FEEDS = {'X': POINTS[:, :1].astype(float), 'Matiere': POINTS[:, 1:].astype(str)}


class ClassificationBaselineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        warnings.simplefilter('ignore')

    def test_krr_and_svm_detect_the_mode_and_export(self):
        for template, name, family in (('KRR (RBF ARD)', 'KRR (RBF ARD)', 'KRR'), ('KRR (Matérn 3/2 ARD)', 'KRR (Matérn 3/2 ARD)', 'KRR'),
                                       ('SVR (RBF ARD)', SVM_NAME, 'SVM')):
            with self.subTest(template=template):
                frame, _, job = study([template], ('Etat',))
                output, model = job['result']['outputs'][0], job['model']
                self.assertEqual((output['kernel'], output['family'], output['uncertainty']), (name, family, False))
                self.assertEqual([r['name'] for r in output['ranking']], [name])
                self.assertEqual(output['score_name'], 'Log-loss')
                self.assertGreaterEqual(output['metrics']['accuracy'], 85)
                self.assertTrue(output['optimized_kernel'].startswith(name + ' (classification)'))
                self.assertIn('Température des probabilités', [d['name'] for d in output['bound_diagnostics']])
                self.assertEqual(output['baselines'][0]['name'], name)
                self.assertEqual(len(output['learning_curve']['points']), 5)
                delivered = model.outputs['Etat']['model']
                self.assertIsInstance(delivered, PointClassifier)
                prediction = model.predict_all(POINTS)['Etat']
                np.testing.assert_allclose(prediction['probabilities'].sum(1), 1)
                self.assertEqual(list(prediction['labels']), ['haut', 'bas', 'haut'])
                formula, definitions, parameters = display.kernel_math({**job['result'], **output})
                self.assertIn('P(c', formula)
                self.assertEqual(parameters[-1]['symbol'], 'T')
                # ONNX autonome : mêmes probabilités ; réouverture ; ajout de résultats.
                (_, _, raw), = onnx_io.output_files(job)
                onnx.checker.check_model(onnx.load_model_from_string(onnx_io.decompress(raw)), full_check=True)
                session = ort.InferenceSession(onnx_io.decompress(raw), providers=['CPUExecutionProvider'])
                probabilities, labels = session.run(None, FEEDS)
                np.testing.assert_allclose(probabilities, prediction['probabilities'], rtol=1e-9, atol=1e-12)
                self.assertEqual(list(labels), list(prediction['labels']))
                manifest, _, reopened = onnx_io.open_onnx(raw)
                np.testing.assert_allclose(reopened.predict_all(POINTS)['Etat']['probabilities'], prediction['probabilities'], rtol=1e-12)
                restored = dict(job, model=reopened, result=manifest['result'], options=manifest['options'])
                new = frame_for(np.array([-1.1, 2.2]), seed=3)[['X', 'Matiere', 'Etat']]
                result, bundle, _, _ = add_results(restored, frame[['X', 'Matiere', 'Etat']], new, 'n.csv', lambda *a: None)
                self.assertEqual(result['model_count'], 42)
                self.assertEqual(bundle.outputs['Etat']['model'].name, name)

    def test_mixed_study_ranks_gp_krr_and_svm_by_log_loss(self):
        _, _, job = study(['RBF (ARD)', 'KRR (RBF ARD)', 'SVR (RBF ARD)'], ('Force', 'Etat'))
        force, etat = job['result']['outputs']
        self.assertEqual(sorted(r['name'] for r in force['ranking']), ['KRR (RBF ARD)', 'RBF (ARD)', 'SVR (RBF ARD)'])
        self.assertEqual(sorted(r['name'] for r in etat['ranking']), ['KRR (RBF ARD)', 'RBF (ARD)', SVM_NAME])
        scores = [r['score'] for r in etat['ranking']]
        self.assertEqual(scores, sorted(scores))

    def test_binary_svm_scores_match_scikit_learn_sign(self):
        rng = np.random.RandomState(0)
        X = rng.uniform(-2, 2, (80, 2)); y = np.where(X[:, 0] + X[:, 1] > 0, 'p', 'n')
        model = SVMClassifier(np.ones(2), np.log(10)).fit(X, y, ['n', 'p'])
        labels = np.array(['n', 'p'])[softmax_probabilities(model.scores(X), 1.).argmax(1)]
        self.assertGreater(np.mean(labels == y), .95)


if __name__ == '__main__':
    unittest.main()
