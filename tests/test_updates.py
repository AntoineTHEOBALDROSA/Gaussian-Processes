import os, tempfile; os.environ.setdefault('GP_LIBRARY', tempfile.mkdtemp(prefix='gp-library-test-'))  # jamais la vraie bibliothèque
import io
import time
import unittest
import warnings
import numpy as np
import pandas as pd
from api import describe
from study import run_study
from updates import add_results
from model_io import save_model, open_model
from fitting import kernel_theta, warm_theta
from models import noyaux_candidats
from test_exports import new_client


def frame_for(x, seed=0):
    rng = np.random.RandomState(seed)
    return pd.DataFrame(dict(X=x, Matiere=np.resize(['acier', 'alu'], len(x)), Force=np.sin(x)+.01*rng.randn(len(x)),
                             Etat=np.where(x < 0, 'bas', 'haut'), Note=np.arange(len(x))))


class RefitAndUpdateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        warnings.simplefilter('ignore')
        cls.frame = frame_for(np.linspace(-3, 3, 40))
        cls.options = dict(features=['X', 'Matiere'], targets=['Force', 'Etat'], target='Force', quality='quick', device='cpu',
                           column_types={'Matiere': 'categorical', 'Etat': 'categorical'})
        cls.result, cls.csv, cls.model = run_study(cls.frame, cls.options, lambda *a: None)
        cls.job = dict(result=cls.result, csv=cls.csv, model=cls.model, options=cls.options,
                       dataset=describe(cls.frame, 'base.csv', 'fixture'))

    def test_delivered_model_uses_all_points_but_metrics_stay_on_held_out_test(self):
        r = self.result
        self.assertEqual(r['fit_scope'], 'all')
        self.assertEqual(r['model_count'], 40)
        for output in self.model.outputs.values():
            model = output['model']
            count = len(model.binaries[0]['x_train']) if output['type'] == 'categorical' else len(model.model.X_train_)
            self.assertEqual(count, 40)
        # The 80 % model produced the exported test predictions, never the delivered one.
        self.assertEqual(len(r['outputs'][0]['parity']['actual']), r['test_count'])
        self.assertLess(r['outputs'][0]['metrics']['rmse'], .2)

    def test_learning_curve_grows_to_the_training_size(self):
        for output in self.result['outputs']:
            points = output['learning_curve']['points']
            self.assertGreaterEqual(len(points), 3)
            self.assertEqual(points[-1]['n'], self.result['train_count'])
            self.assertEqual([p['n'] for p in points], sorted(p['n'] for p in points))
            self.assertTrue(all(np.isfinite(p['mean']) for p in points))

    def test_warm_start_reads_optimized_and_reopened_kernels(self):
        model = self.model.outputs['Force']['model']
        template = noyaux_candidats(3, False, (1e-2, 1e3))[self.result['outputs'][0]['kernel']]
        np.testing.assert_allclose(kernel_theta(template, model.model.kernel_), model.model.kernel_.theta)
        _, _, reopened = open_model(io.BytesIO(save_model(self.job)))
        np.testing.assert_allclose(warm_theta(template, reopened.outputs['Force']['model']), model.model.kernel_.theta, rtol=1e-10)

    def test_add_results_measures_error_before_and_refits_on_everything(self):
        new = frame_for(np.linspace(-2.95, 2.95, 7), seed=1)
        result, bundle, merged, update = add_results(self.job, self.frame, new, 'nouveaux.csv', lambda *a: None)
        self.assertEqual(update['rows'], 7)
        self.assertEqual(result['model_count'], 47)
        self.assertEqual(result['data']['added'], list(range(40, 47)))
        self.assertEqual(len(merged), 47)
        self.assertLess(update['metrics_before']['Force']['rmse'], .2)
        self.assertIn('accuracy', update['metrics_before']['Etat'])
        self.assertEqual(len(bundle.outputs['Force']['model'].model.X_train_), 47)
        self.assertEqual(result['outputs'][0]['learning_curve']['updates'][0]['n'], 40)
        # The original result is untouched.
        self.assertEqual(self.result['model_count'], 40)
        self.assertEqual(self.result['outputs'][0]['learning_curve']['updates'], [])
        # The updated model saves and reopens.
        job = dict(self.job, result=result, model=bundle)
        manifest, _, reopened = open_model(io.BytesIO(save_model(job)))
        self.assertEqual(manifest['result']['model_count'], 47)
        point = np.array([[0.5, 'alu']], dtype=object)
        np.testing.assert_allclose(reopened.predict_all(point)['Force']['mean'], bundle.predict_all(point)['Force']['mean'])

    def test_add_results_rejects_missing_columns(self):
        with self.assertRaisesRegex(ValueError, 'Colonnes absentes'):
            add_results(self.job, self.frame, pd.DataFrame(dict(X=[1.]), dtype=object), 'x.csv', lambda *a: None)

    def test_api_creates_a_new_model_version(self):
        client = new_client()
        upload = client.post('/api/upload', data={'file': (io.BytesIO(self.frame.to_csv(index=False).encode()), 'base.csv')}).get_json()
        options = dict(self.options, dataset_id=upload['id'])
        job = client.post('/api/analyze', json=options).get_json()['id']
        for _ in range(600):
            state = client.get('/api/jobs/'+job).get_json()
            if state['status'] != 'running':
                break
            time.sleep(.1)
        self.assertEqual(state['status'], 'done', state.get('error'))
        new = frame_for(np.array([-1.234, 2.345]), seed=2).to_csv(index=False).encode()
        response = client.post(f'/api/jobs/{job}/add-results', data={'file': (io.BytesIO(new), 'ajout.csv')})
        self.assertEqual(response.status_code, 202, response.get_json())
        update_id = response.get_json()['id']
        for _ in range(600):
            state = client.get(f'/api/jobs/{update_id}?details=1').get_json()
            if state['status'] != 'running':
                break
            time.sleep(.1)
        self.assertEqual(state['status'], 'done', state.get('error'))
        self.assertEqual(state['result']['model_count'], 42)
        self.assertEqual(state['dataset']['rows'], 42)
        self.assertEqual(state['update']['rows'], 2)
        prediction = client.post(f'/api/jobs/{update_id}/predict', json={'values': {'X': .3, 'Matiere': 'acier'}})
        self.assertEqual(prediction.status_code, 200, prediction.get_json())
        files = client.get(f'/api/jobs/{update_id}/models').get_json()['files']
        self.assertEqual([f['target'] for f in files], ['Force', 'Etat'])  # un fichier ONNX par sortie
        self.assertTrue(all(client.get(f['url']).status_code == 200 for f in files))


if __name__ == '__main__':
    unittest.main()
