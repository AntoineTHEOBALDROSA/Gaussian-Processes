import os, tempfile; os.environ.setdefault('GP_LIBRARY', tempfile.mkdtemp(prefix='gp-library-test-'))  # jamais la vraie bibliothèque
import io
import time
import unittest
import warnings
import numpy as np
import onnxruntime as ort
import onnx_io
from api import describe
from study import run_study
from updates import add_results
from templates import normalize_templates, default_templates
from test_updates import frame_for
from test_exports import new_client

POINTS = np.array([[.3, 'acier'], [-2.1, 'alu'], [2.6, 'alu']], dtype=object)


def study(templates, targets=('Force',)):
    frame = frame_for(np.linspace(-3, 3, 40))
    options = dict(features=['X', 'Matiere'], targets=list(targets), target=targets[0], quality='quick', device='cpu',
                   templates=list(templates), column_types={'Matiere': 'categorical', 'Etat': 'categorical'})
    result, csv, model = run_study(frame, options, lambda *a: None)
    return frame, options, dict(result=result, csv=csv, model=model, options=options, dataset=describe(frame, 'essai.csv', 'x'))


class TemplateSelectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        warnings.simplefilter('ignore')

    def test_validation_and_defaults(self):
        options = dict(kernel_search='extended')
        self.assertEqual(normalize_templates(options), default_templates('extended'))
        options = dict(templates=['SVR (RBF ARD)', 'Linéaire'])
        self.assertEqual(normalize_templates(options), ['Linéaire', 'SVR (RBF ARD)'])  # ordre du catalogue
        self.assertEqual(options['kernel_search'], 'extended')
        for bad in ([], ['Inconnu'], ['RBF (ARD)', 'RBF (ARD)'], 'RBF (ARD)'):
            with self.assertRaises(ValueError):
                normalize_templates(dict(templates=bad))
        with self.assertRaisesRegex(ValueError, 'au moins un noyau GP'):
            normalize_templates(dict(templates=['KRR (RBF ARD)'], targets=['Etat']), {'Etat': 'categorical'})

    def test_only_selected_templates_are_ranked(self):
        _, _, job = study(['Matérn 5/2 (ARD)', 'KRR (RBF ARD)'], ('Force', 'Etat'))
        force, etat = job['result']['outputs']
        self.assertEqual(sorted(r['name'] for r in force['ranking']), ['KRR (RBF ARD)', 'Matérn 5/2 (ARD)'])
        self.assertEqual([r['name'] for r in etat['ranking']], ['Matérn 5/2 (ARD)'])  # KRR : régression seulement
        self.assertEqual(force['kernel'], force['ranking'][0]['name'])  # meilleur score de validation livré
        self.assertEqual(job['result']['templates'], ['Matérn 5/2 (ARD)', 'KRR (RBF ARD)'])

    def test_krr_and_svr_winners_are_delivered_without_uncertainty(self):
        for name in ('KRR (RBF ARD)', 'KRR (Matérn 3/2 ARD)', 'SVR (RBF ARD)'):
            with self.subTest(template=name):
                frame, _, job = study([name])
                output, model = job['result']['outputs'][0], job['model']
                self.assertEqual((output['kernel'], output['family'], output['uncertainty']), (name, name.split()[0], False))
                self.assertIsNone(output['metrics']['coverage'])
                self.assertLess(output['metrics']['rmse'], .1)
                self.assertIsNone(output['parity']['std'])
                self.assertTrue(all(s['lower'] is None and s['upper'] is None for s in output['slices']))
                self.assertTrue(output['bound_diagnostics'] and output['optimized_kernel'].startswith(name))
                self.assertEqual(len(output['learning_curve']['points']), 5)
                header = job['csv'].decode('utf-8-sig').splitlines()[0].split(';')
                self.assertIn('Force prédit', header); self.assertNotIn('Force sigma', header)
                prediction = model.predict_all(POINTS)['Force']
                self.assertIsNone(prediction['std'])
                # ONNX autonome : moyenne seule, identique ; réouverture et ajout de résultats.
                (_, _, raw), = onnx_io.output_files(job)
                session = ort.InferenceSession(onnx_io.decompress(raw))
                self.assertEqual([o.name for o in session.get_outputs()], ['mean'])
                mean = session.run(None, {'X': POINTS[:, :1].astype(float), 'Matiere': POINTS[:, 1:].astype(str)})[0]
                np.testing.assert_allclose(mean, prediction['mean'], rtol=1e-9, atol=1e-9)
                manifest, _, reopened = onnx_io.open_onnx(raw)
                np.testing.assert_allclose(reopened.predict_all(POINTS)['Force']['mean'], prediction['mean'], rtol=1e-12)
                restored = dict(job, model=reopened, result=manifest['result'], options=manifest['options'])
                new = frame_for(np.array([-1.1, 2.2]), seed=3)[['X', 'Matiere', 'Force']]
                result, bundle, _, update = add_results(restored, frame[['X', 'Matiere', 'Force']], new, 'n.csv', lambda *a: None)
                self.assertEqual(result['model_count'], 42)
                self.assertIsNone(update['metrics_before']['Force']['coverage'])
                self.assertEqual(bundle.outputs['Force']['model'].name, name)

    def test_api_prediction_planner_and_report_without_uncertainty(self):
        client = new_client()
        frame = frame_for(np.linspace(-3, 3, 40))
        upload = client.post('/api/upload', data={'file': (io.BytesIO(frame.to_csv(index=False).encode()), 'base.csv')}).get_json()
        base = dict(dataset_id=upload['id'], features=['X', 'Matiere'], targets=['Force', 'Etat'], target='Force', quality='quick',
                    device='cpu', column_types={'Matiere': 'categorical', 'Etat': 'categorical'})
        refused = client.post('/api/analyze', json=dict(base, templates=['KRR (RBF ARD)']))
        self.assertEqual(refused.status_code, 400)
        self.assertIn('noyau GP', refused.get_json()['error'])
        job_id = client.post('/api/analyze', json=dict(base, templates=['RBF (ARD)', 'SVR (RBF ARD)'], targets=['Force'])).get_json()['id']
        for _ in range(600):
            job = client.get('/api/jobs/' + job_id).get_json()
            if job['status'] != 'running':
                break
            time.sleep(.1)
        self.assertEqual(job['status'], 'done', job.get('error'))
        self.assertEqual(job['options']['templates'], ['RBF (ARD)', 'SVR (RBF ARD)'])
        # Quel que soit le gagnant, la prédiction et le plan restent disponibles.
        prediction = client.post(f'/api/jobs/{job_id}/predict', json={'values': {'X': .3, 'Matiere': 'acier'}}).get_json()
        self.assertIn('mean', prediction['outputs']['Force'])
        pdf = client.get(f'/api/jobs/{job_id}/report.pdf')
        self.assertEqual(pdf.status_code, 200)


class PointModelServicesTests(unittest.TestCase):
    """Un modèle KRR livré dans l'API : prédiction sans intervalle, plan d'expériences, rapport."""
    @classmethod
    def setUpClass(cls):
        warnings.simplefilter('ignore')
        cls.client = new_client()
        frame = frame_for(np.linspace(-3, 3, 40))
        upload = cls.client.post('/api/upload', data={'file': (io.BytesIO(frame.to_csv(index=False).encode()), 'base.csv')}).get_json()
        options = dict(dataset_id=upload['id'], features=['X', 'Matiere'], targets=['Force'], target='Force', quality='quick',
                       device='cpu', templates=['KRR (RBF ARD)'], column_types={'Matiere': 'categorical'})
        cls.job = cls.client.post('/api/analyze', json=options).get_json()['id']
        for _ in range(600):
            state = cls.client.get('/api/jobs/' + cls.job).get_json()
            if state['status'] != 'running':
                break
            time.sleep(.1)
        assert state['status'] == 'done', state

    def test_prediction_has_no_interval(self):
        p = self.client.post(f'/api/jobs/{self.job}/predict', json={'values': {'X': .3, 'Matiere': 'acier'}}).get_json()
        self.assertTrue(np.isfinite(p['mean']))
        self.assertEqual((p['std'], p['lower'], p['upper']), (None, None, None))

    def test_report_and_planner(self):
        pdf = self.client.get(f'/api/jobs/{self.job}/report.pdf')
        self.assertEqual(pdf.status_code, 200)
        self.assertTrue(pdf.data.startswith(b'%PDF-'))
        domain = [dict(name='X', minimum=-3, maximum=3), dict(name='Matiere', categories=['acier', 'alu'])]
        response = self.client.post(f'/api/jobs/{self.job}/suggestions', json=dict(count=4, domain=domain, pool_size=256, seed=1))
        self.assertEqual(response.status_code, 200, response.get_json())
        rows = response.get_json()['rows']
        self.assertEqual(len(rows), 4)
        self.assertIsNone(rows[0]['predictions']['Force']['std'])


if __name__ == '__main__':
    unittest.main()
