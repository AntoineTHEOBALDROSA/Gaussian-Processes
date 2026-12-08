import io
import tempfile
import time
import unittest
import numpy as np
import pandas as pd
from tests.test_library import client_for


class ComparisonTests(unittest.TestCase):
    """Deux modèles de la bibliothèque comparés point par point sur leur jeu de données."""

    @classmethod
    def setUpClass(cls):
        cls.client = client_for(tempfile.mkdtemp(prefix='gp-compare-'))
        rng = np.random.RandomState(3)
        x = np.linspace(-2, 2, 30)
        cls.frame = pd.DataFrame({'X': x, 'Type': np.where(x > 0, 'b', 'a'), 'F': np.sin(x) + x * x + .01 * rng.randn(30),
                                  'Etat': np.where(x > 0, 'haut', 'bas')})
        raw = cls.frame.to_csv(index=False).encode()
        cls.dataset = cls.client.post('/api/upload', data={'file': (io.BytesIO(raw), 'essais.csv')}).get_json()
        cls.gp = cls.train(['RBF (ARD)'], ['F', 'Etat'])
        cls.krr = cls.train(['KRR (RBF ARD)'], ['F'])
        content = cls.client.get('/api/library').get_json()
        models = [m for m in content['models'] if m['dataset_ref'] == cls.dataset['id']]
        cls.gp_force = next(m['id'] for m in models if m['targets'] == ['F'] and m['outputs'][0]['family'] == 'GP')
        cls.gp_etat = next(m['id'] for m in models if m['targets'] == ['Etat'])
        cls.krr_force = next(m['id'] for m in models if m['outputs'][0]['family'] == 'KRR')

    @classmethod
    def train(cls, templates, targets):
        response = cls.client.post('/api/analyze', json=dict(dataset_id=cls.dataset['id'], targets=targets, features=['X', 'Type'],
                                                              templates=templates, quality='quick', device='cpu'))
        assert response.status_code == 202, response.get_json()
        job_id, deadline = response.get_json()['id'], time.monotonic() + 180
        while time.monotonic() < deadline:
            job = cls.client.get('/api/jobs/' + job_id).get_json()
            if job['status'] != 'running':
                break
            time.sleep(.1)
        assert job['status'] == 'done', job
        return job

    def compare(self, models, target='F'):
        return self.client.post(f'/api/library/datasets/{self.dataset["id"]}/compare', json=dict(models=models, target=target))

    def test_common_test_rows_use_the_saved_test_predictions(self):
        data = self.compare([self.gp_force, self.krr_force]).get_json()
        self.assertEqual((data['a'], data['b']), ('GP · RBF (ARD)', 'KRR (RBF ARD)'))
        test, full = data['tables']
        self.assertEqual(test['header'], ['Ligne', 'X', 'Type', 'F', 'GP · RBF (ARD)', 'KRR (RBF ARD)'])
        # Même fichier, mêmes entrées et sortie : même découpage, donc tout le test est commun.
        self.assertEqual(len(test['recs']), self.gp['result']['test_count'])
        self.assertEqual(data['notes'], [])
        parity = self.gp['result']['outputs'][0]['parity']
        by_actual = dict(zip(np.round(parity['actual'], 9), parity['predicted']))
        for rec in test['recs']:
            line, x, kind, y = rec[:4]
            self.assertAlmostEqual(y, self.frame['F'][line - 1], places=9)
            self.assertAlmostEqual(x, self.frame['X'][line - 1], places=9)
            self.assertEqual(kind, self.frame['Type'][line - 1])
            self.assertAlmostEqual(rec[4], by_actual[round(y, 9)], places=6)
        # Tout le jeu : modèles livrés, avec le rôle de chaque ligne.
        self.assertEqual(len(full['recs']), len(self.frame))
        self.assertEqual(full['header'][-1], 'Jeu de test')
        roles = [rec[-1] for rec in full['recs']]
        self.assertEqual(roles.count('Test des deux'), len(test['recs']))
        self.assertEqual(roles.count('Aucun'), len(self.frame) - len(test['recs']))
        rec = full['recs'][4]
        point = self.client.post(f'/api/jobs/{self.krr["id"]}/predict', json=dict(values={'X': rec[1], 'Type': rec[2]})).get_json()
        self.assertAlmostEqual(rec[5], point['mean'], places=6)

    def test_rejects_bad_requests(self):
        cases = [([self.gp_force, self.gp_force], 'deux modèles différents'),
                 ([self.gp_force], 'deux modèles'),
                 ([self.gp_etat, self.gp_force], 'ne prédit pas'),
                 ([self.gp_force, 'f' * 32], 'plus dans la bibliothèque')]
        for models, message in cases:
            response = self.compare(models)
            self.assertEqual(response.status_code, 400, models)
            self.assertIn(message, response.get_json()['error'])


if __name__ == '__main__':
    unittest.main()
