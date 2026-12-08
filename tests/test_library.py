import io
import tempfile
import time
import unittest
import numpy as np
import pandas as pd
from flask import Flask
from api import register_api


def client_for(root):
    """Nouveau serveur (mémoire vide) sur un dossier de bibliothèque donné : simule un redémarrage."""
    app = Flask(__name__)
    app.config.update(TESTING=True, GP_LIBRARY=root)
    register_api(app)
    return app.test_client()


class LibraryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = tempfile.mkdtemp(prefix='gp-library-')
        cls.client = client_for(cls.root)
        x = np.linspace(-2, 2, 24)
        cls.csv = pd.DataFrame({'ID': range(24), 'X': x, 'F': np.sin(x) + x * x}).to_csv(index=False).encode()
        cls.dataset = cls.upload(cls.client).get_json()
        response = cls.client.post('/api/analyze', json=dict(dataset_id=cls.dataset['id'], targets=['F'], features=['X'],
                                                              quality='quick', device='cpu'))
        assert response.status_code == 202, response.get_json()
        job_id, deadline = response.get_json()['id'], time.monotonic() + 120
        while time.monotonic() < deadline:
            cls.job = cls.client.get('/api/jobs/' + job_id).get_json()
            if cls.job['status'] != 'running':
                break
            time.sleep(.1)
        assert cls.job['status'] == 'done', cls.job

    @classmethod
    def upload(cls, client, name='mesures.csv'):
        return client.post('/api/upload', data={'file': (io.BytesIO(cls.csv), name)})

    def listing(self, client=None, job=''):
        return (client or self.client).get('/api/library?job=' + job).get_json()

    def test_import_and_analysis_are_saved_automatically(self):
        content = self.listing(job=self.job['id'])
        self.assertIn(self.dataset['id'], [d['id'] for d in content['datasets']])
        self.assertEqual(len(self.job['library_ids']), 1)  # une seule sortie : une entrée
        model = next(m for m in content['models'] if m['id'] == self.job['library_ids'][0])
        self.assertEqual(content['active_models'], [model['id']])
        self.assertEqual((model['targets'], model['features'], model['source']), (['F'], ['X'], 'Analyse'))
        self.assertEqual(model['score']['label'], 'RMSE')
        self.assertAlmostEqual(model['score']['value'], self.job['result']['metrics']['rmse'])

    def test_same_file_is_not_duplicated(self):
        before = len(self.listing()['datasets'])
        again = self.upload(self.client, 'copie.csv').get_json()
        self.assertEqual(again['id'], self.dataset['id'])
        self.assertEqual(len(self.listing()['datasets']), before)

    def test_library_survives_a_restart(self):
        fresh = client_for(self.root)  # aucune donnée en mémoire
        self.assertEqual(fresh.get('/api/datasets/' + self.dataset['id']).status_code, 200)
        opened = fresh.post(f"/api/library/datasets/{self.dataset['id']}/open").get_json()
        self.assertEqual((opened['id'], opened['rows'], opened['features']), (self.dataset['id'], 24, ['X']))
        job = fresh.post(f"/api/library/models/{self.job['library_ids'][0]}/open").get_json()
        self.assertTrue(job['restored'])
        self.assertEqual(job['library_ids'], self.job['library_ids'])
        self.assertEqual(job['result']['metrics'], self.job['result']['metrics'])
        prediction = fresh.post(f"/api/jobs/{job['id']}/predict", json={'values': {'X': .5}})
        self.assertEqual(prediction.status_code, 200, prediction.get_json())
        # Une analyse peut repartir d'un jeu de données relu depuis le disque.
        response = fresh.post('/api/analyze', json=dict(dataset_id=self.dataset['id'], targets=['F'], features=['X'],
                                                        quality='quick', device='cpu'))
        self.assertEqual(response.status_code, 202, response.get_json())
        deadline = time.monotonic() + 120
        while fresh.get('/api/jobs/' + response.get_json()['id']).get_json()['status'] == 'running' and time.monotonic() < deadline:
            time.sleep(.1)
        model = fresh.get('/api/jobs/' + response.get_json()['id']).get_json()
        self.assertEqual(model['status'], 'done', model)
        self.assertTrue(model['library_ids'])

    def test_opening_an_onnx_file_adds_it_once(self):
        files = self.client.get(f"/api/jobs/{self.job['id']}/models").get_json()['files']
        archive = self.client.get(files[0]['url']).data
        other = client_for(tempfile.mkdtemp(prefix='gp-library-'))
        first = other.post('/api/models/open', data={'file': (io.BytesIO(archive), 'm.onnx.zst')}).get_json()
        second = other.post('/api/models/open', data={'file': (io.BytesIO(archive), 'm.onnx.zst')}).get_json()
        models = self.listing(other)['models']
        self.assertEqual(len(models), 1)
        self.assertEqual(first['library_ids'], second['library_ids'])
        self.assertEqual((models[0]['source'], models[0]['suffix']), ('Fichier ouvert', '.onnx.zst'))

    def test_models_are_linked_to_their_dataset_with_results(self):
        content = self.listing()
        dataset = next(d for d in content['datasets'] if d['id'] == self.dataset['id'])
        self.assertGreaterEqual(dataset['models'], 1)
        model = next(m for m in content['models'] if m['id'] == self.job['library_ids'][0])
        self.assertEqual(model['dataset_ref'], self.dataset['id'])
        output, = model['outputs']
        self.assertEqual((output['target'], output['type'], output['kernel']), ('F', 'numeric', self.job['result']['kernel']))
        self.assertAlmostEqual(output['metrics']['rmse'], self.job['result']['metrics']['rmse'])
        self.assertIsNotNone(output['cv'])
        self.assertEqual(model['test_count'], self.job['result']['test_count'])

    def wait(self, client, job_id):
        deadline = time.monotonic() + 120
        while time.monotonic() < deadline:
            job = client.get(f'/api/jobs/{job_id}?details=1').get_json()
            if job['status'] != 'running':
                return job
            time.sleep(.1)
        return job

    def test_add_results_and_reopened_files_stay_on_the_original_dataset(self):
        root = tempfile.mkdtemp(prefix='gp-library-')
        client = client_for(root)
        dataset = self.upload(client).get_json()['id']
        job = client.post('/api/analyze', json=dict(dataset_id=dataset, targets=['F'], features=['X'], quality='quick', device='cpu')).get_json()['id']
        self.assertEqual(self.wait(client, job)['status'], 'done')
        x = np.array([-1.234, 1.777])
        extra = pd.DataFrame({'ID': [90, 91], 'X': x, 'F': np.sin(x) + x * x}).to_csv(index=False).encode()
        update = client.post(f'/api/jobs/{job}/add-results', data={'file': (io.BytesIO(extra), 'ajout.csv')}).get_json()['id']
        updated = self.wait(client, update)
        self.assertEqual(updated['status'], 'done', updated.get('error'))
        content = self.listing(client)
        self.assertEqual(content['datasets'][0]['models'], 2)
        added = next(m for m in content['models'] if m['id'] == updated['library_ids'][0])
        self.assertEqual((added['dataset_ref'], added['source'], added['added']), (dataset, 'Ajout de résultats', 2))
        # Le fichier ONNX garde l'origine : rouvert dans une autre bibliothèque qui a le même fichier, il s'y rattache.
        files = client.get(f'/api/jobs/{update}/models').get_json()['files']
        raw = client.get(files[0]['url']).data
        other = client_for(tempfile.mkdtemp(prefix='gp-library-'))
        self.upload(other, 'autre-nom.csv')
        other.post('/api/models/open', data={'file': (io.BytesIO(raw), 'm.onnx.zst')})
        linked = self.listing(other)
        self.assertEqual(linked['models'][0]['dataset_ref'], dataset)
        self.assertEqual(linked['datasets'][0]['models'], 1)

    def test_old_entries_get_results_and_a_filename_link(self):
        from library import Library
        root = tempfile.mkdtemp(prefix='gp-library-')
        client = client_for(root)
        dataset = self.upload(client).get_json()['id']
        files = self.client.get(f"/api/jobs/{self.job['id']}/models").get_json()['files']
        raw = self.client.get(files[0]['url']).data
        # Entrée « ancienne » : ni résultats détaillés ni identifiant de jeu connu, même nom de fichier.
        Library(root).save_model(raw, dict(name='Ancien', source='Analyse', dataset='mesures.csv', dataset_id='0' * 24,
                                           targets=['F'], features=['X'], kernels=['RBF (ARD)'], score={}))
        model = self.listing(client)['models'][0]
        self.assertEqual(model['dataset_ref'], dataset)
        self.assertAlmostEqual(model['outputs'][0]['metrics']['rmse'], self.job['result']['metrics']['rmse'])
        self.assertIn('outputs', Library(root).meta('models', model['id']))  # relu une seule fois

    def test_rename_and_delete(self):
        root = tempfile.mkdtemp(prefix='gp-library-')
        client = client_for(root)
        item = self.upload(client).get_json()['id']
        renamed = client.patch('/api/library/datasets/' + item, json={'name': '  Essais février  '})
        self.assertEqual(renamed.get_json()['name'], 'Essais février')
        self.assertEqual(client.patch('/api/library/datasets/' + item, json={'name': ' '}).status_code, 400)
        self.assertEqual(client.delete('/api/library/datasets/' + item).status_code, 200)
        self.assertEqual(self.listing(client)['datasets'], [])
        self.assertEqual(client_for(root).post(f'/api/library/datasets/{item}/open').status_code, 400)

    def test_rejects_bad_identifiers_and_external_requests(self):
        for path in ('/api/library/models/../../api/open', '/api/library/models/abc/open', '/api/library/other/' + 'a' * 24 + '/open'):
            self.assertIn(self.client.post(path).status_code, (400, 404))
        self.assertEqual(self.client.delete('/api/library/secrets/' + 'a' * 24).status_code, 400)
        external = self.client.delete('/api/library/datasets/' + self.dataset['id'], headers={'Origin': 'https://example.org'})
        self.assertEqual(external.status_code, 403)
        self.assertIn(self.dataset['id'], [d['id'] for d in self.listing()['datasets']])


if __name__ == '__main__':
    unittest.main()
