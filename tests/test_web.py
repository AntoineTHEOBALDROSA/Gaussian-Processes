import io
import re
import tempfile
import unittest
import numpy as np
import pandas as pd
from flask import Flask
from api import register_api
from web import register_ui


def error_of(response):
    found = re.search(r'id="error"[^>]*>([^<]*)', response.get_data(as_text=True))
    return found.group(1) if found else None


class WebInterfaceTests(unittest.TestCase):
    """Interface Datastar : chaque action renvoie #app rendu à partir de l'état gardé sur le serveur."""

    @classmethod
    def setUpClass(cls):
        app = Flask(__name__)
        app.config.update(TESTING=True, GP_LIBRARY=tempfile.mkdtemp(prefix='gp-web-'))
        register_ui(app, register_api(app))
        cls.app, cls.client = app, app.test_client()
        rng = np.random.default_rng(3)
        x, z = rng.uniform(-2, 2, 40), rng.choice(['a', 'b'], 40)
        frame = pd.DataFrame({'ID': range(40), 'X': x, 'Z': z, 'F': np.sin(x) + x * x + (z == 'a')})
        cls.csv = frame.to_csv(index=False).encode()
        cls.post('/ui/upload', data={'file': (io.BytesIO(cls.csv), 'essai.csv')}, content_type='multipart/form-data')
        for template in ('Matérn 5/2 (ARD)', 'RBF (ARD)'):  # deux modèles enregistrés : la comparaison est possible
            cls.post('/ui/step/2')
            cls.post('/ui/config', data={'quality': 'quick', 'templates': '1', 'template': [template]})
            started = cls.post('/ui/analyze')
            assert 'id="progress-view"' in started.get_data(as_text=True), error_of(started)
            events = b''.join(cls.client.get('/ui/progress').response).decode()
            assert events.rstrip().endswith('</div>') and 'id="results"' in events, events[-500:]

    def setUp(self):
        self.post('/ui/step/3')  # chaque test repart des résultats de l'analyse

    @classmethod
    def post(cls, path, **kwargs):
        return cls.client.post(path, **kwargs)

    def test_page_shows_results_after_analysis(self):
        page = self.client.get('/').get_data(as_text=True)
        self.assertIn('<script type="module" src="/static/vendor/datastar/datastar.js">', page)
        self.assertIn('id="results"', page)
        self.assertIn('data-figure=', page)

    def test_every_result_tab_renders(self):
        for tab in ('parity', 'learning', 'slices', 'data', 'matrix', 'distribution', 'kernels'):
            response = self.post('/ui/tab/' + tab)
            self.assertEqual(response.status_code, 200)
            self.assertIsNone(error_of(response), tab)
            self.assertIn(f'aria-labelledby="tab-{tab}"', response.get_data(as_text=True))
        self.post('/ui/tab/parity')

    def test_prediction_and_tolerance(self):
        self.post('/ui/step/5')
        self.post('/ui/tolerances', data={'tol-0': '0,5', 'mode-0': 'abs'})
        response = self.post('/ui/predict', data={'x-0': '0,3', 'x-1': 'a'})
        text = response.get_data(as_text=True)
        self.assertIn('class="prediction-item"', text)
        self.assertIn('value="0,5"', text)  # la saisie reste telle quelle
        self.assertIn('class="light light-', text)
        missing = self.post('/ui/predict', data={'x-0': 'abc', 'x-1': 'a'}).get_data(as_text=True)
        self.assertIn('Saisissez une valeur numérique pour X.', missing)

    def test_design_plan_and_download(self):
        self.post('/ui/step/4')
        self.post('/ui/planner', data={'mode': 'lhs'})  # changer d'objectif remet le nombre de points par défaut
        self.post('/ui/planner', data={'mode': 'lhs', 'count': '6', 'seed': '7', 'exclude': 'on', 'd1-c0': 'on', 'd1-c1': 'on',
                                       'd1-w0': '1', 'd1-w1': '1', 'd0-minimum': '-2', 'd0-maximum': '2', 'd0-distribution': 'uniform'})
        response = self.post('/ui/planner/generate')
        self.assertIsNone(error_of(response))
        self.assertEqual(response.get_data(as_text=True).count('<tr>'), 7)  # en-tête + 6 points
        plan = self.client.get('/ui/planner/plan.csv')
        self.assertEqual(plan.status_code, 200)
        self.assertEqual(len(plan.get_data(as_text=True).strip().splitlines()), 7)

    def test_fragments_for_table_and_matrix(self):
        client = self.app.test_client()  # autre navigateur : la session de l'analyse reste intacte
        client.post('/ui/library/datasets/' + self.dataset_id() + '/open')
        client.post('/ui/input-tab/table')
        dataset_page = client.get('/').get_data(as_text=True)
        self.assertNotIn('Plan d’expériences', dataset_page)  # le plan appartient au modèle
        self.assertNotIn('id="planner"', client.post('/ui/step/4').get_data(as_text=True))
        window = client.get('/ui/table?top=600').get_data(as_text=True)
        self.assertTrue(window.startswith('<tbody id="preview-body">'))
        self.assertIn('aria-rowindex="12"', window)
        client.post('/ui/input-tab/matrix')
        page = client.get('/').get_data(as_text=True)
        cell = re.search(r"@get\('(/ui/matrix/input/[^']+)'\)", page).group(1)
        self.assertIn('data-figure=', client.get(cell).get_data(as_text=True))

    def test_stored_results_and_comparison(self):
        client = self.app.test_client()
        client.post('/ui/library/datasets/' + self.dataset_id() + '/open')
        page = client.post('/ui/input-tab/results').get_data(as_text=True)
        self.assertIn('stored-target', page)
        if 'Comparer deux modèles' not in page:
            self.skipTest('un seul modèle enregistré pour ce fichier')
        opened = client.post('/ui/compare/open', json={'target': 'F'}).get_data(as_text=True)
        self.assertIn('id="compare-dialog"', opened)
        self.assertNotIn('id="compare-dialog"', client.post('/ui/compare/close').get_data(as_text=True))

    def test_associate_and_relaunch_model_on_other_dataset(self):
        client = self.app.test_client()
        rng = np.random.default_rng(8)
        x, z = rng.uniform(-2, 2, 30), rng.choice(['a', 'b'], 30)
        other = pd.DataFrame({'X': x, 'Z': z, 'F': np.cos(x) + (z == 'b')}).to_csv(index=False).encode()
        client.post('/ui/upload', data={'file': (io.BytesIO(other), 'autre.csv')}, content_type='multipart/form-data')
        page = client.post('/ui/input-tab/results').get_data(as_text=True)
        model_id = re.search(r'id="stored-other-(\w+)"', page).group(1)
        linked = client.post(f'/ui/library/models/{model_id}/link').get_data(as_text=True)
        self.assertIn('Associé · entraîné sur essai.csv', linked)
        self.assertNotIn(f'id="stored-other-{model_id}"', linked)
        unlinked = client.post(f'/ui/library/models/{model_id}/unlink').get_data(as_text=True)
        self.assertIn(f'id="stored-other-{model_id}"', unlinked)
        started = client.post(f'/ui/library/models/{model_id}/relaunch').get_data(as_text=True)
        self.assertIn('id="progress-view"', started, error_of(client.post('/ui/step/2')))
        events = b''.join(client.get('/ui/progress').response).decode()
        self.assertIn('id="results"', events)
        client.post('/ui/step/2')
        stored = client.post('/ui/input-tab/results').get_data(as_text=True)
        self.assertIn('Relance de « essai · F »', stored)  # nouveau modèle relié à l'original
        self.assertIn('Associé · entraîné sur essai.csv', stored)  # l'original est associé à ce fichier
        client.post('/ui/upload', data={'file': (io.BytesIO(b'X,F\n' + b'\n'.join(b'%d,%d' % (i, i) for i in range(12))), 'sans-z.csv')},
                    content_type='multipart/form-data')
        refused = client.post(f'/ui/library/models/{model_id}/relaunch')
        self.assertIn('absentes de ce fichier : Z', error_of(refused))

    def test_column_roles_are_saved_with_the_dataset(self):
        frame = pd.DataFrame({'A': range(12), 'B': [i % 3 for i in range(12)], 'C': range(12, 24), 'D': range(24, 36)})
        first = self.app.test_client()
        first.post('/ui/upload', data={'file': (io.BytesIO(frame.to_csv(index=False).encode()), 'roles.csv')}, content_type='multipart/form-data')
        first.post('/ui/config', data={'role-0': 'ignore', 'role-1': 'input', 'type-1': 'categorical', 'role-2': 'output', 'role-3': 'output'})
        dataset_id = re.search(r"/ui/library/datasets/(\w+)/open'\)\"><strong>roles</strong>", first.get('/').get_data(as_text=True)).group(1)
        meta = self.app.extensions['gp'].library.meta('datasets', dataset_id)
        self.assertEqual(meta['roles']['A'], {'role': 'ignore', 'type': 'numeric'})
        self.assertEqual(meta['roles']['B'], {'role': 'input', 'type': 'categorical'})
        second = self.app.test_client()  # autre navigateur, fichier relu depuis le disque
        page = second.post(f'/ui/library/datasets/{dataset_id}/open').get_data(as_text=True)
        roles = dict(re.findall(r'name="role-(\d)"[^>]*>.*?<option value="(\w+)" selected', page))
        self.assertEqual(roles, {'0': 'ignore', '1': 'input', '2': 'output', '3': 'output'})
        self.assertRegex(page, r'name="type-1"[^>]*>(?:(?!</select>).)*value="categorical" selected')
        second.post('/ui/config', data={'role-0': 'ignore', 'role-1': 'ignore', 'role-2': 'output', 'role-3': 'output'})  # changement enregistré aussi
        self.assertEqual(self.app.extensions['gp'].library.meta('datasets', dataset_id)['roles']['B']['role'], 'ignore')

    def test_existing_prediction_column_in_comparator(self):
        rng = np.random.default_rng(5)
        x = rng.uniform(-2, 2, 40)
        frame = pd.DataFrame({'X': x, 'F': np.sin(x), 'FAnalyt': np.sin(x) + .1})
        client = self.app.test_client()
        client.post('/ui/upload', data={'file': (io.BytesIO(frame.to_csv(index=False).encode()), 'analytique.csv')}, content_type='multipart/form-data')
        client.post('/ui/config', data={'role-0': 'input', 'role-1': 'output', 'role-2': 'ignore', 'quality': 'quick', 'templates': '1', 'template': ['RBF (ARD)']})
        client.post('/ui/analyze')
        b''.join(client.get('/ui/progress').response)
        client.post('/ui/step/2')
        page = client.post('/ui/config', data={'role-2': 'prediction', 'of-2': 'F'}).get_data(as_text=True)
        self.assertIn('class="workflow-nav', page)  # désigner une prédiction existante ne périme pas le modèle
        self.assertIn('aria-label="Sortie prédite par FAnalyt"', page)
        dataset_id = re.search(r"/ui/library/datasets/(\w+)/open'\)\"><strong>analytique</strong>", page).group(1)
        self.assertEqual(self.app.extensions['gp'].library.meta('datasets', dataset_id)['roles']['FAnalyt'],
                         {'role': 'prediction', 'type': 'numeric', 'of': 'F'})
        stored = client.post('/ui/input-tab/results').get_data(as_text=True)
        self.assertIn('ou un modèle et FAnalyt (prédiction déjà dans le fichier)', stored)
        dialog = client.post('/ui/compare/open', json={'target': 'F'}).get_data(as_text=True)
        self.assertIn('<option value="col:FAnalyt" selected>FAnalyt (fichier)</option>', dialog)
        self.assertIn('Test commun<span', dialog)
        self.assertRegex(dialog, r'Test commun<span[^>]*>[1-9]')  # les lignes de test du modèle
        self.assertIn('toutes comptent comme données non vues', dialog)
        reopened = self.app.test_client().post(f'/ui/library/datasets/{dataset_id}/open').get_data(as_text=True)
        self.assertRegex(reopened, r'name="role-2"[^>]*>(?:(?!</select>).)*value="prediction" selected')

    def test_excel_predictions(self):
        from openpyxl import Workbook, load_workbook
        book = Workbook()
        book.active.append(['X', 'Z'])
        for x, z in ((0.1, 'a'), (1.2, 'b'), (-0.7, 'a')):
            book.active.append([x, z])
        raw = io.BytesIO()
        book.save(raw)
        self.post('/ui/step/5')
        page = self.post('/ui/excel/upload', data={'file': (io.BytesIO(raw.getvalue()), 'points.xlsx')},
                         content_type='multipart/form-data').get_data(as_text=True)
        self.assertIn('id="excel-mapping-panel"', page)
        done = self.post('/ui/excel/predict', data={'in-X': '1', 'in-Z': '2', 'out-F': 'new', 'first': '2', 'last': '4'}).get_data(as_text=True)
        self.assertIn('3 cellule(s) de prédiction écrite(s)', done)
        link = re.search(r'href="(/ui/file/\w+)" download="points-predictions.xlsx"', done).group(1)
        sheet = load_workbook(io.BytesIO(self.client.get(link).data)).active
        self.assertEqual(sheet.cell(1, 3).value, 'F prédit')
        self.assertIsInstance(sheet.cell(2, 3).value, float)

    def test_welcome_screen_and_library_buttons(self):
        page = self.app.test_client().get('/').get_data(as_text=True)  # rien de sélectionné
        self.assertIn('id="welcome"', page)
        self.assertIn('id="dropzone"', page)
        self.assertNotIn('class="workflow-nav', page)
        self.assertEqual(page.count('class="library-add"'), 2)
        model = self.client.get('/').get_data(as_text=True)  # modèle sélectionné : ses vues, dont le plan
        for label in ('Résultats', 'Prédire', 'Plan d’expériences', 'Configuration'):
            self.assertIn(f'>{label}</button>', model)

    def test_errors_are_shown_in_page(self):
        response = self.post('/ui/upload', data={'file': (io.BytesIO(b'x'), 'notes.txt')}, content_type='multipart/form-data')
        self.assertEqual(response.status_code, 200)
        self.assertIn('Format non pris en charge', error_of(response))

    def dataset_id(self):
        page = self.client.get('/').get_data(as_text=True)  # le fichier de l'analyse, pas un autre de la bibliothèque
        return re.search(r'/ui/library/datasets/(\w+)/open\'\)"><strong>essai</strong>', page).group(1)


if __name__ == '__main__':
    unittest.main()
