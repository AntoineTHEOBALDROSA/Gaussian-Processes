import os, tempfile; os.environ.setdefault('GP_LIBRARY', tempfile.mkdtemp(prefix='gp-library-test-'))  # jamais la vraie bibliothèque
import io
import unittest
import warnings
import zipfile
from unittest import mock
import numpy as np
import pandas as pd
import study
import updates
from api import describe, read_frame, MAX_ROWS
from model_io import save_model, open_model
from study import run_study
from updates import add_results


def frame_for(n, seed=0):
    rng = np.random.RandomState(seed)
    x = rng.uniform(-3, 3, (n, 2))
    return pd.DataFrame(dict(A=x[:, 0], B=x[:, 1], Force=np.sin(x[:, 0])+.3*x[:, 1]**2+.01*rng.randn(n),
                             Etat=np.where(x[:, 0]+x[:, 1] > 0, 'haut', 'bas')))


class LargeDatasetTests(unittest.TestCase):
    """Mode « gros jeu » simulé avec un petit seuil de sous-échantillonnage."""
    @classmethod
    def setUpClass(cls):
        warnings.simplefilter('ignore')
        cls.frame = frame_for(150)
        cls.options = dict(features=['A', 'B'], targets=['Force', 'Etat'], target='Force', quality='quick', device='cpu',
                           column_types={'Etat': 'categorical'})
        with mock.patch.object(study, 'SEARCH_POINTS', 60):
            cls.result, cls.csv, cls.model = run_study(cls.frame, cls.options, lambda *a: None)
        cls.job = dict(result=cls.result, csv=cls.csv, model=cls.model, options=cls.options,
                       dataset=describe(cls.frame, 'base.csv', 'fixture'))

    def test_search_uses_a_subsample_but_models_use_every_point(self):
        r = self.result
        self.assertTrue(55 <= r['search_count'] < r['train_count'])
        self.assertEqual(len(self.model.outputs['Force']['model'].model.X_train_), 150)
        self.assertEqual(len(self.model.outputs['Etat']['model'].binaries[0]['x_train']), 150)
        self.assertLess(r['outputs'][0]['metrics']['rmse'], .2)
        self.assertGreater(r['outputs'][1]['metrics']['accuracy'], 80)

    def test_archive_omits_cholesky_and_reopens_identically(self):
        data = save_model(self.job)
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            self.assertFalse(any('cholesky' in name for name in archive.namelist()))
        _, _, reopened = open_model(io.BytesIO(data))
        points = np.array([[.3, -1.2], [2.5, .4]], dtype=object)
        before, after = self.model.predict_all(points), reopened.predict_all(points)
        np.testing.assert_allclose(after['Force']['mean'], before['Force']['mean'], rtol=1e-8)
        np.testing.assert_allclose(after['Force']['std'], before['Force']['std'], rtol=1e-6, atol=1e-10)
        np.testing.assert_allclose(after['Etat']['probabilities'], before['Etat']['probabilities'], rtol=1e-6, atol=1e-10)

    def test_add_results_on_a_large_model(self):
        with mock.patch.object(updates, 'SEARCH_POINTS', 60):
            result, bundle, _, update = add_results(self.job, self.frame, frame_for(10, seed=3), 'ajout.csv', lambda *a: None)
        self.assertEqual(result['model_count'], 160)
        self.assertEqual(len(bundle.outputs['Force']['model'].model.X_train_), 160)
        self.assertLess(update['metrics_before']['Force']['rmse'], .2)

    def test_search_points_option_overrides_default(self):
        options = dict(self.options, targets=['Force'], target='Force', search_points=100)
        _, _, train, _, partitions, _ = study.prepare_study(frame_for(300), options)
        searched = len(np.unique(np.concatenate([np.concatenate(p) for p in partitions])))
        self.assertTrue(90 <= searched <= 100 < len(train))
        _, _, _, _, partitions, _ = study.prepare_study(frame_for(300), dict(options, search_points=None))
        self.assertEqual(len(np.unique(np.concatenate([np.concatenate(p) for p in partitions]))), len(train))
        for bad in (50, 10**6, 1500.5, True, '1000'):
            with self.assertRaisesRegex(ValueError, 'sous-échantillon'):
                study.prepare_study(frame_for(300), dict(options, search_points=bad))

    def test_files_above_three_thousand_rows_are_accepted(self):
        self.assertGreaterEqual(MAX_ROWS, 10000)
        content = frame_for(5000).to_csv(index=False).encode()
        self.assertEqual(len(read_frame(io.BytesIO(content), 'grand.csv')), 5000)
        with self.assertRaisesRegex(ValueError, 'lignes par fichier'):
            read_frame(io.BytesIO(frame_for(MAX_ROWS+1).to_csv(index=False).encode()), 'trop.csv')


if __name__ == '__main__':
    unittest.main()
