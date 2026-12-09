import os, tempfile; os.environ.setdefault('GP_LIBRARY', tempfile.mkdtemp(prefix='gp-library-test-'))  # jamais la vraie bibliothèque
import unittest
import warnings
import numpy as np
import pandas as pd
import onnxruntime as ort
from onnx import helper
import onnx_io
from bundle_io import regression_state
from model_io import encode_kernel, decode_kernel
from models import GPRWrapper, bound_diagnostics
from structure import parse, structure_name, expand, structure_kernel, allowed_bases, search, Projection
from study import run_study
from templates import STRUCTURE, normalize_templates
from web import kernel as display

NUMERIC = [dict(name='a', type='numeric'), dict(name='b', type='numeric')]


class GrammarTests(unittest.TestCase):
    def test_names_are_canonical_and_parse_back(self):
        terms = ((('PER', 0), ('SE', 0)), (('LIN', 1),))
        name = structure_name(terms)
        self.assertEqual(name, 'Structure : LIN(2) + PER(1) × SE(1)')
        self.assertEqual(structure_name(parse(name)), name)
        self.assertEqual(parse('Structure : SE(1) × PER(1) + LIN(2)'), parse(name))
        for bad in ('RBF (ARD)', 'Structure : FOO(1)', 'Structure : SE(0)'):
            with self.assertRaises(ValueError):
                parse(bad)

    def test_expansion_adds_multiplies_and_replaces(self):
        schema = NUMERIC + [dict(name='m', type='categorical', categories=['x', 'y'])]
        bases = allowed_bases(schema)
        self.assertEqual(bases[2], ('SE',))  # catégorie : SE seulement
        found = {structure_name(c) for c in expand(parse('Structure : SE(1)'), bases)}
        self.assertIn('Structure : LIN(2) + SE(1)', found)   # S + B
        self.assertIn('Structure : PER(1) × SE(1)', found)   # S × B
        self.assertIn('Structure : RQ(1)', found)            # B → B'
        self.assertNotIn('Structure : SE(1) × SE(1)', found)  # redondant
        self.assertNotIn('Structure : LIN(3)', found)         # pas de LIN sur une catégorie

    def test_search_recovers_an_additive_periodic_structure(self):
        rng = np.random.RandomState(0)
        X = rng.uniform(-3, 3, (150, 2))
        y = np.sin(2 * X[:, 0]) + .5 * X[:, 1] + .05 * rng.randn(150)
        X = (X - X.mean(0)) / X.std(0)
        name, steps = search(X, y, NUMERIC, False, None, 3, 1)
        terms = parse(name)
        self.assertIn((('LIN', 1),), terms)
        self.assertTrue(any(('PER', 0) in t for t in terms), name)
        self.assertEqual([s['depth'] for s in steps], list(range(1, len(steps) + 1)))
        self.assertTrue(all(a['bic'] > b['bic'] for a, b in zip(steps, steps[1:])))

    def test_structure_requires_cpu(self):
        with self.assertRaises(ValueError):
            normalize_templates(dict(templates=[STRUCTURE], device='cuda'))


class KernelTests(unittest.TestCase):
    def test_save_reopen_and_onnx_match_scikit_learn(self):
        warnings.simplefilter('ignore')
        rng = np.random.RandomState(1)
        schema = NUMERIC + [dict(name='m', type='categorical', categories=['x', 'y', 'z'])]
        X = np.column_stack([rng.uniform(-2, 2, (40, 2)), np.eye(3)[rng.randint(0, 3, 40)]])
        y = np.sin(3 * X[:, 0]) * X[:, 1] + X[:, 2]
        points = np.column_stack([rng.uniform(-3, 3, (6, 2)), np.eye(3)[[0, 1, 2, 0, 1, 2]]])
        feeds = {'a': points[:, :1], 'b': points[:, 1:2], 'm': np.array([['x'], ['y'], ['z'], ['x'], ['y'], ['z']])}
        for name in ('Structure : PER(1) × LIN(2) + SE(3)', 'Structure : RQ(1) + SE(1) × SE(2)', 'Structure : LIN(1) × LIN(1)'):
            with self.subTest(kernel=name):
                model = GPRWrapper(structure_kernel(name, schema), 0).fit(X, y)
                fitted = model.model.kernel_
                reopened = decode_kernel(encode_kernel(fitted), X.shape[1])
                np.testing.assert_allclose(reopened(points, X), fitted(points, X), rtol=1e-12)
                kernel_state, arrays = regression_state(model)
                g, inputs, outputs, _, _ = onnx_io.regression_graph(schema, dict(kernel=kernel_state, y_mean=model.y_mean, y_std=model.y_std), arrays, True)
                graph = helper.make_graph(g.nodes, 'k', inputs, outputs, g.initializers)
                onnx_model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', onnx_io.OPSET), helper.make_opsetid('ai.onnx.ml', onnx_io.ML_OPSET)])
                onnx_model.ir_version = onnx_io.IR_VERSION
                session = ort.InferenceSession(onnx_model.SerializeToString(), providers=['CPUExecutionProvider'])
                mean, std = session.run(None, feeds)
                expected = model.predict(points, return_std=True)
                np.testing.assert_allclose(mean, expected[0], rtol=1e-8, atol=1e-8)
                np.testing.assert_allclose(std, expected[1], rtol=1e-5, atol=1e-6)

    def test_parameters_are_labelled_by_input_and_shown_in_the_formula(self):
        schema = NUMERIC + [dict(name='Matière', type='categorical', categories=['x', 'y'])]
        kernel = structure_kernel('Structure : PER(1) × LIN(2) + SE(3)', schema)
        records = bound_diagnostics(kernel, ['a', 'b', 'Matière = x', 'Matière = y'])
        names = [r['name'] for r in records]
        self.assertIn('Période · a', names)
        self.assertIn('Longueur · Matière', names)
        result = dict(kernel='Structure : PER(1) × LIN(2) + SE(3)', type='numeric', input_schema=schema, bound_diagnostics=records)
        formula, definitions, parameters = display.kernel_math(result)
        self.assertIn(r'\mathrm{PER}', formula)
        self.assertEqual(len(definitions), 3)
        self.assertEqual([p['symbol'] for p in parameters][-1], r'\sigma_n^2')
        self.assertIn('PER(1) · a', ' '.join(p['name'] for p in parameters))
        self.assertIsInstance(kernel.k1.k1.k2, Projection)


class StudyTests(unittest.TestCase):
    def test_study_searches_one_structure_per_output(self):
        warnings.simplefilter('ignore')
        rng = np.random.RandomState(2)
        n = 90
        x, z = rng.uniform(-3, 3, n), rng.uniform(0, 1, n)
        frame = pd.DataFrame(dict(X=x, Z=z, Y=np.sin(x) + 2 * z + .05 * rng.randn(n), C=np.where(x < 0, 'bas', 'haut')))
        options = dict(features=['X', 'Z'], targets=['Y', 'C'], target='Y', quality='quick', device='cpu',
                       templates=[STRUCTURE], column_types={'C': 'categorical'})
        stages = []
        result, _, bundle = run_study(frame, options, lambda p, title, detail: stages.append(title))
        self.assertIn('Recherche de structure', stages)
        for output in result['outputs']:
            self.assertTrue(output['kernel'].startswith('Structure : '), output['kernel'])
            self.assertEqual(output['structure_search']['kernel'], output['kernel'])
            self.assertEqual([r['name'] for r in output['ranking']], [output['kernel']])
        self.assertIn('Z', {result['input_schema'][i]['name'] for t in parse(result['outputs'][0]['kernel']) for _, i in t})


if __name__ == '__main__':
    unittest.main()
