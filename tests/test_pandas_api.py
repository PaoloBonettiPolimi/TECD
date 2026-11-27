import unittest

import numpy as np
import pandas as pd

from tecd import discover_target, discover_graph


def make_data(n=90):
    rng = np.random.default_rng(31)
    x = np.zeros(n)
    y = np.zeros(n)
    z = np.zeros(n)
    for t in range(2, n):
        x[t] = 0.5*x[t-1] + rng.normal()
        y[t] = 0.3*y[t-1] + 0.85*x[t-2] + rng.normal(scale=0.7)
        z[t] = 0.4*z[t-1] + rng.normal()
    return pd.DataFrame({'X': x, 'Y': y, 'Z': z})


class DataFrameAPITests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = make_data()

    def test_group_and_mixed(self):
        for pipeline in ('G', 'H', 'GH', 'M', 'GM', 'GHM'):
            with self.subTest(pipeline=pipeline):
                res = discover_target(self.df, 'Y', pipeline=pipeline,
                                      lags=[1, 2], k=2, verbose=0)
                self.assertEqual(res.pipeline, pipeline)
                self.assertEqual(res.target, 'Y')
                self.assertNotIn('Y', res.selected_sources)
                self.assertEqual(set(res.edges.columns),
                                 {'source', 'target', 'pipeline', 'lags', 'horizon'})
                self.assertTrue(set(res.selected_sources).issubset({'X', 'Z'}))
                if pipeline == 'G':
                    self.assertTrue(res.edges['lags'].isna().all())
                if pipeline in ('H', 'GH', 'GHM'):
                    for lags in res.selected_lags.values():
                        self.assertEqual(lags, list(range(1, max(lags) + 1))) if pipeline in ('H', 'GH') else None

    def test_graph_adjacency(self):
        res = discover_graph(self.df, pipeline='G', lags=[1], k=2)
        adjacency = res.adjacency()
        self.assertEqual(adjacency.shape, (3, 3))
        self.assertTrue((np.diag(adjacency.to_numpy()) == 0).all())
        for row in res.edges.itertuples(index=False):
            self.assertEqual(adjacency.loc[row.source, row.target], 1)

    def test_validation(self):
        with self.assertRaises(ValueError):
            discover_target(self.df.assign(BAD=np.nan), 'Y')
        with self.assertRaises(ValueError):
            discover_target(self.df, 'Y', pipeline='H', lags=[1, 3])
        with self.assertRaises(KeyError):
            discover_target(self.df, 'NOPE')
        with self.assertRaises(ValueError):
            discover_target(self.df, 'Y', lags=[0, 1])

if __name__ == '__main__':
    unittest.main()
