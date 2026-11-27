"""Lightweight offline checks; no benchmark download needed."""
import unittest
from pathlib import Path
import tempfile
import numpy as np
import xarray as xr

from run_tefs_causaldynamics_climate_condself import PIPELINES, parse_lag_set
from cd_experiment_runner_common import load_causaldynamics_netcdf


class PackageSmokeTest(unittest.TestCase):
    def test_pipeline_and_lag_parsing(self):
        self.assertEqual(PIPELINES["group_hier_mixed"], ("mixed", "group_hier"))
        self.assertEqual(parse_lag_set("3,1,2"), (1, 2, 3))
        self.assertEqual(parse_lag_set("1"), (1,))

    def test_netcdf_loader_orientations(self):
        rng = np.random.default_rng(19)
        ts = rng.normal(size=(60, 2, 3))
        adj = np.array([[1, 0, 1], [0, 1, 0], [0, 1, 1]], dtype=int)
        with tempfile.TemporaryDirectory() as td:
            f = Path(td) / "system.nc"
            xr.Dataset({
                "time_series": (("time", "trajectory", "variable"), ts),
                "adjacency_matrix_summary": (("target", "source"), adj),
            }).to_netcdf(f, engine="scipy")
            loaded, labels = load_causaldynamics_netcdf(f)
            self.assertEqual(loaded.shape, (2, 60, 3))
            np.testing.assert_array_equal(labels, adj)


if __name__ == "__main__":
    unittest.main()
