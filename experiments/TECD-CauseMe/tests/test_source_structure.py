"""Quick source-level consistency checks; no CauseMe data required."""
import ast
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]

class RepositoryTests(unittest.TestCase):
    def test_all_python_sources_parse(self):
        for path in ROOT.rglob('*.py'):
            with self.subTest(path=path.relative_to(ROOT)):
                ast.parse(path.read_text(encoding='utf-8'), filename=str(path))

    def test_estimators_present(self):
        from tefs_local.selection_modes import TEFSSelectionModes
        self.assertTrue(TEFSSelectionModes)

    def test_runners_present(self):
        for name in ('run_tefs_causeme.py',
                     'run_tefs_causeme_parallel_paired_lags.py',
                     'make_tefs_corr_hybrids_causeme.py',
                     'run_simple_scores_causeme.py',
                     'baselines/run_var_causeme.py',
                     'baselines/run_correlation_causeme.py'):
            self.assertTrue((ROOT/name).is_file(), name)

if __name__ == '__main__':
    unittest.main()
