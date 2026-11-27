"""Simple regression test for the observed-mean-discharge direction filter."""
from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('post', ROOT / 'runners' / 'score_tecd_post.py')
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

def test_flow_mask():
    data = pd.DataFrame({'upstream': [1., 2., 3., 4.], 'midstream': [3., 4., 5., 6.], 'downstream': [6., 7., 8., 9.]})
    mask = mod.build_flow_mask(data)
    expected = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0]], dtype=float)
    np.testing.assert_array_equal(mask, expected)
    pred = np.ones((3, 3), dtype=float)
    np.testing.assert_array_equal(mod.mask_predictions([pred], [data])[0], expected)

if __name__ == '__main__':
    test_flow_mask()
    print('flow mask test passed')
