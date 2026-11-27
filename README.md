# TECD — standalone research implementation and pandas tutorial

This folder provides a reusable interface to the **original `tefs_local` implementation** supplied with the TECD experiments. The six Python files under `tefs_local/` are preserved byte-for-byte from the uploaded `tefs_local(9).zip`; no scoring formula, selection algorithm, or stopping rule has been modified. `tecd/api.py` is a convenience adapter for DataFrames, *not* a second scientific implementation.

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate    # macOS/Linux
pip install -e .
pip install -r requirements-notebook.txt
jupyter notebook notebooks/01_tecd_from_pandas.ipynb
```

From a Python session, with your observations sorted chronologically:

```python
import pandas as pd
from tecd import discover_target, discover_graph

df = pd.read_csv("my_data.csv")  # each numeric column is a process; each row is a time step
one = discover_target(df, target="Y", pipeline="GHM", lags=[1, 2, 3], k=5)
print(one.edges)

all_targets = discover_graph(df, pipeline="G", lags=[1, 2, 3], k=5)
print(all_targets.adjacency())  # rows = sources, columns = targets
```

## Which pipeline?

| Pipeline | Native `TEFSSelectionModes` configuration | What is selected |
|:--|:--|:--|
| G | `selection_mode='group', prescreen='none'` | Source processes (entire history blocks) |
| H | `selection_mode='hier', prescreen='none'` | Lag prefixes; also yields maximum retained lag |
| GH | `selection_mode='hier', prescreen='group'` | Source screening followed by hierarchical prefixes |
| M | `selection_mode='mixed', prescreen='none'` | Individual source–lag atoms |
| GM | `selection_mode='mixed', prescreen='group'` | Group screening followed by atom-wise selection |
| GHM | `selection_mode='mixed', prescreen='group_hier'` | Group + horizon + atom-wise selection |

There is no separate HM combination in these uploaded source files; this release **does not invent one**. The main `tefs_local` routines also include a forward feature-selection direction, but the notebook uses backward discovery consistent with TECD.

## Input conventions and interpretation

- The input must be a *wide* pandas DataFrame: one numeric scalar process per column, observations in **chronological order** and at a **fixed sampling interval**. The DataFrame index is not used to estimate time gaps. Supply a sorted, regular time series.
- Missing/infinite data are rejected. Impute or remove incomplete segments yourself; ordinary row deletion can destroy regular spacing. Avoid mixing trajectories unless you correctly use the original `cycle_len` option.
- Candidate *source* lags default to `[1, 2, 3]`; lag 0 is not supported by this strictly lagged interface. `target_lags=[1]` conditions on the target's previous value; it does **not** estimate self-edges.
- Grouped **G** returns source processes, not exact parent delays. The `selected_lag_dict` returned by the underlying grouped mode denotes the history block evaluated, not individual recovered causal lags. **H/GH** return contiguous prefixes and horizons. **M/GM/GHM** return individual lagged candidates (which may be non-contiguous); for GHM the `horizon` field gives the maximum lag among the final selected atoms.
- `standardize=True` (default) z-scores columns before passing them to the original nearest-neighbor estimator, which is sensitive to feature scale. Set `False` if your preprocessing is already specified.
- `k` controls neighbors, and `threshold=0.0` uses the *original cumulative-score cutoff*, **not** a calibrated independence-test significance level. Results can vary with sample length, lag window, k, variable scaling, and stochastic data.
- The graph is *directed* from `source` to `target`. `adjacency()` has **rows = source** and **columns = target**, with a zero diagonal because only cross-process links are produced.
- The algorithm estimates conditional dependencies that receive a causal interpretation under the assumptions in the paper; observational data alone do not establish causality without these assumptions.

## Files

```text
tefs_local/                   # Original algorithm and estimators (unchanged)
tecd/api.py                   # Thin pandas adapter for per-target and full-graph calls
notebooks/01_tecd_from_pandas.ipynb
examples/simple_dataframe.py
tests/test_pandas_api.py
requirements.txt
requirements-notebook.txt
pyproject.toml
SOURCE_COMPARISON.md
```

## Running the tests

```bash
python -m unittest discover -s tests -v
python examples/simple_dataframe.py
```

## Code ownership and licensing

The `tefs_local/` files were supplied by the researcher. Before public release, establish a license agreed upon by the rights holders and verify any borrowed upstream code and attribution requirements. No license is asserted by this package.
