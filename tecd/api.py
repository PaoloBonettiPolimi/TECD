"""Small data-frame adapter; causal selection stays in tefs_local, unchanged.

This adapter calls the exact TEFSSelectionModes class supplied in the research
archive. It does not implement new estimators or change elimination decisions.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np
import pandas as pd

from tefs_local.selection_modes import SelectionSummary, TEFSSelectionModes


_PIPELINES: dict[str, tuple[str, str]] = {
    "G": ("group", "none"),
    "H": ("hier", "none"),
    "GH": ("hier", "group"),
    "M": ("mixed", "none"),
    "GM": ("mixed", "group"),
    "GHM": ("mixed", "group_hier"),
}


@dataclass
class TECDTargetResult:
    """Results of discovery for a single target and its other source columns."""

    target: str
    pipeline: str
    summary: SelectionSummary
    edges: pd.DataFrame
    model: TEFSSelectionModes

    @property
    def selected_sources(self) -> list[str]:
        return list(self.summary.selected_variables)

    @property
    def selected_lags(self) -> dict[str, list[int]]:
        """For G these are candidate lags, NOT discovered individual parent lags."""
        return dict(self.summary.selected_lag_dict)


@dataclass
class TECDGraphResult:
    """Results for all target columns of a multivariate series."""

    pipeline: str
    edges: pd.DataFrame
    by_target: dict[str, TECDTargetResult]
    columns: list[str]

    def adjacency(self) -> pd.DataFrame:
        """Binary process-level adjacency, rows=source, columns=target.

        Diagonal is 0 because the supplied selector estimates cross-process
        relationships. It conditions on self-history but does not score self-links.
        """
        matrix = pd.DataFrame(0, index=self.columns, columns=self.columns, dtype=int)
        for row in self.edges.itertuples(index=False):
            matrix.loc[row.source, row.target] = 1
        matrix.index.name = "source"
        matrix.columns.name = "target"
        return matrix


def _validate_frame(df: pd.DataFrame, lags: Sequence[int], target_lags: Sequence[int], k: int) -> pd.DataFrame:
    if not isinstance(df, pd.DataFrame):
        raise TypeError("data must be a pandas DataFrame with one column per process")
    if df.shape[1] < 2:
        raise ValueError("At least two process columns are needed to discover cross-process links")
    if df.columns.has_duplicates:
        raise ValueError("Column names must be unique")
    if not all(isinstance(x, str) and x and "@lag" not in x for x in df.columns):
        raise ValueError("Use nonempty string column names without the reserved text '@lag'")
    if any(not pd.api.types.is_numeric_dtype(t) for t in df.dtypes):
        raise TypeError("All selected process columns must be numeric")
    if not all(isinstance(v, (int, np.integer)) and v >= 1 for v in lags):
        raise ValueError("lags must be positive integers; lag zero is not causal in this interface")
    if not all(isinstance(v, (int, np.integer)) and v >= 1 for v in target_lags):
        raise ValueError("target_lags must contain only positive integers")
    if not lags or not target_lags or len(set(lags)) != len(lags) or len(set(target_lags)) != len(target_lags):
        raise ValueError("lags and target_lags must be nonempty and contain no duplicates")
    if not isinstance(k, int) or k < 1:
        raise ValueError("k must be a positive integer")
    if len(df) <= max(max(lags), max(target_lags)) + k + 2:
        raise ValueError("Not enough rows after lagging for the chosen k")
    values = df.to_numpy(dtype=float)
    if not np.all(np.isfinite(values)):
        raise ValueError("Missing or infinite data found. Handle these before using TECD")
    if df.index.has_duplicates:
        raise ValueError("Duplicate time index values: sort and consolidate observations first")
    return df


def _standardize_frame(df: pd.DataFrame) -> pd.DataFrame:
    mu = df.mean(axis=0)
    std = df.std(axis=0, ddof=0)
    if (std <= 0).any():
        raise ValueError("One or more series are constant and cannot be standardized")
    return (df - mu) / std


def _edges_from_summary(target: str, pipeline: str, summary: SelectionSummary) -> pd.DataFrame:
    out = []
    for source in summary.selected_variables:
        # Group mode selects a process history as a single block, not its lags.
        selected_lags = summary.selected_lag_dict[source] if pipeline != "G" else None
        out.append({
            "source": source,
            "target": target,
            "pipeline": pipeline,
            "lags": tuple(selected_lags) if selected_lags is not None else None,
            "horizon": max(selected_lags) if selected_lags and pipeline in ("H", "GH", "GHM") else None,
        })
    return pd.DataFrame(out, columns=["source", "target", "pipeline", "lags", "horizon"])


def discover_target(
    data: pd.DataFrame,
    target: str,
    *,
    pipeline: str = "GHM",
    lags: Sequence[int] = (1, 2, 3),
    target_lags: Sequence[int] = (1,),
    k: int = 5,
    threshold: float = 0.0,
    standardize: bool = True,
    n_jobs: int = 1,
    verbose: int = 0,
    cycle_len: Optional[int] = None,
) -> TECDTargetResult:
    """Estimate selected cross-process parents of `target` using original TECD.

    Parameters
    ----------
    data : pandas.DataFrame
        Rows are uniformly spaced observations in chronological order; columns
        are scalar processes. No missing values or instantaneous links.
    target : str
        Column of the process to explain. Excluded from candidate source columns.
    pipeline : {'G', 'H', 'GH', 'M', 'GM', 'GHM'}
        These six exact combinations are implemented by TEFSSelectionModes.
    lags : positive integers
        Candidate SOURCE lags, typically 1..L; H/GH/GHM require contiguous lags
        when interpreting the hierarchical result as a causal-memory horizon.
    target_lags : positive integers
        Target autoregressive history on which all selection scores condition.
    k : int
        Number of neighbors for the original nearest-neighbor estimator.
    threshold : float
        Existing selector's cumulative threshold, not a statistical p-value.
    standardize : bool
        Z-score each column before invoking the original scale-sensitive estimator.
    cycle_len : Optional[int]
        Forwarded unchanged to the original estimator for independent cycles.

    Notes
    -----
    The original algorithm uses `full_fit=True`, then obtains the selection
    with `get_selection_summary(threshold=threshold)`. For G, `selected_lags`
    names the candidate history block; it must not be interpreted as recovered
    lag-specific parents. Lag-specific graph outputs require M/GM/GHM.
    """
    lag_tuple = tuple(lags)
    self_lags = tuple(target_lags)
    data = _validate_frame(data, lag_tuple, self_lags, k)
    pipe = pipeline.upper()
    if pipe not in _PIPELINES:
        raise ValueError(f"Unsupported pipeline {pipeline!r}; choose {list(_PIPELINES)}")
    if target not in data.columns:
        raise KeyError(f"Target {target!r} is not a column in data")
    if pipe in {"H", "GH", "GHM"} and tuple(sorted(lag_tuple)) != tuple(range(1, max(lag_tuple) + 1)):
        raise ValueError("H, GH, and GHM need contiguous candidate source lags starting at 1")
    if not np.isfinite(float(threshold)):
        raise ValueError("threshold must be finite")
    if not isinstance(n_jobs, int) or n_jobs < 1:
        raise ValueError("n_jobs must be >=1")

    prepared = _standardize_frame(data) if standardize else data.copy()
    sources = [c for c in data.columns if c != target]
    selection_mode, prescreen = _PIPELINES[pipe]
    model = TEFSSelectionModes(
        features=prepared.loc[:, sources].to_numpy(dtype=float),
        target=prepared.loc[:, target].to_numpy(dtype=float).reshape(-1, 1),
        var_names=sources,
        lag_features=list(lag_tuple),
        lag_target=list(self_lags),
        direction="backward",
        k=k,
        n_jobs=n_jobs,
        cycle_len=cycle_len,
        full_fit=True,
        estimation_type="TE_knn",
        thresh=threshold,
        selection_mode=selection_mode,
        prescreen=prescreen,
        verbose=verbose,
    )
    model.fit()
    summary = model.get_selection_summary(threshold=threshold)
    return TECDTargetResult(
        target=target,
        pipeline=pipe,
        summary=summary,
        edges=_edges_from_summary(target, pipe, summary),
        model=model,
    )


def discover_graph(
    data: pd.DataFrame,
    *,
    pipeline: str = "GHM",
    lags: Sequence[int] = (1, 2, 3),
    target_lags: Sequence[int] = (1,),
    k: int = 5,
    threshold: float = 0.0,
    standardize: bool = True,
    n_jobs: int = 1,
    verbose: int = 0,
    cycle_len: Optional[int] = None,
) -> TECDGraphResult:
    """Apply original target-wise TECD to every column and combine directed links."""
    data = _validate_frame(data, tuple(lags), tuple(target_lags), k)
    selected = {}
    for target in data.columns:
        selected[target] = discover_target(
            data, target, pipeline=pipeline, lags=lags,
            target_lags=target_lags, k=k, threshold=threshold,
            standardize=standardize, n_jobs=n_jobs,
            verbose=verbose, cycle_len=cycle_len,
        )
    edges = pd.concat((r.edges for r in selected.values()), ignore_index=True)
    return TECDGraphResult(
        pipeline=pipeline.upper(), edges=edges, by_target=selected,
        columns=list(data.columns),
    )
