#!/usr/bin/env python3
"""
Run TEFS selection-mode variants on CauseMe-style zip experiments.

This runner mirrors the existing CauseMe runner structure, but swaps the base
TEFS estimator for TEFSSelectionModes so you can benchmark variable/group,
hierarchical lag, and mixed lag-selection strategies on CauseMe data.

Supported strategies
--------------------
- group               -> selection_mode='group', prescreen='none'
- hier                -> selection_mode='hier', prescreen='none'
- group_hier          -> selection_mode='hier', prescreen='group'
- mixed               -> selection_mode='mixed', prescreen='none'
- group_mixed         -> selection_mode='mixed', prescreen='group'
- group_hier_mixed    -> selection_mode='mixed', prescreen='group_hier'

Notes on CauseMe adaptation
---------------------------
- Each .txt file inside the zip is treated as one dataset repetition.
- For non-group strategies, selected lags are aggregated back to variable-level
  scores so the output remains a standard CauseMe N x N score matrix.
- Diagonal entries are autoregressive scores I(Y_t ; Y_past | selected causes).
- Off-diagonal entries are variable-level CMI scores based on the lags selected
  for that source variable.
"""

from __future__ import annotations

import argparse
import bz2
import json
import pickle
import sys
import time
import warnings
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
warnings.filterwarnings("ignore", category=UserWarning, module="scipy")
sys.path.insert(0, str(Path(__file__).resolve().parent))

from tefs_local.selection_modes import TEFSSelectionModes


STRATEGY_MAP = {
    "group": ("group", "none"),
    "hier": ("hier", "none"),
    "group_hier": ("hier", "group"),
    "mixed": ("mixed", "none"),
    "group_mixed": ("mixed", "group"),
    "group_hier_mixed": ("mixed", "group_hier"),
}


@dataclass
class ExperimentResult:
    zip_path: str
    strategy: str
    k: int
    threshold: float
    raw_df: pd.DataFrame
    summary_df: pd.DataFrame
    ar_df: pd.DataFrame
    scores: List[List[float]]
    pvalues: Optional[List[List[float]]] = None
    runtimes: Optional[Dict[str, float]] = None


def _configure_imports(tefs_src: str | None) -> None:
    if tefs_src:
        sys.path.insert(0, tefs_src)
    current_dir = str(Path(__file__).resolve().parent)
    if current_dir not in sys.path:
        sys.path.insert(0, current_dir)


def ensure_dir(path: str | Path) -> None:
    Path(path).mkdir(parents=True, exist_ok=True)


def parse_csv_list(text: str | None, cast=str) -> List:
    if text is None:
        return []
    return [cast(x.strip()) for x in text.split(",") if x.strip()]


def parse_optional_float(text: str | None) -> Optional[float]:
    if text is None or text == "":
        return None
    return float(text)


def parse_optional_int(text: str | None) -> Optional[int]:
    if text is None or text == "":
        return None
    return int(text)


def stem_without_zip(path: str | Path) -> str:
    name = Path(path).name
    return name[:-4] if name.endswith(".zip") else Path(path).stem


def flatten_row_major(matrix: np.ndarray) -> List[float]:
    return np.asarray(matrix, dtype=float).ravel(order="C").tolist()


def infer_column_names(first_n_vars: int, supplied: Sequence[str] | None) -> List[str]:
    if supplied:
        if len(supplied) != first_n_vars:
            raise ValueError(f"column_names length {len(supplied)} != number of vars {first_n_vars}")
        return list(supplied)
    return [f"X{i+1}" for i in range(first_n_vars)]


def lag_block(x: np.ndarray, lags: Sequence[int], align_to: Optional[int] = None) -> np.ndarray:
    x = np.asarray(x)
    if x.ndim == 1:
        x = x.reshape(-1, 1)
    m = max(lags) if align_to is None else int(align_to)
    return np.hstack([x[m - lag: x.shape[0] - lag] for lag in lags])


def random_shift(n: int, min_shift: int) -> int:
    if n <= 2 * min_shift:
        return max(1, min_shift)
    return int(np.random.randint(min_shift, n - min_shift))


def empirical_pvalue(obs: float, nulls: Sequence[float]) -> float:
    nulls = np.asarray(nulls, dtype=float)
    return float((1.0 + np.sum(nulls >= float(obs))) / (len(nulls) + 1.0))




def strategy_to_kwargs(strategy: str) -> Dict[str, str]:
    if strategy not in STRATEGY_MAP:
        raise ValueError(f"Unknown strategy '{strategy}'. Valid strategies: {sorted(STRATEGY_MAP)}")
    selection_mode, prescreen = STRATEGY_MAP[strategy]
    return {"selection_mode": selection_mode, "prescreen": prescreen}


def run_selection_mode(
    SelectionModes,
    targets_df: pd.DataFrame,
    features_df: pd.DataFrame,
    target_name: str,
    strategy: str,
    k: int,
    lag_features: Sequence[int],
    lag_target: Sequence[int],
    n_jobs: int,
    verbose: int,
    fit_threshold: float,
    prescreen_group_threshold: Optional[float],
    prescreen_group_n_features: Optional[int],
    prescreen_hier_threshold: Optional[float],
    prescreen_hier_n_features: Optional[int],
):
    feature_cols = [c for c in features_df.columns if c != target_name]
    X = features_df[feature_cols].to_numpy()
    y = targets_df[target_name].to_numpy()

    fs = SelectionModes(
        features=X,
        target=y,
        k=k,
        lag_features=list(lag_features),
        lag_target=list(lag_target),
        direction="backward",
        var_names=feature_cols,
        n_jobs=n_jobs,
        verbose=verbose,
        estimation_type="TE_knn",
        full_fit=False,
        thresh=fit_threshold,
        prescreen_group_threshold=prescreen_group_threshold,
        prescreen_group_n_features=prescreen_group_n_features,
        prescreen_hier_threshold=prescreen_hier_threshold,
        prescreen_hier_n_features=prescreen_hier_n_features,
        **strategy_to_kwargs(strategy),
    )
    fs.fit()
    return fs


def run_selection_mode_all_targets(
    SelectionModes,
    df: pd.DataFrame,
    strategy: str,
    max_lag: int,
    k: int,
    n_jobs: int,
    verbose: int,
    fit_threshold: float,
    prescreen_group_threshold: Optional[float],
    prescreen_group_n_features: Optional[int],
    prescreen_hier_threshold: Optional[float],
    prescreen_hier_n_features: Optional[int],
):
    lag_features = tuple(range(1, max_lag + 1))
    lag_target = tuple(range(1, max_lag + 1))

    fs_all_targets: Dict[str, object] = {}
    for target_name in df.columns:
        fs_all_targets[target_name] = run_selection_mode(
            SelectionModes=SelectionModes,
            targets_df=df,
            features_df=df,
            target_name=target_name,
            strategy=strategy,
            k=k,
            lag_features=lag_features,
            lag_target=lag_target,
            n_jobs=n_jobs,
            verbose=verbose,
            fit_threshold=fit_threshold,
            prescreen_group_threshold=prescreen_group_threshold,
            prescreen_group_n_features=prescreen_group_n_features,
            prescreen_hier_threshold=prescreen_hier_threshold,
            prescreen_hier_n_features=prescreen_hier_n_features,
        )
    return fs_all_targets


def fit_strategy_on_zip(
    SelectionModes,
    experiment_zip: str,
    strategy: str,
    max_lag: int,
    column_names: Sequence[str] | None,
    k: int,
    n_jobs: int,
    verbose: int,
    fit_threshold: float,
    prescreen_group_threshold: Optional[float],
    prescreen_group_n_features: Optional[int],
    prescreen_hier_threshold: Optional[float],
    prescreen_hier_n_features: Optional[int],
):
    all_fs: Dict[str, Dict[str, object]] = {}
    runtimes: Dict[str, float] = {}
    resolved_columns: Optional[List[str]] = list(column_names) if column_names else None

    with zipfile.ZipFile(experiment_zip, "r") as zip_ref:
        file_names = sorted(
            name for name in zip_ref.namelist() if name.endswith(".txt") and not name.endswith("/")
        )
        print(f"Found {len(file_names)} dataset files in {experiment_zip}")

        for idx, name in enumerate(file_names, start=1):
            data = np.loadtxt(zip_ref.open(name))
            if data.ndim == 1:
                data = data.reshape(-1, 1)

            n_samples, n_vars = data.shape
            if resolved_columns is None:
                resolved_columns = infer_column_names(n_vars, supplied=None)
            if len(resolved_columns) != n_vars:
                raise ValueError(
                    f"column_names length {len(resolved_columns)} != number of vars {n_vars} in dataset {name}"
                )

            df = pd.DataFrame(data, columns=resolved_columns)
            print(
                f"[{idx:03d}/{len(file_names)}] strategy={strategy} dataset={name} "
                f"shape={df.shape} k={k} fit_threshold={fit_threshold}"
            )

            start = time.time()
            all_fs[name] = run_selection_mode_all_targets(
                SelectionModes=SelectionModes,
                df=df,
                strategy=strategy,
                max_lag=max_lag,
                k=k,
                n_jobs=n_jobs,
                verbose=verbose,
                fit_threshold=fit_threshold,
                prescreen_group_threshold=prescreen_group_threshold,
                prescreen_group_n_features=prescreen_group_n_features,
                prescreen_hier_threshold=prescreen_hier_threshold,
                prescreen_hier_n_features=prescreen_hier_n_features,
            )
            runtimes[name] = time.time() - start

    if resolved_columns is None:
        raise ValueError(f"No .txt datasets found inside {experiment_zip}")
    return all_fs, runtimes, resolved_columns


def _selected_lag_dict(fs, threshold: float) -> Dict[str, List[int]]:
    summary = fs.get_selection_summary(threshold=threshold)
    return {k: sorted(set(v)) for k, v in summary.selected_lag_dict.items() if len(v) > 0}


def _build_conditioning_from_selected(fs, selected_lag_dict: Dict[str, List[int]], exclude_source: Optional[str] = None) -> np.ndarray:
    blocks = []
    for source, lags in selected_lag_dict.items():
        if source == exclude_source or len(lags) == 0:
            continue
        idx = fs.var_names.index(source)
        x = fs.features[:, idx: idx + 1]
        blocks.append(lag_block(x, lags, align_to=max(fs.lag_target)))
    if not blocks:
        return np.empty((len(fs.target) - max(fs.lag_target), 0))
    return np.hstack(blocks)


def compute_edge_score(fs, source: str, selected_lag_dict: Dict[str, List[int]]) -> float:
    from tefs_local.estimation import estimate_cmi

    lags = selected_lag_dict.get(source, [])
    if len(lags) == 0:
        return 0.0

    y = np.asarray(fs.target).reshape(-1, 1)
    y_now = y[max(fs.lag_target):]
    y_past = lag_block(y, fs.lag_target, align_to=max(fs.lag_target))

    source_idx = fs.var_names.index(source)
    x = fs.features[:, source_idx: source_idx + 1]
    x_past = lag_block(x, lags, align_to=max(fs.lag_target))

    cond_blocks = [y_past]
    other_sel = _build_conditioning_from_selected(fs, selected_lag_dict, exclude_source=source)
    if other_sel.shape[1] > 0:
        cond_blocks.append(other_sel)
    z = np.hstack(cond_blocks)
    return float(estimate_cmi(y_now, x_past, z, k=fs.k))


def compute_ar_score(fs, selected_lag_dict: Dict[str, List[int]]) -> float:
    from tefs_local.estimation import estimate_cmi, estimate_mi

    y = np.asarray(fs.target).reshape(-1, 1)
    y_now = y[max(fs.lag_target):]
    y_past = lag_block(y, fs.lag_target, align_to=max(fs.lag_target))

    z = _build_conditioning_from_selected(fs, selected_lag_dict, exclude_source=None)
    if z.shape[1] == 0:
        return float(estimate_mi(y_now, y_past, k=fs.k))
    return float(estimate_cmi(y_now, y_past, z, k=fs.k))


def summarize_models(
    all_fs: Dict[str, Dict[str, object]],
    threshold: float,
    max_lag: int,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    raw_rows = []
    ar_rows = []

    for file_name in sorted(all_fs.keys()):
        for target_name, fs in all_fs[file_name].items():
            selected_lag_dict = _selected_lag_dict(fs, threshold=threshold)
            for source_name in fs.var_names:
                lags = selected_lag_dict.get(source_name, [])
                n_lags = len(lags)
                raw_rows.append(
                    {
                        "file": file_name,
                        "source": source_name,
                        "target": target_name,
                        "selected": float(n_lags > 0),
                        "n_lags": n_lags,
                        "lag_fraction": float(n_lags / max_lag),
                        "selected_lags": ";".join(str(x) for x in lags),
                        "score": compute_edge_score(fs, source_name, selected_lag_dict) if n_lags > 0 else 0.0,
                    }
                )

            ar_rows.append(
                {
                    "file": file_name,
                    "target": target_name,
                    "n_selected_sources": int(sum(len(v) > 0 for v in selected_lag_dict.values())),
                    "selected_lag_dict": json.dumps(selected_lag_dict, sort_keys=True),
                    "ar_score": compute_ar_score(fs, selected_lag_dict),
                }
            )

    raw_df = pd.DataFrame(raw_rows)
    ar_df = pd.DataFrame(ar_rows)

    summary_df = (
        raw_df.groupby(["source", "target"], as_index=False)
        .apply(
            lambda g: pd.Series(
                {
                    "n_reps": len(g),
                    "selection_freq": g["selected"].mean(),
                    "avg_n_lags": g["n_lags"].mean(),
                    "avg_lag_fraction": g["lag_fraction"].mean(),
                    "avg_score_all": g["score"].mean(),
                    "avg_score_selected": g.loc[g["selected"] == 1, "score"].mean() if (g["selected"] == 1).any() else 0.0,
                    "n_selected": int(g["selected"].sum()),
                }
            )
        )
        .reset_index(drop=True)
    )
    return summary_df, raw_df, ar_df


def build_causeme_scores(
    raw_df: pd.DataFrame,
    ar_df: pd.DataFrame,
    var_order: Sequence[str],
    score_mode: str,
):
    n = len(var_order)
    var_to_idx = {v: i for i, v in enumerate(var_order)}
    dataset_names = sorted(raw_df["file"].unique())
    scores = []

    def transform_edge(row: pd.Series) -> float:
        if score_mode == "binary":
            return float(row["selected"])
        if score_mode == "n_lags":
            return float(row["n_lags"])
        if score_mode == "fraction_lags":
            return float(row["lag_fraction"])
        return float(row["score"])

    def transform_ar(row: pd.Series) -> float:
        if score_mode == "binary":
            return 1.0 if float(row["ar_score"]) > 0.0 else 0.0
        return float(row["ar_score"])

    for file_name in dataset_names:
        M = np.zeros((n, n), dtype=float)

        sub = raw_df[raw_df["file"] == file_name]
        for _, row in sub.iterrows():
            i = var_to_idx[row["source"]]
            j = var_to_idx[row["target"]]
            M[i, j] = transform_edge(row)

        ar_sub = ar_df[ar_df["file"] == file_name]
        for _, row in ar_sub.iterrows():
            j = var_to_idx[row["target"]]
            M[j, j] = transform_ar(row)

        scores.append(flatten_row_major(M))

    return scores


def compute_causeme_pvalues(
    all_fs: Dict[str, Dict[str, object]],
    raw_df: pd.DataFrame,
    ar_df: pd.DataFrame,
    var_order: Sequence[str],
    threshold: float,
    B: int,
    only_selected: bool,
    seed: Optional[int],
):
    from tefs_local.estimation import estimate_cmi, estimate_mi

    if seed is not None:
        np.random.seed(seed)

    n = len(var_order)
    var_to_idx = {v: i for i, v in enumerate(var_order)}
    dataset_names = sorted(raw_df["file"].unique())
    pvalues: List[List[float]] = []

    for file_name in dataset_names:
        print(f"      computing pvalues for dataset={file_name}")
        P = np.ones((n, n), dtype=float)

        for target in [v for v in var_order if v in all_fs[file_name]]:
            fs = all_fs[file_name][target]
            j = var_to_idx[target]
            selected_lag_dict = _selected_lag_dict(fs, threshold=threshold)

            y = np.asarray(fs.target).reshape(-1, 1)
            y_now = y[max(fs.lag_target):]
            y_past = lag_block(y, fs.lag_target, align_to=max(fs.lag_target))

            for source in fs.var_names:
                i = var_to_idx[source]
                row = raw_df[
                    (raw_df["file"] == file_name)
                    & (raw_df["source"] == source)
                    & (raw_df["target"] == target)
                ]
                obs = float(row["score"].iloc[0]) if len(row) else 0.0
                lags = selected_lag_dict.get(source, [])

                if len(lags) == 0:
                    P[i, j] = 1.0
                    continue
                if only_selected and obs <= threshold:
                    P[i, j] = 1.0
                    continue

                source_idx = fs.var_names.index(source)
                x = fs.features[:, source_idx: source_idx + 1]
                z_blocks = [y_past]
                z_other = _build_conditioning_from_selected(fs, selected_lag_dict, exclude_source=source)
                if z_other.shape[1] > 0:
                    z_blocks.append(z_other)
                Z = np.hstack(z_blocks)

                nulls = []
                for _ in range(B):
                    shift = random_shift(len(x), max(fs.lag_target) + 1)
                    x_null = np.roll(x, shift=shift, axis=0)
                    x_null_past = lag_block(x_null, lags, align_to=max(fs.lag_target))
                    nulls.append(float(estimate_cmi(y_now, x_null_past, Z, k=fs.k)))
                P[i, j] = empirical_pvalue(obs, nulls)

            ar_row = ar_df[(ar_df["file"] == file_name) & (ar_df["target"] == target)]
            obs_ar = float(ar_row["ar_score"].iloc[0]) if len(ar_row) else 0.0

            if only_selected and obs_ar <= threshold:
                P[j, j] = 1.0
                continue

            z = _build_conditioning_from_selected(fs, selected_lag_dict, exclude_source=None)
            nulls = []
            if z.shape[1] > 0:
                for _ in range(B):
                    shift = random_shift(len(y), max(fs.lag_target) + 1)
                    y_null = np.roll(y, shift=shift, axis=0)
                    y_null_past = lag_block(y_null, fs.lag_target, align_to=max(fs.lag_target))
                    nulls.append(float(estimate_cmi(y_now, y_null_past, z, k=fs.k)))
            else:
                for _ in range(B):
                    shift = random_shift(len(y), max(fs.lag_target) + 1)
                    y_null = np.roll(y, shift=shift, axis=0)
                    y_null_past = lag_block(y_null, fs.lag_target, align_to=max(fs.lag_target))
                    nulls.append(float(estimate_mi(y_now, y_null_past, k=fs.k)))
            P[j, j] = empirical_pvalue(obs_ar, nulls)

        pvalues.append(flatten_row_major(P))

    return pvalues


def save_tables(result: ExperimentResult, output_dir: str, prefix: str) -> None:
    result.raw_df.to_csv(Path(output_dir) / f"{prefix}_raw_df.csv", index=False)
    result.summary_df.to_csv(Path(output_dir) / f"{prefix}_summary_df.csv", index=False)
    result.ar_df.to_csv(Path(output_dir) / f"{prefix}_ar_df.csv", index=False)


def save_pickle(obj, path: str) -> None:
    with open(path, "wb") as f:
        pickle.dump(obj, f)


def save_causeme_submission(
    scores: List[List[float]],
    output_path: str,
    method_sha: str,
    model: str,
    experiment: str,
    parameter_values: str,
    pvalues: Optional[List[List[float]]] = None,
    runtimes: Sequence[float] | None = None,
):
    results = {
        "method_sha": method_sha,
        "parameter_values": parameter_values,
        "model": model,
        "experiment": experiment,
        "scores": np.asarray(scores).tolist(),
    }
    if pvalues is not None:
        results["pvalues"] = np.asarray(pvalues).tolist()
    if runtimes is not None:
        results["runtimes"] = np.asarray(runtimes).tolist()

    ensure_dir(Path(output_path).parent)
    with bz2.BZ2File(output_path, "w") as f:
        f.write(json.dumps(results).encode("utf-8"))


def build_prefix(zip_path: str, strategy: str, k: int, threshold: float, score_mode: str) -> str:
    return (
        f"{stem_without_zip(zip_path)}_{strategy}_k{k}_"
        f"thr{str(threshold).replace('.', 'p')}_{score_mode}"
    )


def build_result_from_all_fs(
    all_fs: Dict[str, Dict[str, object]],
    experiment_zip: str,
    strategy: str,
    column_names: Sequence[str],
    k: int,
    threshold: float,
    max_lag: int,
    score_mode: str,
    runtimes: Dict[str, float],
) -> ExperimentResult:
    summary_df, raw_df, ar_df = summarize_models(
        all_fs=all_fs,
        threshold=threshold,
        max_lag=max_lag,
    )
    scores = build_causeme_scores(
        raw_df=raw_df,
        ar_df=ar_df,
        var_order=column_names,
        score_mode=score_mode,
    )
    return ExperimentResult(
        zip_path=experiment_zip,
        strategy=strategy,
        k=k,
        threshold=threshold,
        raw_df=raw_df,
        summary_df=summary_df,
        ar_df=ar_df,
        scores=scores,
        runtimes=runtimes,
    )


def main():
    parser = argparse.ArgumentParser(
        description="Run TEFSSelectionModes CauseMe experiments over strategies, k values, and thresholds."
    )
    parser.add_argument("--zips", type=str, required=True, help="Comma-separated list of CauseMe experiment zip paths.")
    parser.add_argument(
        "--strategies",
        type=str,
        default="group,hier,group_hier,mixed,group_mixed,group_hier_mixed",
        help="Comma-separated list of strategies to run.",
    )
    parser.add_argument(
        "--k-values",
        type=str,
        default="5,10,-1",
        help="Comma-separated k values. Use -1 to let TEFSSelectionModes fall back to sqrt(n).",
    )
    parser.add_argument(
        "--thresholds",
        type=str,
        default="0.001",
        help="Comma-separated post-selection thresholds.",
    )
    parser.add_argument(
        "--column-names",
        type=str,
        default=None,
        help="Optional comma-separated variable names. If omitted, X1..Xd are inferred.",
    )
    parser.add_argument("--max-lag", type=int, default=5)
    parser.add_argument("--n-jobs", type=int, default=4)
    parser.add_argument("--verbose", type=int, default=0)
    parser.add_argument(
        "--score-mode",
        choices=["raw", "binary", "n_lags", "fraction_lags"],
        default="raw",
        help="How to convert selected lags into CauseMe edge scores.",
    )
    parser.add_argument(
        "--fit-threshold",
        type=float,
        default=0.0,
        help="Threshold used inside fit with full_fit=False. Threshold sweeps are applied afterward.",
    )
    parser.add_argument("--prescreen-group-threshold", type=str, default=None)
    parser.add_argument("--prescreen-group-n-features", type=str, default=None)
    parser.add_argument("--prescreen-hier-threshold", type=str, default=None)
    parser.add_argument("--prescreen-hier-n-features", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default="results_selection_modes")
    parser.add_argument("--write-causeme", action="store_true")
    parser.add_argument("--write-pvalues", action="store_true")
    parser.add_argument("--pvalue-b", type=int, default=100)
    parser.add_argument("--pvalue-seed", type=int, default=0)
    parser.add_argument(
        "--pvalue-all",
        action="store_true",
        help="If set, compute pvalues for every entry instead of only selected entries.",
    )
    parser.add_argument("--method-sha", type=str, default="")
    parser.add_argument("--model", type=str, default="linear-VAR")
    parser.add_argument("--save-pickle", action="store_true")
    args = parser.parse_args()

    _configure_imports(None)
    SelectionModes = TEFSSelectionModes

    zips = parse_csv_list(args.zips, str)
    strategies = parse_csv_list(args.strategies, str)
    k_values = parse_csv_list(args.k_values, int)
    thresholds = parse_csv_list(args.thresholds, float)
    column_names = parse_csv_list(args.column_names, str) if args.column_names else None

    prescreen_group_threshold = parse_optional_float(args.prescreen_group_threshold)
    prescreen_group_n_features = parse_optional_int(args.prescreen_group_n_features)
    prescreen_hier_threshold = parse_optional_float(args.prescreen_hier_threshold)
    prescreen_hier_n_features = parse_optional_int(args.prescreen_hier_n_features)

    ensure_dir(args.output_dir)

    manifest_rows = []
    for zip_path in zips:
        experiment_name = stem_without_zip(zip_path)

        for strategy in strategies:
            _ = strategy_to_kwargs(strategy)

            for k in k_values:
                print("=" * 100)
                print(
                    f"Fitting zip={zip_path} | strategy={strategy} | k={k} | "
                    f"fit_threshold={args.fit_threshold} | score_mode={args.score_mode}"
                )
                all_fs, runtimes, resolved_columns = fit_strategy_on_zip(
                    SelectionModes=SelectionModes,
                    experiment_zip=zip_path,
                    strategy=strategy,
                    max_lag=args.max_lag,
                    column_names=column_names,
                    k=k,
                    n_jobs=args.n_jobs,
                    verbose=args.verbose,
                    fit_threshold=args.fit_threshold,
                    prescreen_group_threshold=prescreen_group_threshold,
                    prescreen_group_n_features=prescreen_group_n_features,
                    prescreen_hier_threshold=prescreen_hier_threshold,
                    prescreen_hier_n_features=prescreen_hier_n_features,
                )

                for threshold in thresholds:
                    print("-" * 100)
                    print(
                        f"Post-processing zip={zip_path} | strategy={strategy} | k={k} | "
                        f"threshold={threshold} | score_mode={args.score_mode}"
                    )
                    result = build_result_from_all_fs(
                        all_fs=all_fs,
                        experiment_zip=zip_path,
                        strategy=strategy,
                        column_names=resolved_columns,
                        k=k,
                        threshold=threshold,
                        max_lag=args.max_lag,
                        score_mode=args.score_mode,
                        runtimes=runtimes,
                    )

                    prefix = build_prefix(zip_path, strategy, k, threshold, args.score_mode)
                    save_tables(result, args.output_dir, prefix)

                    if args.save_pickle:
                        save_pickle(result, str(Path(args.output_dir) / f"{prefix}.pkl"))

                    if args.write_causeme:
                        if not args.method_sha:
                            raise ValueError("--method-sha is required when --write-causeme is used")
                        pvalues = None
                        if args.write_pvalues:
                            print(
                                f"Computing pvalues zip={zip_path} | strategy={strategy} | "
                                f"k={k} | threshold={threshold} | B={args.pvalue_b}"
                            )
                            pvalues = compute_causeme_pvalues(
                                all_fs=all_fs,
                                raw_df=result.raw_df,
                                ar_df=result.ar_df,
                                var_order=resolved_columns,
                                threshold=threshold,
                                B=args.pvalue_b,
                                only_selected=not args.pvalue_all,
                                seed=args.pvalue_seed,
                            )

                        parameter_values = (
                            f"strategy={strategy},maxlags={args.max_lag},k={k},"
                            f"fit_threshold={args.fit_threshold},threshold={threshold},"
                            f"score_mode={args.score_mode}"
                        )
                        if prescreen_group_threshold is not None:
                            parameter_values += f",prescreen_group_threshold={prescreen_group_threshold}"
                        if prescreen_group_n_features is not None:
                            parameter_values += f",prescreen_group_n_features={prescreen_group_n_features}"
                        if prescreen_hier_threshold is not None:
                            parameter_values += f",prescreen_hier_threshold={prescreen_hier_threshold}"
                        if prescreen_hier_n_features is not None:
                            parameter_values += f",prescreen_hier_n_features={prescreen_hier_n_features}"
                        if args.write_pvalues:
                            parameter_values += f",pvalue_B={args.pvalue_b},pvalue_all={int(args.pvalue_all)}"

                        submission_path = str(Path(args.output_dir) / f"{prefix}.json.bz2")
                        save_causeme_submission(
                            scores=result.scores,
                            pvalues=pvalues,
                            output_path=submission_path,
                            method_sha=args.method_sha,
                            model=args.model,
                            experiment=experiment_name,
                            parameter_values=parameter_values,
                            runtimes=list(result.runtimes.values()) if result.runtimes is not None else None,
                        )

                    manifest_rows.append(
                        {
                            "zip_path": zip_path,
                            "experiment": experiment_name,
                            "strategy": strategy,
                            "k": k,
                            "fit_threshold": args.fit_threshold,
                            "threshold": threshold,
                            "score_mode": args.score_mode,
                            "n_datasets": len(result.scores),
                            "output_prefix": prefix,
                            "write_pvalues": int(args.write_pvalues),
                            "pvalue_b": args.pvalue_b if args.write_pvalues else 0,
                        }
                    )

    manifest_df = pd.DataFrame(manifest_rows)
    manifest_df.to_csv(Path(args.output_dir) / "manifest.csv", index=False)
    print("Done.")
    print(manifest_df)


if __name__ == "__main__":
    main()
