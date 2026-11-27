
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from itertools import product
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from omegaconf import OmegaConf


PIPELINES: Dict[str, Tuple[str, str]] = {
    "group": ("group", "none"),
    "hier": ("hier", "none"),
    "mixed": ("mixed", "none"),
    "group_hier": ("hier", "group"),
    "group_mixed": ("mixed", "group"),
    "group_hier_mixed": ("mixed", "group_hier"),
}


@dataclass
class MethodConfig:
    pipeline_id: str
    selection_mode: str
    prescreen: str
    max_lag: int
    k: int
    n_jobs: int
    direction: str
    estimation_type: str
    thresh: float
    full_fit: bool
    prescreen_group_threshold: Optional[float]
    prescreen_group_n_features: Optional[int]
    prescreen_hier_threshold: Optional[float]
    prescreen_hier_n_features: Optional[int]
    summary_agg: str
    keep_supports: bool


def _str2bool(v: str | bool) -> bool:
    if isinstance(v, bool):
        return v
    x = str(v).strip().lower()
    if x in {"1", "true", "t", "yes", "y"}:
        return True
    if x in {"0", "false", "f", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError(f"Cannot parse boolean value from {v!r}")


def _dataset_name_from_label_path(label_path: str | Path) -> str:
    p = Path(label_path)
    if p.parent.name:
        return p.parent.name
    return p.stem


def _resolve_k(k: int, n_time: int) -> int:
    return int(math.sqrt(n_time)) if k is None or k <= 0 else int(k)


def _build_loader_cfg(args: argparse.Namespace, resolution: str) -> OmegaConf:
    return OmegaConf.create(
        {
            "label_path": str(args.label_path),
            "data_path": str(args.data_path),
            "save_path": str(args.save_path),
            "save_full_out": True,
            "remove_diagonal": True,
            "restrict_to": -1,
            "dt_preprocess": True,
            "data_preprocess": {
                "resolution": resolution,
                "interpolate": args.interpolate,
                "subset_month": False,
                "subset_year": False,
                "subsample": args.subsample,
                "normalize": args.normalize,
                "remove_trailing_nans_early": False,
            },
        }
    )


def _ensure_tefs_import(tefs_root: Optional[str]) -> None:
    if tefs_root is not None:
        tr = str(Path(tefs_root).expanduser().resolve())
        if tr not in sys.path:
            sys.path.insert(0, tr)


def _import_causalrivers_tools():
    from tools.tools import load_joint_samples, standard_preprocessing
    from tools.scoring_tools import score

    return load_joint_samples, standard_preprocessing, score


def _import_tefs_selection_modes():
    from tefs_local.selection_modes import TEFSSelectionModes

    return TEFSSelectionModes


def _import_tefs_estimators():
    from tefs_local.estimation import (
        estimate_conditional_transfer_entropy,
        estimate_conditional_mutual_information_for_TEFS,
    )

    return estimate_conditional_transfer_entropy, estimate_conditional_mutual_information_for_TEFS


def _max_nonnegative_update(dst: Dict[str, float], key: str, value: float) -> None:
    if key not in dst or value > dst[key]:
        dst[key] = max(0.0, float(value))


def _extract_group_scores(model) -> Dict[str, float]:
    scores: Dict[str, float] = {}
    if getattr(model, "group_model_", None) is None:
        return scores

    raw_result = model.group_model_.get_result()
    var_names = list(model.var_names)
    for iteration in raw_result:
        feature_scores = iteration.get("feature_scores", {})
        for raw_key, raw_val in feature_scores.items():
            if isinstance(raw_key, (int, np.integer)):
                var = var_names[int(raw_key)]
            else:
                var = str(raw_key)
            _max_nonnegative_update(scores, var, raw_val)
    return scores


def _extract_atom_scores(model) -> Dict[str, float]:
    scores: Dict[str, float] = {}
    for iteration in getattr(model, "result_", []) or []:
        feature_scores = iteration.get("feature_scores", {})
        for atom_name, raw_val in feature_scores.items():
            _max_nonnegative_update(scores, str(atom_name), raw_val)
    return scores


def _aggregate_atom_to_var(atom_scores: Dict[str, float], agg: str) -> Dict[str, float]:
    bucket: Dict[str, List[float]] = {}
    for atom_name, value in atom_scores.items():
        var = atom_name.split("@lag", 1)[0]
        bucket.setdefault(var, []).append(float(value))

    out: Dict[str, float] = {}
    for var, values in bucket.items():
        arr = np.asarray(values, dtype=float)
        if agg == "mean":
            out[var] = float(np.nanmean(arr))
        else:
            out[var] = float(np.nanmax(arr))
    return out


def _support_summary(model, method_cfg: MethodConfig):
    if not method_cfg.keep_supports:
        return None
    try:
        return model.get_selection_summary(use_early_stop=True)
    except Exception:
        return None


def _make_lagged_column(x: np.ndarray, lag: int) -> np.ndarray:
    x = np.asarray(x).reshape(-1)
    out = np.full(x.shape[0], np.nan, dtype=float)
    if lag == 0:
        out[:] = x.astype(float)
    else:
        out[lag:] = x[:-lag].astype(float)
    return out.reshape(-1, 1)


def _build_variable_block(
    features_df: pd.DataFrame,
    selected_lag_dict: Dict[str, List[int]],
    variable_names: List[str],
) -> np.ndarray:
    cols: List[np.ndarray] = []
    for var in variable_names:
        lags = sorted(selected_lag_dict.get(var, []))
        if var not in features_df.columns or len(lags) == 0:
            continue
        for lag in lags:
            cols.append(_make_lagged_column(features_df[var].values, int(lag)))
    if not cols:
        return np.empty((len(features_df), 0))
    return np.hstack(cols)


def _estimate_score_from_blocks(
    x_block: np.ndarray,
    target: np.ndarray,
    z_block: np.ndarray,
    method_cfg: MethodConfig,
    k: int,
) -> float:
    estimate_conditional_transfer_entropy, estimate_conditional_mutual_information_for_TEFS = _import_tefs_estimators()

    if x_block.size == 0:
        return 0.0
    if z_block.size == 0:
        z_block = np.empty((x_block.shape[0], 0))

    if method_cfg.estimation_type == "TE_knn":
        score = estimate_conditional_transfer_entropy(
            X=x_block,
            Y=target,
            Z=z_block,
            k=k,
            cycle_len=None,
            lag_features=[0],
            lag_target=[1],
            lag_conditioning=[0],
        )
    else:
        score = estimate_conditional_mutual_information_for_TEFS(
            X=x_block,
            Y=target,
            Z=z_block,
            k=k,
            cycle_len=None,
            lag_features=[0],
            lag_target=[1],
            lag_conditioning=[0],
        )
    return max(0.0, float(score))


def _final_support_based_scores(
    features_df: pd.DataFrame,
    target: np.ndarray,
    support,
    method_cfg: MethodConfig,
    resolved_k: int,
) -> Dict[str, float]:
    if support is None:
        return {}

    selected_lag_dict = {
        str(var): sorted(int(l) for l in lags)
        for var, lags in getattr(support, "selected_lag_dict", {}).items()
    }
    selected_variables = list(getattr(support, "selected_variables", []))
    if not selected_variables:
        return {}

    scores: Dict[str, float] = {}

    # score each variable once, using all of its final selected lags jointly
    # for mixed this aligns the final variable-level contribution with group/hier.
    for var in selected_variables:
        x_block = _build_variable_block(features_df, selected_lag_dict, [var])
        other_vars = [v for v in selected_variables if v != var]
        z_block = _build_variable_block(features_df, selected_lag_dict, other_vars)
        scores[var] = _estimate_score_from_blocks(
            x_block=x_block,
            target=target,
            z_block=z_block,
            method_cfg=method_cfg,
            k=resolved_k,
        )
    return scores


def tefs_summary_graph(sample: pd.DataFrame, method_cfg: MethodConfig):
    TEFSSelectionModes = _import_tefs_selection_modes()

    d = sample.copy()
    if not isinstance(d, pd.DataFrame):
        d = pd.DataFrame(d)

    cols = list(d.columns)
    n_vars = len(cols)
    T = len(d)
    resolved_k = _resolve_k(method_cfg.k, T)

    summary_graph = np.zeros((n_vars, n_vars), dtype=float)
    supports: Dict[str, Dict[str, List[str] | Dict[str, List[int]]]] = {}

    for target_idx, target_name in enumerate(cols):
        source_cols = [c for c in cols if c != target_name]
        features_df = d[source_cols].copy()
        target = d[[target_name]].values

        model = TEFSSelectionModes(
            features=features_df.values,
            target=target,
            lag_features=list(range(1, method_cfg.max_lag + 1)),
            lag_target=[1],
            direction=method_cfg.direction,
            k=resolved_k,
            verbose=0,
            var_names=source_cols,
            n_jobs=method_cfg.n_jobs,
            cycle_len=None,
            full_fit=method_cfg.full_fit,
            known_conditioning=None,
            estimation_type=method_cfg.estimation_type,
            thresh=method_cfg.thresh,
            selection_mode=method_cfg.selection_mode,
            prescreen=method_cfg.prescreen,
            prescreen_group_threshold=method_cfg.prescreen_group_threshold,
            prescreen_group_n_features=method_cfg.prescreen_group_n_features,
            prescreen_hier_threshold=method_cfg.prescreen_hier_threshold,
            prescreen_hier_n_features=method_cfg.prescreen_hier_n_features,
        )
        model.fit()

        support = _support_summary(model, method_cfg)
        var_scores = _final_support_based_scores(
            features_df=features_df,
            target=target,
            support=support,
            method_cfg=method_cfg,
            resolved_k=resolved_k,
        )

        for source_name, score_value in var_scores.items():
            if source_name == target_name:
                continue
            source_idx = cols.index(source_name)
            summary_graph[target_idx, source_idx] = max(0.0, float(score_value))

        if support is not None:
            supports[target_name] = {
                "selected_variables": list(getattr(support, "selected_variables", [])),
                "selected_atoms": list(getattr(support, "selected_atoms", [])),
                "selected_lag_dict": dict(getattr(support, "selected_lag_dict", {})),
            }

    summary_graph = np.nan_to_num(summary_graph, nan=0.0, posinf=0.0, neginf=0.0)
    np.fill_diagonal(summary_graph, 0.0)
    return summary_graph, supports, resolved_k


def _run_sample_worker(sample_idx: int, sample: pd.DataFrame, method_cfg_dict: dict, tefs_root: Optional[str]):
    _ensure_tefs_import(tefs_root)
    method_cfg = MethodConfig(**method_cfg_dict)
    print(sample_idx)
    pred, support, resolved_k = tefs_summary_graph(sample, method_cfg)
    return sample_idx, pred, {"sample_idx": sample_idx, "targets": support}, int(resolved_k)


def _save_pipeline_run(
    run_dir: Path,
    scoring_df: pd.DataFrame,
    preds: List[np.ndarray],
    supports: List[dict],
    meta: dict,
) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    scoring_df.to_csv(run_dir / "scoring.csv", index=False)
    with open(run_dir / "preds.p", "wb") as f:
        pickle.dump(preds, f)
    with open(run_dir / "supports.json", "w") as f:
        json.dump(supports, f, indent=2)
    with open(run_dir / "run_meta.json", "w") as f:
        json.dump(meta, f, indent=2)


def run_one_pipeline(
    pipeline_id: str,
    data_samples: List[pd.DataFrame],
    labels: List[np.ndarray],
    args: argparse.Namespace,
    score_fn,
    max_lag: int,
    k: int,
    resolution: str,
) -> Tuple[pd.DataFrame, Path]:
    selection_mode, prescreen = PIPELINES[pipeline_id]
    inner_n_jobs = args.n_jobs
    if args.sample_jobs > 1 and inner_n_jobs > 1:
        print(
            f"[warn] sample-level parallelism ({args.sample_jobs}) and TEFS inner n_jobs ({inner_n_jobs}) "
            f"are both > 1 for pipeline '{pipeline_id}'. This can oversubscribe CPUs."
        )

    method_cfg = MethodConfig(
        pipeline_id=pipeline_id,
        selection_mode=selection_mode,
        prescreen=prescreen,
        max_lag=max_lag,
        k=k,
        n_jobs=inner_n_jobs,
        direction=args.direction,
        estimation_type=args.estimation_type,
        thresh=args.thresh,
        full_fit=args.full_fit,
        prescreen_group_threshold=args.prescreen_group_threshold,
        prescreen_group_n_features=args.prescreen_group_n_features,
        prescreen_hier_threshold=args.prescreen_hier_threshold,
        prescreen_hier_n_features=args.prescreen_hier_n_features,
        summary_agg=args.summary_agg,
        keep_supports=args.keep_supports,
    )

    preds: List[Optional[np.ndarray]] = [None] * len(data_samples)
    supports: List[Optional[dict]] = [None] * len(data_samples)
    resolved_ks: List[Optional[int]] = [None] * len(data_samples)

    if args.sample_jobs <= 1:
        for i, sample in enumerate(data_samples):
            _, pred, support, resolved_k = _run_sample_worker(
                i, sample, asdict(method_cfg), args.tefs_root
            )
            preds[i] = pred
            supports[i] = support
            resolved_ks[i] = resolved_k
    else:
        with ProcessPoolExecutor(max_workers=args.sample_jobs) as ex:
            futures = [
                ex.submit(_run_sample_worker, i, sample, asdict(method_cfg), args.tefs_root)
                for i, sample in enumerate(data_samples)
            ]
            done = 0
            total = len(futures)
            step = max(1, total // 20)
            for fut in as_completed(futures):
                i, pred, support, resolved_k = fut.result()
                preds[i] = pred
                supports[i] = support
                resolved_ks[i] = resolved_k
                done += 1
                if done % step == 0 or done == total:
                    print(f"  completed {done}/{total} graphs", flush=True)

    preds_final = [x for x in preds if x is not None]
    supports_final = [x for x in supports if x is not None]
    resolved_ks_final = [x for x in resolved_ks if x is not None]

    scoring = score_fn(
        preds_final,
        labels,
        remove_autoregressive=True,
        name=pipeline_id,
    )
    if not isinstance(scoring, pd.DataFrame):
        scoring = pd.DataFrame(scoring)

    dataset_name = args.dataset_name or _dataset_name_from_label_path(args.label_path)
    run_name = f"{pipeline_id}_{dataset_name}"
    stamp = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    run_dir = Path(args.save_path) / run_name / stamp

    meta = {
        "pipeline": pipeline_id,
        "dataset": dataset_name,
        "label_path": str(args.label_path),
        "data_path": str(args.data_path),
        "resolved_k_unique": sorted(set(int(x) for x in resolved_ks_final)),
        "config": asdict(method_cfg),
        "loader": {
            "resolution": resolution,
            "interpolate": args.interpolate,
            "normalize": args.normalize,
            "subsample": args.subsample,
        },
        "parallel": {
            "sample_jobs": args.sample_jobs,
            "tefs_inner_n_jobs": args.n_jobs,
        },
    }
    _save_pipeline_run(run_dir, scoring, preds_final, supports_final, meta)
    return scoring, run_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run TEFS-family methods on CausalRivers benchmark splits.")
    parser.add_argument("--label-path", type=str, required=True)
    parser.add_argument("--data-path", type=str, required=True)
    parser.add_argument("--save-path", type=str, default="results")
    parser.add_argument("--dataset-name", type=str, default=None)
    parser.add_argument(
        "--pipelines",
        nargs="+",
        default=list(PIPELINES.keys()),
        choices=list(PIPELINES.keys()),
        help="Six TEFS configurations. group_hier means hier+group prescreen; group_mixed means mixed+group prescreen; group_hier_mixed means mixed+group_hier prescreen.",
    )
    parser.add_argument("--max-lag", type=int, nargs="+", required=True)
    parser.add_argument("--k", type=int, nargs="+", default=[-1], help="If <= 0, use int(sqrt(len(timeseries))).")
    parser.add_argument("--sample-jobs", type=int, default=1, help="Parallel workers across graphs/samples.")
    parser.add_argument("--n-jobs", type=int, default=1, help="Inner TEFS parallelism per target/sample.")
    parser.add_argument("--direction", type=str, default="backward", choices=["forward", "backward"])
    parser.add_argument("--estimation-type", type=str, default="TE_knn", choices=["TE_knn", "CMI_knn"])
    parser.add_argument("--thresh", type=float, default=0.0)
    parser.add_argument("--full-fit", type=_str2bool, default=True, help="Use full ranking path. For early-stopping style support summaries set false.")
    parser.add_argument("--prescreen-group-threshold", type=float, default=None)
    parser.add_argument("--prescreen-group-n-features", type=int, default=None)
    parser.add_argument("--prescreen-hier-threshold", type=float, default=None)
    parser.add_argument("--prescreen-hier-n-features", type=int, default=None)
    parser.add_argument("--summary-agg", type=str, default="max", choices=["max", "mean"], help="How to aggregate lag-atom scores to variable-level edge scores.")
    parser.add_argument("--keep-supports", type=_str2bool, default=True)

    parser.add_argument("--resolution", type=str, nargs="+", default=["6H"])
    parser.add_argument("--interpolate", type=_str2bool, default=True)
    parser.add_argument("--normalize", type=_str2bool, default=False)
    parser.add_argument("--subsample", type=int, default=1)
    parser.add_argument(
        "--tefs-root",
        type=str,
        default=None,
        help="Folder containing the tefs_local package. If omitted, the script expects tefs_local next to itself or already importable.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    _ensure_tefs_import(args.tefs_root)
    load_joint_samples, standard_preprocessing, score_fn = _import_causalrivers_tools()

    data_cache = {}
    summary_rows = []

    for resolution in args.resolution:
        if resolution not in data_cache:
            cfg = _build_loader_cfg(args, resolution)
            data_cache[resolution] = load_joint_samples(
                cfg, preprocessing=standard_preprocessing if cfg.dt_preprocess else None
            )
        data_samples, labels = data_cache[resolution]

        for max_lag, k in product(args.max_lag, args.k):
            print(f"\nRunning setting: resolution={resolution}, max_lag={max_lag}, k={k}")
            for pipeline_id in args.pipelines:
                print(f"\nRunning pipeline: {pipeline_id}")
                scoring_df, run_dir = run_one_pipeline(
                    pipeline_id,
                    data_samples,
                    labels,
                    args,
                    score_fn,
                    max_lag=max_lag,
                    k=k,
                    resolution=resolution,
                )
                print(scoring_df)
                print(f"Saved to: {run_dir}")

                row = {
                    "pipeline": pipeline_id,
                    "run_dir": str(run_dir),
                    "resolution": resolution,
                    "max_lag": max_lag,
                    "k": k,
                }
                if len(scoring_df) > 0:
                    for col in scoring_df.columns:
                        row[col] = scoring_df.iloc[0][col]
                summary_rows.append(row)

    summary_df = pd.DataFrame(summary_rows)
    summary_path = Path(args.save_path) / f"tefs_summary_{args.dataset_name or _dataset_name_from_label_path(args.label_path)}.csv"
    summary_df.to_csv(summary_path, index=False)
    print(f"\nWrote summary table to {summary_path}")
    if not summary_df.empty:
        print(summary_df)


if __name__ == "__main__":
    main()
