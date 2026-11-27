#!/usr/bin/env python3
"""
Run a dense, continuous-score VAR(p) baseline on CausalDynamics Simple using
the exact per-condition cohort shared by every supplied CausalDynamics baseline.

Required companion file:
  cd_simple_runner_common.py

This is NOT the benchmark's binary VARLiNGAM baseline. It is a separate,
transparent dense VAR comparator:

  Y(t) = A_1 Y(t-1) + ... + A_p Y(t-p) + epsilon(t)

For the headline one-step comparison set:
  --maxlags 1 --trend n

The prediction score for source j -> target i is:
  |A_1[i, j]|

Thus the prediction is continuous and directly suitable for AUROC/AUPRC.
Diagonal coefficients are kept, matching CausalDynamics's official labels.

Example smoke test:
  python run_densevar_causaldynamics_matched.py \
    --simple-root /path/to/data/simple \
    --baseline-metrics audit_cd_simple_all_conditions/baseline_metrics_per_system.csv \
    --out results_densevar_smoke \
    --conditions noise=0.00_confounder=False \
    --max-systems 1 \
    --maxlags 1 --trend n

Full matched run:
  python run_densevar_causaldynamics_matched.py \
    --simple-root /path/to/data/simple \
    --baseline-metrics audit_cd_simple_all_conditions/baseline_metrics_per_system.csv \
    --out results_densevar_lag1 \
    --maxlags 1 --trend n
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import statsmodels
from statsmodels.tsa.api import VAR

from cd_simple_runner_common import (
    causal_dynamics_scores,
    discover_conditions,
    load_simple_netcdf,
    save_json,
    select_matched_system_files,
    write_method_summaries,
)


def fit_dense_var_scores(
    trajectory: np.ndarray,
    *,
    maxlags: int,
    trend: str,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Fit one dense VAR and return target-row/source-column scores and selected
    lags. At p=1, scores[i,j] = |A_1[i,j]|.
    """
    trajectory = np.asarray(trajectory, dtype=float)
    if trajectory.ndim != 2:
        raise ValueError(f"Expected T x D trajectory, got {trajectory.shape}")
    if trajectory.shape[0] <= maxlags:
        raise ValueError(
            f"Need more time points than maxlags; got T={trajectory.shape[0]}, p={maxlags}"
        )

    result = VAR(trajectory).fit(maxlags=maxlags, trend=trend)
    coefficients = np.asarray(result.coefs, dtype=float)  # lag, target, source
    if coefficients.shape[0] != maxlags:
        raise RuntimeError(
            f"statsmodels selected {coefficients.shape[0]} lag(s), expected {maxlags}"
        )

    absolute = np.abs(coefficients)
    selected_lag = absolute.argmax(axis=0).astype(np.uint8) + 1
    scores = absolute.max(axis=0)

    scores = np.nan_to_num(scores, nan=0.0, posinf=0.0, neginf=0.0)
    return scores.astype(np.float32), selected_lag


def run(
    *,
    files_by_condition: dict[str, list[Path]],
    output_root: Path,
    args: argparse.Namespace,
    cohort_manifest: pd.DataFrame,
    audited_methods: list[str],
) -> pd.DataFrame:
    setting_name = f"densevar_p{args.maxlags}_trend{args.trend}"
    setting_dir = output_root / setting_name
    prediction_dir = setting_dir / "predictions_target_source"
    lag_dir = setting_dir / "lags_target_source"

    rows: list[dict] = []
    print(f"\n=== {setting_name} ===", flush=True)

    for condition, files in files_by_condition.items():
        for position, path in enumerate(files, start=1):
            print(f"[{condition} {position}/{len(files)}] {path.stem}", flush=True)
            timeseries, labels = load_simple_netcdf(path, standardize=args.standardize)

            predictions: list[np.ndarray] = []
            lag_matrices: list[np.ndarray] = []
            failures = 0

            for trajectory in timeseries:
                try:
                    score_matrix, lag_matrix = fit_dense_var_scores(
                        trajectory,
                        maxlags=args.maxlags,
                        trend=args.trend,
                    )
                except Exception:
                    # Mirror the benchmark's safe-evaluation philosophy:
                    # a failed trajectory contributes an all-zero predicted graph.
                    failures += 1
                    size = trajectory.shape[1]
                    score_matrix = np.zeros((size, size), dtype=np.float32)
                    lag_matrix = np.zeros((size, size), dtype=np.uint8)

                predictions.append(score_matrix)
                lag_matrices.append(lag_matrix)

            prediction_array = np.asarray(predictions, dtype=np.float32)
            lag_array = np.asarray(lag_matrices, dtype=np.uint8)
            metrics = causal_dynamics_scores(
                prediction_array,
                labels,
                add_offdiagonal_metrics=True,
            )

            (prediction_dir / condition).mkdir(parents=True, exist_ok=True)
            (lag_dir / condition).mkdir(parents=True, exist_ok=True)
            np.save(prediction_dir / condition / f"{path.stem}.npy", prediction_array)
            np.save(lag_dir / condition / f"{path.stem}.npy", lag_array)

            rows.append(
                {
                    "condition": condition,
                    "system_id": path.stem,
                    "input_file": str(path),
                    "n_trajectories": int(timeseries.shape[0]),
                    "n_time": int(timeseries.shape[1]),
                    "n_variables": int(timeseries.shape[2]),
                    "n_label_ones": int(labels.sum()),
                    "failed_trajectories": int(failures),
                    **metrics,
                }
            )

    metrics_df = pd.DataFrame(rows)
    metrics_df.to_csv(setting_dir / "metrics_per_system.csv", index=False)
    write_method_summaries(metrics_df, setting_dir)

    selected_manifest = cohort_manifest.merge(
        metrics_df[["condition", "system_id"]],
        on=["condition", "system_id"],
        how="inner",
    )
    selected_manifest.to_csv(setting_dir / "cohort_manifest.csv", index=False)

    metadata = {
        "method": "Dense VAR",
        "maxlags": int(args.maxlags),
        "trend": args.trend,
        "score_definition": (
            "target-row/source-column score = maximum absolute VAR coefficient "
            "over fitted lags; with p=1, |A_1[target, source]|"
        ),
        "simple_root": str(args.simple_root),
        "baseline_metrics": str(args.baseline_metrics),
        "baseline_methods_defining_cohort": audited_methods,
        "cohort_rule": "per-condition intersection of system IDs across all audited baselines",
        "cross_condition_common": bool(args.cross_condition_common),
        "standardize": bool(args.standardize),
        "prediction_orientation": "target row, source column",
        "official_metrics": "CausalDynamics-style metrics including diagonal",
        "supplementary_metrics": "Offdiag_* exclude diagonal for diagnostic reporting",
        "numpy_version": np.__version__,
        "statsmodels_version": statsmodels.__version__,
    }
    save_json(setting_dir / "method_meta.json", metadata)
    return metrics_df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a dense VAR on the baseline-matched CausalDynamics Simple cohort."
    )
    parser.add_argument("--simple-root", type=Path, required=True)
    parser.add_argument(
        "--baseline-metrics",
        type=Path,
        required=True,
        help="Path to audit output baseline_metrics_per_system.csv.",
    )
    parser.add_argument("--out", type=Path, default=Path("causaldynamics_densevar_matched"))
    parser.add_argument("--conditions", nargs="+", default=None)
    parser.add_argument(
        "--cross-condition-common",
        action="store_true",
        help="Also intersect selected system IDs across all chosen conditions.",
    )
    parser.add_argument("--max-systems", type=int, default=None)

    parser.add_argument(
        "--maxlags",
        type=int,
        default=1,
        help="VAR order. Use 1 for direct one-step alignment with PCMCI+.",
    )
    parser.add_argument(
        "--trend",
        choices=["n", "c", "ct", "ctt"],
        default="n",
        help="statsmodels VAR deterministic trend. Default n: no intercept after global standardization.",
    )
    parser.add_argument(
        "--standardize",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use CausalDynamics batch/global z-standardization.",
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.maxlags < 1:
        raise SystemExit("--maxlags must be >= 1")

    args.simple_root = args.simple_root.expanduser().resolve()
    args.baseline_metrics = args.baseline_metrics.expanduser().resolve()
    args.out = args.out.expanduser().resolve()
    args.out.mkdir(parents=True, exist_ok=True)

    conditions = discover_conditions(args.simple_root, args.conditions)
    files_by_condition, cohort_manifest, audited_methods = select_matched_system_files(
        simple_root=args.simple_root,
        conditions=conditions,
        baseline_metrics=args.baseline_metrics,
        cross_condition_common=args.cross_condition_common,
        max_systems=args.max_systems,
    )

    print("Baseline-matched system cohorts:")
    for condition, files in files_by_condition.items():
        print(f"  {condition}: {len(files)} systems")
    print(f"  baseline methods defining cohort: {', '.join(audited_methods)}")

    cohort_manifest.to_csv(args.out / "selected_cohort_manifest.csv", index=False)

    if args.dry_run:
        return

    metrics = run(
        files_by_condition=files_by_condition,
        output_root=args.out,
        args=args,
        cohort_manifest=cohort_manifest,
        audited_methods=audited_methods,
    )
    metrics.to_csv(args.out / "all_metrics_per_system.csv", index=False)
    print(f"\nDone. Combined results: {args.out / 'all_metrics_per_system.csv'}")


if __name__ == "__main__":
    main()
