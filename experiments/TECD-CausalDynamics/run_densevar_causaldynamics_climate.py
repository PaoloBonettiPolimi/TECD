#!/usr/bin/env python3
"""
Run a dense continuous-score VAR(p) baseline for one CausalDynamics experiment
directory, including the two climate cases.

Examples:
  # MAOOAM
  python run_densevar_causaldynamics_climate.py \
    --data-dir /path/to/data/climate/coupled_atmos_ocean \
    --baseline-metrics audit_maooam/baseline_metrics_per_system.csv \
    --out results_densevar_maooam_p1 \
    --maxlags 1 --trend n

  # ENSO
  python run_densevar_causaldynamics_climate.py \
    --data-dir /path/to/data/climate/<enso-directory> \
    --baseline-metrics audit_enso/baseline_metrics_per_system.csv \
    --out results_densevar_enso_p1 \
    --maxlags 1 --trend n

The runner follows the same experiment-level handling as the climate TEFS
runner:
  - select the baseline-matched cohort from baseline_metrics_per_system.csv;
  - use adjacency_matrix_summary when present, otherwise adjacency_matrix;
  - use time_series[..., 0] if the stored array is four-dimensional;
  - standardize over time and trajectories within each system file;
  - score each trajectory separately and aggregate with the CausalDynamics
    Joint_* / Individual_* conventions.

Dense VAR(p):
  Y(t) = A_1 Y(t-1) + ... + A_p Y(t-p) + epsilon(t)

At p=1, the directed score for source j -> target i is:
  score[i, j] = |A_1[i, j]|

This is a new continuous-score comparator. It is not a replication of the
benchmark's VARLiNGAM output. Use AUROC/AUPRC as primary metrics; do not
interpret SHD as primary because the benchmark's 0.5 threshold is not
calibrated to coefficient magnitudes.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels
from statsmodels.tsa.api import VAR

from cd_experiment_runner_common_exclude import (
    causal_dynamics_scores,
    load_causaldynamics_netcdf,
    save_json,
    select_experiment_matched_files,
    write_method_summary,
)


def fit_dense_var_scores(
    trajectory: np.ndarray,
    *,
    maxlags: int,
    trend: str,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Fit a dense VAR(p) and return:
      scores: target-row / source-column matrix
      lags: selected lag yielding the largest absolute coefficient
    """
    trajectory = np.asarray(trajectory, dtype=float)
    if trajectory.ndim != 2:
        raise ValueError(f"Expected trajectory shaped T x D; got {trajectory.shape}")

    n_time, n_variables = trajectory.shape
    if n_time <= maxlags:
        raise ValueError(
            f"VAR({maxlags}) requires more than {maxlags} time points; got T={n_time}"
        )

    fit = VAR(trajectory).fit(maxlags=maxlags, trend=trend)
    coefficients = np.asarray(fit.coefs, dtype=float)  # lag, target, source
    if coefficients.shape != (maxlags, n_variables, n_variables):
        raise RuntimeError(
            "Unexpected coefficient shape from statsmodels VAR: "
            f"{coefficients.shape}, expected {(maxlags, n_variables, n_variables)}"
        )

    absolute = np.abs(coefficients)
    selected_lag = absolute.argmax(axis=0).astype(np.uint8) + 1
    scores = absolute.max(axis=0)
    scores = np.nan_to_num(scores, nan=0.0, posinf=0.0, neginf=0.0)

    return scores.astype(np.float32), selected_lag


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run matched-cohort Dense VAR(p) on one CausalDynamics climate experiment."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        required=True,
        help="Experiment directory, e.g. data/climate/coupled_atmos_ocean.",
    )
    parser.add_argument(
        "--baseline-metrics",
        type=Path,
        required=True,
        help="baseline_metrics_per_system.csv produced by the experiment audit.",
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--cohort-exclude-methods",
        nargs="*",
        default=[],
        help=(
            "Optional baseline method display names to exclude from the cohort "
            "intersection, e.g. RCD. Leave empty for the complete benchmark cohort."
        ),
    )
    parser.add_argument("--max-systems", type=int, default=None)
    parser.add_argument(
        "--max-trajectories",
        type=int,
        default=None,
        help="Optional trajectory cap for smoke tests; omit for full experiment.",
    )
    parser.add_argument(
        "--maxlags",
        type=int,
        default=1,
        help="VAR order. Use 1 for the frozen one-step climate comparator.",
    )
    parser.add_argument(
        "--trend",
        choices=["n", "c", "ct", "ctt"],
        default="n",
        help="Statsmodels deterministic component. Default 'n': no intercept after standardization.",
    )
    parser.add_argument(
        "--standardize",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Apply the official CausalDynamics within-file z-standardization.",
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.maxlags < 1:
        raise SystemExit("--maxlags must be >= 1")
    if args.max_trajectories is not None and args.max_trajectories < 1:
        raise SystemExit("--max-trajectories must be >= 1")

    args.data_dir = args.data_dir.expanduser().resolve()
    args.baseline_metrics = args.baseline_metrics.expanduser().resolve()
    args.out = args.out.expanduser().resolve()
    args.out.mkdir(parents=True, exist_ok=True)

    files, cohort_manifest, audited_methods = select_experiment_matched_files(
        data_dir=args.data_dir,
        baseline_metrics=args.baseline_metrics,
        max_systems=args.max_systems,
        exclude_methods=args.cohort_exclude_methods,
    )

    experiment_name = args.data_dir.name
    print(f"Baseline-matched cohort for {experiment_name}: {len(files)} system file(s)")
    if args.cohort_exclude_methods:
        print(
            "Excluded from cohort intersection: "
            + ", ".join(args.cohort_exclude_methods)
        )
    print("Baseline methods defining cohort: " + ", ".join(audited_methods))

    cohort_manifest.insert(0, "experiment", experiment_name)
    cohort_manifest.to_csv(args.out / "selected_cohort_manifest.csv", index=False)

    if args.dry_run:
        return

    setting_name = f"densevar_p{args.maxlags}_trend{args.trend}"
    setting_dir = args.out / setting_name
    pred_dir = setting_dir / "predictions_target_source"
    lag_dir = setting_dir / "lags_target_source"

    rows: list[dict] = []
    for position, path in enumerate(files, start=1):
        print(f"[{position}/{len(files)}] {path.stem}", flush=True)

        timeseries, labels = load_causaldynamics_netcdf(
            path,
            standardize=args.standardize,
        )
        if args.max_trajectories is not None:
            timeseries = timeseries[: args.max_trajectories]

        predictions: list[np.ndarray] = []
        lags: list[np.ndarray] = []
        failures = 0

        for trajectory in timeseries:
            try:
                scores, selected_lags = fit_dense_var_scores(
                    trajectory,
                    maxlags=args.maxlags,
                    trend=args.trend,
                )
            except Exception as exc:
                failures += 1
                n_variables = trajectory.shape[1]
                scores = np.zeros((n_variables, n_variables), dtype=np.float32)
                selected_lags = np.zeros((n_variables, n_variables), dtype=np.uint8)

            predictions.append(scores)
            lags.append(selected_lags)

        prediction_array = np.asarray(predictions, dtype=np.float32)
        lag_array = np.asarray(lags, dtype=np.uint8)
        metrics = causal_dynamics_scores(
            prediction_array,
            labels,
            add_offdiagonal_metrics=True,
        )

        (pred_dir / experiment_name).mkdir(parents=True, exist_ok=True)
        (lag_dir / experiment_name).mkdir(parents=True, exist_ok=True)
        np.save(pred_dir / experiment_name / f"{path.stem}.npy", prediction_array)
        np.save(lag_dir / experiment_name / f"{path.stem}.npy", lag_array)

        rows.append(
            {
                "experiment": experiment_name,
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
    write_method_summary(metrics_df, setting_dir)

    completed_manifest = cohort_manifest.merge(
        metrics_df[["system_id"]],
        on="system_id",
        how="inner",
    )
    completed_manifest.to_csv(setting_dir / "cohort_manifest.csv", index=False)

    save_json(
        setting_dir / "method_meta.json",
        {
            "method": "Dense VAR",
            "experiment": experiment_name,
            "data_dir": str(args.data_dir),
            "baseline_metrics": str(args.baseline_metrics),
            "baseline_methods_defining_cohort": audited_methods,
            "excluded_from_cohort_intersection": args.cohort_exclude_methods,
            "cohort_rule": "intersection of raw system IDs across required baseline outputs",
            "maxlags": int(args.maxlags),
            "trend": args.trend,
            "standardize": bool(args.standardize),
            "score_definition": (
                "target-row/source-column = max_l |A_l[target,source]|; "
                "at p=1, score=|A_1[target,source]|"
            ),
            "prediction_orientation": "target row, source column",
            "official_metrics": "CausalDynamics-style full-matrix metrics including diagonal",
            "supplementary_metrics": "Offdiag_* metrics exclude diagonal",
            "numpy_version": np.__version__,
            "statsmodels_version": statsmodels.__version__,
        },
    )

    print(f"Done. Summary: {setting_dir / 'metrics_summary_macro_over_systems.csv'}")


if __name__ == "__main__":
    main()
