#!/usr/bin/env python3
"""
Run a binary p-value-thresholded dense VAR(p) baseline on CausalDynamics Simple,
using the same per-condition baseline-matched cohorts as the TEFS and Dense VAR
runners.

Required companion file:
  cd_simple_runner_common.py

This is the hard-decision counterpart to run_densevar_causaldynamics_matched.py.

For each trajectory:
  1. fit an OLS VAR(p);
  2. for each source j -> target i, select the lag with the smallest
     coefficient p-value;
  3. apply an optional p-value correction;
  4. pass only the final binary matrix to the CausalDynamics scorer:

     edge[target, source] = 1[adjusted p-value < alpha]

At the headline setting p=1:
  --maxlags 1 --trend n --alpha 0.05 --pvalue-correction bonferroni_lags

the Bonferroni lag correction has no numerical effect, because there is only
one candidate lag. This therefore gives the requested CauseMe-style p-value
hard graph at a one-step lag.

This is not VARLiNGAM. It is a dense OLS VAR significance baseline. The
CausalDynamics scorer receives binary values only, so AUROC/AUPRC contain ties
by design; SHD is meaningful because the graph threshold is explicit.

Examples:

Smoke test:
  python run_var_significance_causaldynamics_matched.py \
    --simple-root /path/to/data/simple \
    --baseline-metrics audit_cd_simple_all_conditions/baseline_metrics_per_system.csv \
    --out results_varsig_simple_smoke \
    --conditions noise=0.00_confounder=False \
    --max-systems 1 \
    --maxlags 1 --trend n --alpha 0.05 \
    --pvalue-correction bonferroni_lags

Full matched run:
  python run_var_significance_causaldynamics_matched.py \
    --simple-root /path/to/data/simple \
    --baseline-metrics audit_cd_simple_all_conditions/baseline_metrics_per_system.csv \
    --out results_varsig_simple_p1 \
    --maxlags 1 --trend n --alpha 0.05 \
    --pvalue-correction bonferroni_lags
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels
from statsmodels.stats.multitest import multipletests
from statsmodels.tsa.api import VAR

from cd_simple_runner_common import (
    causal_dynamics_scores,
    discover_conditions,
    load_simple_netcdf,
    save_json,
    select_matched_system_files,
    write_method_summaries,
)


def adjust_selected_pvalues(
    selected_pvalues: np.ndarray,
    *,
    maxlags: int,
    correction: str,
) -> np.ndarray:
    """Apply the requested correction to target-row/source-column p-values."""
    p = np.asarray(selected_pvalues, dtype=float).copy()
    p = np.nan_to_num(p, nan=1.0, posinf=1.0, neginf=1.0)
    p = np.clip(p, 0.0, 1.0)

    if correction == "none":
        return p
    if correction == "bonferroni_lags":
        # CauseMe-style correction for selecting the smallest p-value across p lags.
        return np.minimum(1.0, p * float(maxlags))
    if correction == "fdr_bh":
        # Controls FDR across all D x D directed edges in one trajectory.
        _, adjusted, _, _ = multipletests(p.ravel(), alpha=0.05, method="fdr_bh")
        return adjusted.reshape(p.shape)
    raise ValueError(f"Unknown p-value correction: {correction}")


def fit_var_significance_graph(
    trajectory: np.ndarray,
    *,
    maxlags: int,
    trend: str,
    alpha: float,
    pvalue_correction: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Fit one OLS VAR(p).

    Returns target-row/source-column matrices:
      binary_graph,
      adjusted_selected_pvalues,
      raw_selected_pvalues,
      selected_lags,
      absolute_selected_coefficients.
    """
    x = np.asarray(trajectory, dtype=float)
    if x.ndim != 2:
        raise ValueError(f"Expected T x D trajectory, got {x.shape}")

    n_time, n_variables = x.shape
    if n_time <= maxlags:
        raise ValueError(f"Need T > p; got T={n_time}, p={maxlags}")

    fit = VAR(x).fit(maxlags=maxlags, trend=trend)
    if fit.k_ar != maxlags:
        raise RuntimeError(f"Fitted k_ar={fit.k_ar}; expected {maxlags}")

    coefficients = np.asarray(fit.coefs, dtype=float)  # lag, target, source
    pvalues = np.asarray(fit.pvalues, dtype=float)  # parameter row, target
    pvalue_offset = int(fit.k_trend)

    raw_selected = np.ones((n_variables, n_variables), dtype=float)
    selected_lags = np.ones((n_variables, n_variables), dtype=np.uint8)
    selected_magnitudes = np.zeros((n_variables, n_variables), dtype=float)

    for target in range(n_variables):
        for source in range(n_variables):
            lag_pvalues = np.empty(maxlags, dtype=float)
            for lag_index in range(maxlags):
                # statsmodels rows are: deterministic terms, then lag 1 source
                # coefficients, then lag 2, and so on. Columns are targets.
                parameter_row = pvalue_offset + lag_index * n_variables + source
                lag_pvalues[lag_index] = pvalues[parameter_row, target]

            lag_pvalues = np.nan_to_num(
                lag_pvalues, nan=1.0, posinf=1.0, neginf=1.0
            )
            best_lag_index = int(np.argmin(lag_pvalues))

            raw_selected[target, source] = lag_pvalues[best_lag_index]
            selected_lags[target, source] = best_lag_index + 1
            selected_magnitudes[target, source] = abs(
                coefficients[best_lag_index, target, source]
            )

    adjusted = adjust_selected_pvalues(
        raw_selected,
        maxlags=maxlags,
        correction=pvalue_correction,
    )
    binary_graph = (adjusted < alpha).astype(np.float32)

    return (
        binary_graph,
        adjusted.astype(np.float32),
        raw_selected.astype(np.float32),
        selected_lags,
        selected_magnitudes.astype(np.float32),
    )


def run(
    *,
    files_by_condition: dict[str, list[Path]],
    output_root: Path,
    args: argparse.Namespace,
    cohort_manifest: pd.DataFrame,
    audited_methods: list[str],
) -> pd.DataFrame:
    setting_name = (
        f"varsig_p{args.maxlags}_trend{args.trend}_alpha{args.alpha:g}"
        f"_{args.pvalue_correction}"
    )
    setting_dir = output_root / setting_name
    prediction_dir = setting_dir / "predictions_binary_target_source"
    pvalue_dir = setting_dir / "pvalues_raw_target_source"
    adjusted_pvalue_dir = setting_dir / "pvalues_adjusted_target_source"
    lag_dir = setting_dir / "selected_lags_target_source"
    coefficient_dir = setting_dir / "selected_abs_coefficients_target_source"

    rows: list[dict] = []
    print(f"\n=== {setting_name} ===", flush=True)

    for condition, files in files_by_condition.items():
        for position, path in enumerate(files, start=1):
            print(f"[{condition} {position}/{len(files)}] {path.stem}", flush=True)
            timeseries, labels = load_simple_netcdf(
                path,
                standardize=args.standardize,
            )

            predictions: list[np.ndarray] = []
            raw_pvalues: list[np.ndarray] = []
            adjusted_pvalues: list[np.ndarray] = []
            lag_matrices: list[np.ndarray] = []
            coefficient_magnitudes: list[np.ndarray] = []
            failures = 0

            for trajectory in timeseries:
                try:
                    (
                        binary_graph,
                        p_adjusted,
                        p_raw,
                        lag_matrix,
                        selected_magnitude,
                    ) = fit_var_significance_graph(
                        trajectory,
                        maxlags=args.maxlags,
                        trend=args.trend,
                        alpha=args.alpha,
                        pvalue_correction=args.pvalue_correction,
                    )
                except Exception:
                    # Safe fallback: failed fits contribute no discovered edges.
                    failures += 1
                    d = trajectory.shape[1]
                    binary_graph = np.zeros((d, d), dtype=np.float32)
                    p_adjusted = np.ones((d, d), dtype=np.float32)
                    p_raw = np.ones((d, d), dtype=np.float32)
                    lag_matrix = np.zeros((d, d), dtype=np.uint8)
                    selected_magnitude = np.zeros((d, d), dtype=np.float32)

                predictions.append(binary_graph)
                raw_pvalues.append(p_raw)
                adjusted_pvalues.append(p_adjusted)
                lag_matrices.append(lag_matrix)
                coefficient_magnitudes.append(selected_magnitude)

            prediction_array = np.asarray(predictions, dtype=np.float32)
            raw_pvalue_array = np.asarray(raw_pvalues, dtype=np.float32)
            adjusted_pvalue_array = np.asarray(adjusted_pvalues, dtype=np.float32)
            lag_array = np.asarray(lag_matrices, dtype=np.uint8)
            magnitude_array = np.asarray(coefficient_magnitudes, dtype=np.float32)

            # The scorer sees only the final 0/1 graph, as requested.
            metrics = causal_dynamics_scores(
                prediction_array,
                labels,
                add_offdiagonal_metrics=True,
            )

            for directory in [
                prediction_dir,
                pvalue_dir,
                adjusted_pvalue_dir,
                lag_dir,
                coefficient_dir,
            ]:
                (directory / condition).mkdir(parents=True, exist_ok=True)

            np.save(
                prediction_dir / condition / f"{path.stem}.npy",
                prediction_array,
            )
            np.save(pvalue_dir / condition / f"{path.stem}.npy", raw_pvalue_array)
            np.save(
                adjusted_pvalue_dir / condition / f"{path.stem}.npy",
                adjusted_pvalue_array,
            )
            np.save(lag_dir / condition / f"{path.stem}.npy", lag_array)
            np.save(
                coefficient_dir / condition / f"{path.stem}.npy",
                magnitude_array,
            )

            rows.append(
                {
                    "condition": condition,
                    "system_id": path.stem,
                    "input_file": str(path),
                    "n_trajectories": int(timeseries.shape[0]),
                    "n_time": int(timeseries.shape[1]),
                    "n_variables": int(timeseries.shape[2]),
                    "n_label_ones": int(labels.sum()),
                    "predicted_edge_rate": float(prediction_array.mean()),
                    "mean_raw_pvalue": float(raw_pvalue_array.mean()),
                    "mean_adjusted_pvalue": float(adjusted_pvalue_array.mean()),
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

    save_json(
        setting_dir / "method_meta.json",
        {
            "method": "OLS VAR significance graph",
            "maxlags": int(args.maxlags),
            "trend": args.trend,
            "alpha": float(args.alpha),
            "pvalue_correction": args.pvalue_correction,
            "lag_selection_rule": (
                "for each target/source pair, choose the coefficient lag "
                "with the smallest raw p-value"
            ),
            "edge_rule": (
                "target-row/source-column edge = 1[adjusted coefficient "
                "p-value < alpha]"
            ),
            "scored_prediction": "binary final adjacency only",
            "saved_diagnostics": [
                "raw selected coefficient p-values",
                "adjusted selected coefficient p-values",
                "selected lags",
                "absolute selected coefficients",
            ],
            "simple_root": str(args.simple_root),
            "baseline_metrics": str(args.baseline_metrics),
            "baseline_methods_defining_cohort": audited_methods,
            "cohort_rule": "per-condition intersection of system IDs across all audited baselines",
            "cross_condition_common": bool(args.cross_condition_common),
            "standardize": bool(args.standardize),
            "prediction_orientation": "target row, source column",
            "official_metrics": "CausalDynamics-style metrics including diagonal",
            "supplementary_metrics": "Offdiag_* exclude diagonal",
            "numpy_version": np.__version__,
            "statsmodels_version": statsmodels.__version__,
        },
    )
    return metrics_df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run p-value VAR graph on baseline-matched CausalDynamics Simple cohorts."
    )
    parser.add_argument("--simple-root", type=Path, required=True)
    parser.add_argument(
        "--baseline-metrics",
        type=Path,
        required=True,
        help="Audit output: baseline_metrics_per_system.csv.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("causaldynamics_varsig_matched"),
    )
    parser.add_argument("--conditions", nargs="+", default=None)
    parser.add_argument(
        "--cross-condition-common",
        action="store_true",
        help="Also intersect selected system IDs across the chosen conditions.",
    )
    parser.add_argument("--max-systems", type=int, default=None)
    parser.add_argument("--maxlags", type=int, default=1)
    parser.add_argument(
        "--trend",
        choices=["n", "c", "ct", "ctt"],
        default="n",
        help="Default n: no deterministic component after global standardization.",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.05,
        help="Create an edge when adjusted p < alpha. Default: 0.05.",
    )
    parser.add_argument(
        "--pvalue-correction",
        choices=["none", "bonferroni_lags", "fdr_bh"],
        default="bonferroni_lags",
        help=(
            "Default bonferroni_lags follows CauseMe's optional lag-selection "
            "correction. At p=1 it equals no correction."
        ),
    )
    parser.add_argument(
        "--standardize",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use CausalDynamics global within-file z-standardization.",
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.maxlags < 1:
        raise SystemExit("--maxlags must be >= 1")
    if not (0.0 < args.alpha < 1.0):
        raise SystemExit("--alpha must lie strictly between 0 and 1")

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
