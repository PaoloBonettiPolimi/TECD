#!/usr/bin/env python3
"""
Run a binary p-value-thresholded VAR(p) baseline on one CausalDynamics
experiment directory, including MAOOAM and ENSO.

This is the significance-graph counterpart to the continuous Dense VAR runner.

For each trajectory:
  1. fit a dense statsmodels VAR(p);
  2. for every source j -> target i, take the smallest coefficient p-value
     across fitted lags (at p=1 this is exactly the lag-1 coefficient p-value);
  3. optionally adjust for lag selection;
  4. output a binary graph:

       edge[i, j] = 1[p_adj[i, j] < alpha]

The binary matrix is the only matrix sent to the CausalDynamics scorer. Raw
p-values, adjusted p-values, coefficient magnitudes, and selected lags are
saved for inspection.

Headline climate protocol:
  --maxlags 1 --trend n --alpha 0.05 --pvalue-correction none

At p=1, the lag-selection correction makes no numerical difference. `none`
therefore aligns with the benchmark PCMCI+ threshold style (p < .05), while
the procedure is also consistent with the CauseMe idea of using p-values to
construct a discrete final graph.

Important:
- This is an OLS VAR significance graph, not VARLiNGAM.
- Negative coefficients are valid causal candidates. Thresholding uses p-values,
  not coefficient sign.
- AUROC/AUPRC are computed from the final 0/1 adjacency, matching the user's
  requested hard-decision evaluation. Consequently, the metrics contain ties.
- SHD is meaningful here because the 0/1 graph has a declared alpha threshold.

Examples:
  # MAOOAM
  python run_var_significance_causaldynamics_climate.py \
    --data-dir /path/to/data/climate/coupled_atmos_ocean \
    --baseline-metrics audit_maooam/baseline_metrics_per_system.csv \
    --out results_varsig_maooam_p1 \
    --maxlags 1 --trend n --alpha 0.05 --pvalue-correction none

  # ENSO, all 11 graphs
  python run_var_significance_causaldynamics_climate.py \
    --data-dir /path/to/data/climate/<enso-directory> \
    --baseline-metrics audit_enso/baseline_metrics_per_system.csv \
    --out results_varsig_enso_p1 \
    --maxlags 1 --trend n --alpha 0.05 --pvalue-correction none
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels
from statsmodels.stats.multitest import multipletests
from statsmodels.tsa.api import VAR

from cd_experiment_runner_common_exclude import (
    causal_dynamics_scores,
    load_causaldynamics_netcdf,
    save_json,
    select_experiment_matched_files,
    write_method_summary,
)


def adjust_pvalues(
    raw_pvalues: np.ndarray,
    *,
    maxlags: int,
    correction: str,
) -> np.ndarray:
    """
    Adjust selected edge p-values.

    - none: no adjustment
    - bonferroni_lags: multiply each selected min-p by p
      (CauseMe-like correction for choosing the best lag)
    - fdr_bh: Benjamini-Hochberg across all directed edges in one trajectory

    At p=1, `none` and `bonferroni_lags` are identical.
    """
    p = np.asarray(raw_pvalues, dtype=float).copy()
    p = np.nan_to_num(p, nan=1.0, posinf=1.0, neginf=1.0)
    p = np.clip(p, 0.0, 1.0)

    if correction == "none":
        return p
    if correction == "bonferroni_lags":
        return np.minimum(1.0, p * maxlags)
    if correction == "fdr_bh":
        flat = p.ravel()
        _, adjusted, _, _ = multipletests(flat, alpha=0.05, method="fdr_bh")
        return adjusted.reshape(p.shape)
    raise ValueError(f"Unsupported p-value correction: {correction}")


def fit_var_significance_graph(
    trajectory: np.ndarray,
    *,
    maxlags: int,
    trend: str,
    alpha: float,
    pvalue_correction: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Fit one VAR(p) and return target-row/source-column matrices:
      binary_graph, adjusted_pvalues, raw_selected_pvalues,
      selected_lags, selected_coefficient_magnitudes

    With p=1:
      raw_selected_pvalues[i,j] is the p-value for the coefficient of
      source j at t-1 in target i's equation.
    """
    x = np.asarray(trajectory, dtype=float)
    if x.ndim != 2:
        raise ValueError(f"Expected a T x D trajectory, got {x.shape}")
    n_time, n_variables = x.shape
    if n_time <= maxlags:
        raise ValueError(f"Need T > p for VAR(p); got T={n_time}, p={maxlags}")

    fit = VAR(x).fit(maxlags=maxlags, trend=trend)
    if fit.k_ar != maxlags:
        raise RuntimeError(
            f"statsmodels fit produced k_ar={fit.k_ar}; expected {maxlags}"
        )

    # Statsmodels pvalues shape is (deterministic/exogenous rows + p*D, D),
    # with columns corresponding to target equations. The coefficients for
    # lag L and source j live at row k_trend + (L-1)*D + j.
    pvalues_params = np.asarray(fit.pvalues, dtype=float)
    coefs = np.asarray(fit.coefs, dtype=float)  # lag, target, source
    row_offset = int(fit.k_trend)

    selected_raw = np.ones((n_variables, n_variables), dtype=float)
    selected_lag = np.ones((n_variables, n_variables), dtype=np.uint8)
    selected_magnitude = np.zeros((n_variables, n_variables), dtype=float)

    for target in range(n_variables):
        for source in range(n_variables):
            candidate_p = []
            for lag_index in range(maxlags):
                parameter_row = row_offset + lag_index * n_variables + source
                p_value = pvalues_params[parameter_row, target]
                candidate_p.append(float(p_value))

            candidate_p = np.nan_to_num(
                np.asarray(candidate_p, dtype=float),
                nan=1.0,
                posinf=1.0,
                neginf=1.0,
            )
            best = int(np.argmin(candidate_p))
            selected_raw[target, source] = candidate_p[best]
            selected_lag[target, source] = best + 1
            selected_magnitude[target, source] = abs(
                coefs[best, target, source]
            )

    adjusted = adjust_pvalues(
        selected_raw,
        maxlags=maxlags,
        correction=pvalue_correction,
    )
    binary = (adjusted < alpha).astype(np.float32)
    return (
        binary,
        adjusted.astype(np.float32),
        selected_raw.astype(np.float32),
        selected_lag,
        selected_magnitude.astype(np.float32),
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run p-value-thresholded VAR(p) on one CausalDynamics experiment."
    )
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument(
        "--baseline-metrics",
        type=Path,
        required=True,
        help="baseline_metrics_per_system.csv from the matching experiment audit.",
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--cohort-exclude-methods",
        nargs="*",
        default=[],
        help="Optional baseline display names excluded from the cohort intersection.",
    )
    parser.add_argument("--max-systems", type=int, default=None)
    parser.add_argument("--max-trajectories", type=int, default=None)
    parser.add_argument("--maxlags", type=int, default=1)
    parser.add_argument("--trend", choices=["n", "c", "ct", "ctt"], default="n")
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.05,
        help="Edge threshold: emit 1 when adjusted p < alpha. Default: 0.05.",
    )
    parser.add_argument(
        "--pvalue-correction",
        choices=["none", "bonferroni_lags", "fdr_bh"],
        default="none",
        help=(
            "Correction after choosing the smallest coefficient p-value across lags. "
            "Default none; at p=1, none and bonferroni_lags are identical."
        ),
    )
    parser.add_argument(
        "--standardize",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Apply official CausalDynamics z-standardization.",
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.maxlags < 1:
        raise SystemExit("--maxlags must be >= 1")
    if not (0.0 < args.alpha < 1.0):
        raise SystemExit("--alpha must lie strictly between 0 and 1")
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

    experiment = args.data_dir.name
    print(f"Baseline-matched cohort for {experiment}: {len(files)} system file(s)")
    print("Baseline methods defining cohort: " + ", ".join(audited_methods))
    if args.cohort_exclude_methods:
        print("Excluded from cohort intersection: " + ", ".join(args.cohort_exclude_methods))

    cohort_manifest.insert(0, "experiment", experiment)
    cohort_manifest.to_csv(args.out / "selected_cohort_manifest.csv", index=False)

    if args.dry_run:
        return

    setting_name = (
        f"varsig_p{args.maxlags}_trend{args.trend}_alpha{args.alpha:g}"
        f"_{args.pvalue_correction}"
    )
    setting_dir = args.out / setting_name
    pred_dir = setting_dir / "predictions_binary_target_source"
    padj_dir = setting_dir / "pvalues_adjusted_target_source"
    praw_dir = setting_dir / "pvalues_raw_target_source"
    lag_dir = setting_dir / "selected_lags_target_source"
    magnitude_dir = setting_dir / "selected_abs_coefficients_target_source"

    rows: list[dict] = []
    for file_index, path in enumerate(files, start=1):
        print(f"[{file_index}/{len(files)}] {path.stem}", flush=True)
        timeseries, labels = load_causaldynamics_netcdf(
            path,
            standardize=args.standardize,
        )
        if args.max_trajectories is not None:
            timeseries = timeseries[:args.max_trajectories]

        binary_list: list[np.ndarray] = []
        adjusted_list: list[np.ndarray] = []
        raw_list: list[np.ndarray] = []
        lag_list: list[np.ndarray] = []
        magnitude_list: list[np.ndarray] = []
        failures = 0

        for trajectory in timeseries:
            try:
                binary, p_adjusted, p_raw, selected_lags, selected_magnitude = fit_var_significance_graph(
                    trajectory,
                    maxlags=args.maxlags,
                    trend=args.trend,
                    alpha=args.alpha,
                    pvalue_correction=args.pvalue_correction,
                )
            except Exception:
                failures += 1
                d = trajectory.shape[1]
                binary = np.zeros((d, d), dtype=np.float32)
                p_adjusted = np.ones((d, d), dtype=np.float32)
                p_raw = np.ones((d, d), dtype=np.float32)
                selected_lags = np.zeros((d, d), dtype=np.uint8)
                selected_magnitude = np.zeros((d, d), dtype=np.float32)

            binary_list.append(binary)
            adjusted_list.append(p_adjusted)
            raw_list.append(p_raw)
            lag_list.append(selected_lags)
            magnitude_list.append(selected_magnitude)

        predictions = np.asarray(binary_list, dtype=np.float32)
        p_adjusted_array = np.asarray(adjusted_list, dtype=np.float32)
        p_raw_array = np.asarray(raw_list, dtype=np.float32)
        selected_lags_array = np.asarray(lag_list, dtype=np.uint8)
        selected_magnitudes_array = np.asarray(magnitude_list, dtype=np.float32)
        scores = causal_dynamics_scores(predictions, labels, add_offdiagonal_metrics=True)

        for directory in [pred_dir, padj_dir, praw_dir, lag_dir, magnitude_dir]:
            (directory / experiment).mkdir(parents=True, exist_ok=True)

        np.save(pred_dir / experiment / f"{path.stem}.npy", predictions)
        np.save(padj_dir / experiment / f"{path.stem}.npy", p_adjusted_array)
        np.save(praw_dir / experiment / f"{path.stem}.npy", p_raw_array)
        np.save(lag_dir / experiment / f"{path.stem}.npy", selected_lags_array)
        np.save(
            magnitude_dir / experiment / f"{path.stem}.npy",
            selected_magnitudes_array,
        )

        rows.append(
            {
                "experiment": experiment,
                "system_id": path.stem,
                "input_file": str(path),
                "n_trajectories": int(timeseries.shape[0]),
                "n_time": int(timeseries.shape[1]),
                "n_variables": int(timeseries.shape[2]),
                "n_label_ones": int(labels.sum()),
                "predicted_edge_rate": float(predictions.mean()),
                "mean_raw_pvalue": float(p_raw_array.mean()),
                "mean_adjusted_pvalue": float(p_adjusted_array.mean()),
                "failed_trajectories": int(failures),
                **scores,
            }
        )

    metrics = pd.DataFrame(rows)
    metrics.to_csv(setting_dir / "metrics_per_system.csv", index=False)
    write_method_summary(metrics, setting_dir)

    complete = cohort_manifest.merge(metrics[["system_id"]], on="system_id", how="inner")
    complete.to_csv(setting_dir / "cohort_manifest.csv", index=False)

    save_json(
        setting_dir / "method_meta.json",
        {
            "method": "OLS VAR significance graph",
            "experiment": experiment,
            "data_dir": str(args.data_dir),
            "baseline_metrics": str(args.baseline_metrics),
            "baseline_methods_defining_cohort": audited_methods,
            "excluded_from_cohort_intersection": args.cohort_exclude_methods,
            "cohort_rule": "intersection of raw system IDs across required baseline outputs",
            "maxlags": int(args.maxlags),
            "trend": args.trend,
            "alpha": float(args.alpha),
            "pvalue_correction": args.pvalue_correction,
            "edge_rule": "edge[target,source] = 1[adjusted coefficient p-value < alpha]",
            "saved_continuous_diagnostic": "selected absolute VAR coefficient magnitude",
            "multi_lag_rule": "select coefficient lag with smallest raw p-value for each directed edge",
            "prediction_orientation": "target row, source column",
            "score_input": "binary final adjacency; AUROC/AUPRC include ties by design",
            "standardize": bool(args.standardize),
            "numpy_version": np.__version__,
            "statsmodels_version": statsmodels.__version__,
        },
    )

    print(f"Done. Summary: {setting_dir / 'metrics_summary_macro_over_systems.csv'}")


if __name__ == "__main__":
    main()
