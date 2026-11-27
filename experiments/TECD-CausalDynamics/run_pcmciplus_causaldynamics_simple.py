#!/usr/bin/env python3
"""
Replicate the CausalDynamics PCMCI+ baseline on one Simple-tier condition.

This script intentionally mirrors the public CausalDynamics baseline code:

  1. Load every .nc file from <experiment-dir>/data.
  2. Read `time_series` with raw shape (time, trajectory, variable).
  3. Reorder it to (trajectory, time, variable).
  4. Replace missing values with zero and z-standardize each variable jointly
     over all trajectories and time points in that system file.
  5. For every trajectory independently, run Tigramite PCMCI+ with
       - ParCorr(significance="analytic")
       - tau_min = tau_max = 1 by default
       - pc_alpha = 0.01 by default
  6. Convert the final-lag p-values to a binary adjacency matrix:
       adjacency[target, source] = (p_value[target, source, lag=1] < pc_alpha)
  7. Score the batch with the same CausalDynamics convention: include the
     diagonal and average each system's metrics over its trajectories. The
     final experiment-level result is the arithmetic mean over system files.

The output is designed for validation, not CauseMe submission:

  <out>/
    config.json
    metrics_per_system.csv
    metrics_summary.csv
    predictions/<system>.npz
    eval/pcmciplus_reproduced/<system>.nc
    errors.csv
    comparison_to_reference.csv              (when available)
    comparison_summary_to_reference.csv      (when available)

Important:
- This reproduces the *CausalDynamics PCMCI+ baseline*, which outputs a
  binary graph, not a continuous confidence score. AUROC/AUPRC therefore
  arise from ties between predicted 0 and predicted 1 values.
- The public baseline uses tau_min=tau_max rather than searching all lags up
  to tau_max. For the Simple tier default, this is exactly one lag.
- The table's Simple/Default configuration is:
      noise=0.00_confounder=False
  and the published notebook sets tau_max=1 and pc_alpha=0.01.

Example smoke test:
  python run_pcmciplus_causaldynamics_simple.py \
      --experiment-dir data/simple/noise=0.00_confounder=False \
      --out results_pcmciplus_smoke \
      --max-systems 1

Full default-condition replication:
  python run_pcmciplus_causaldynamics_simple.py \
      --experiment-dir data/simple/noise=0.00_confounder=False \
      --out results_pcmciplus_default \
      --compare-reference

Requirements (recommended clean environment):
  python 3.10
  pip install "numpy<2" pandas xarray netcdf4 scikit-learn "tigramite>=5.2.7.0"
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import traceback
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xarray as xr
from sklearn.metrics import average_precision_score, roc_auc_score

try:
    import tigramite
    from tigramite import data_processing as pp
    from tigramite.independence_tests.parcorr import ParCorr
    from tigramite.pcmci import PCMCI
except ImportError as exc:  # Clear actionable error rather than an opaque stacktrace.
    raise SystemExit(
        "Tigramite is required. Install it with:\n"
        '  pip install "tigramite>=5.2.7.0"\n\n'
        "For the closest CausalDynamics environment also use Python 3.10 and numpy<2."
    ) from exc


METRIC_COLUMNS = [
    "Joint_AUROC",
    "Individual_AUROC",
    "Null_AUROC",
    "Joint_AUPRC",
    "Individual_AUPRC",
    "Null_AUPRC",
    "Joint_SHD",
]


@dataclass(frozen=True)
class PCMCIConfig:
    tau_max: int
    pc_alpha: float
    standardize: bool
    safe_failures: bool


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Replicate the CausalDynamics Simple-tier PCMCI+ baseline."
    )
    parser.add_argument(
        "--experiment-dir",
        type=Path,
        required=True,
        help=(
            "One CausalDynamics condition folder containing a data/ subfolder, e.g. "
            "data/simple/noise=0.00_confounder=False"
        ),
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Directory in which to write predictions, per-system metrics, and summaries.",
    )
    parser.add_argument(
        "--tau-max",
        type=int,
        default=1,
        help=(
            "Fixed lag evaluated by the CausalDynamics PCMCI+ wrapper. "
            "Default: 1. This script sets tau_min=tau_max."
        ),
    )
    parser.add_argument(
        "--pc-alpha",
        type=float,
        default=0.01,
        help=(
            "Significance threshold for the binary p-value graph. Default: 0.01, "
            "matching the CausalDynamics evaluation notebook."
        ),
    )
    parser.add_argument(
        "--max-systems",
        type=int,
        default=None,
        help="Optional number of .nc system files to process for a smoke test.",
    )
    parser.add_argument(
        "--system-glob",
        default="*.nc",
        help="File pattern inside <experiment-dir>/data. Default: *.nc.",
    )
    parser.add_argument(
        "--no-standardize",
        action="store_true",
        help=(
            "Disable global z-standardization. Do not use this when reproducing "
            "the official CausalDynamics baseline."
        ),
    )
    parser.add_argument(
        "--fail-fast",
        action="store_true",
        help=(
            "Stop on the first failed trajectory instead of following the official "
            "safe-evaluation behavior of substituting a zero graph."
        ),
    )
    parser.add_argument(
        "--compare-reference",
        action="store_true",
        help=(
            "Compare per-system metrics with any existing official files in "
            "<experiment-dir>/eval/pcmciplus/."
        ),
    )
    parser.add_argument(
        "--verbosity",
        type=int,
        default=0,
        help="Tigramite verbosity passed to PCMCI. Default: 0.",
    )
    return parser.parse_args()


def load_causaldynamics_simple(path: Path, *, standardize: bool) -> tuple[np.ndarray, np.ndarray]:
    """Load one Simple-tier system exactly as the public evaluator does.

    Returns
    -------
    trajectories : ndarray, shape (n_trajectories, T, D)
    adjacency    : ndarray, shape (D, D), target rows × source columns
    """
    with xr.open_dataset(path) as ds:
        if "time_series" not in ds:
            raise KeyError(f"{path} has no 'time_series'. Available: {list(ds.data_vars)}")
        if "adjacency_matrix" not in ds:
            raise KeyError(
                f"{path} has no 'adjacency_matrix'. Available: {list(ds.data_vars)}"
            )

        raw = ds["time_series"].to_numpy()
        adjacency = np.asarray(ds["adjacency_matrix"].to_numpy())

    # Exact public evaluator behavior for partially observed/multi-dimensional data.
    if raw.ndim == 4:
        raw = raw[..., 0]

    if raw.ndim != 3:
        raise ValueError(
            f"Expected Simple-tier time_series with 3 dimensions (time, trajectory, variable), "
            f"received shape {raw.shape} in {path}."
        )

    # Public evaluation code: time x trajectory x variable -> trajectory x time x variable.
    trajectories = raw.transpose(1, 0, 2).astype(float, copy=False)
    trajectories = np.nan_to_num(trajectories)

    if standardize:
        trajectories = (
            trajectories - trajectories.mean(axis=(0, 1), keepdims=True)
        ) / (trajectories.std(axis=(0, 1), keepdims=True) + 1e-8)

    if adjacency.ndim != 2 or adjacency.shape[0] != adjacency.shape[1]:
        raise ValueError(f"Expected square adjacency matrix, got {adjacency.shape} in {path}.")
    if trajectories.shape[-1] != adjacency.shape[0]:
        raise ValueError(
            f"Variable count mismatch in {path}: trajectories have D={trajectories.shape[-1]}, "
            f"adjacency is {adjacency.shape}."
        )

    return trajectories, adjacency.astype(int, copy=False)


def run_pcmciplus_trajectory(
    x: np.ndarray,
    *,
    tau_max: int,
    pc_alpha: float,
    verbosity: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Run the public CausalDynamics PCMCI+ wrapper on one trajectory.

    The public code deliberately sets tau_min=tau_max. Therefore, with the
    default tau_max=1 it tests exactly the lag-1 graph. The p-value matrix is
    indexed [target, source, lag], so it already matches CausalDynamics labels.
    """
    estimator = PCMCI(
        dataframe=pp.DataFrame(x),
        cond_ind_test=ParCorr(significance="analytic"),
        verbosity=verbosity,
    )
    results = estimator.run_pcmciplus(
        tau_min=tau_max,
        tau_max=tau_max,
        pc_alpha=pc_alpha,
    )

    p_matrix = np.asarray(results["p_matrix"], dtype=float)
    if p_matrix.ndim != 3:
        raise ValueError(f"Expected p_matrix with 3 dimensions, got {p_matrix.shape}.")

    # The official wrapper selects the final lag plane with [..., -1].
    p_at_fixed_lag = p_matrix[..., -1]
    binary_adjacency = p_at_fixed_lag < pc_alpha

    return binary_adjacency.astype(np.uint8), p_at_fixed_lag.astype(np.float64)


def official_score(preds: np.ndarray, labs: np.ndarray) -> dict[str, float]:
    """Exact numerical counterpart of causaldynamics.score.score().

    This intentionally includes diagonal/self-links and reports both:
    - Individual: mean of trajectory-wise metrics;
    - Joint: one metric after flattening all trajectories.
    """
    preds = np.asarray(preds)
    labs = np.asarray(labs)

    if preds.ndim == 2:
        preds = np.expand_dims(preds, axis=0)
    if preds.ndim != 3:
        raise ValueError(f"Expected predictions (batch, D, D), got {preds.shape}.")

    n_batch, _, _ = preds.shape
    repeated_labs = np.repeat(np.expand_dims(labs, axis=0), n_batch, axis=0)

    individual_auroc = []
    individual_auprc = []
    for i in range(n_batch):
        y_true = repeated_labs[i].flatten()
        y_score = preds[i].flatten()
        individual_auroc.append(roc_auc_score(y_true=y_true, y_score=y_score))
        individual_auprc.append(average_precision_score(y_true=y_true, y_score=y_score))

    y_true_joint = repeated_labs.flatten()
    y_score_joint = preds.flatten()

    return {
        "Joint_AUROC": float(roc_auc_score(y_true_joint, y_score_joint)),
        "Individual_AUROC": float(np.mean(individual_auroc)),
        "Null_AUROC": float(roc_auc_score(y_true_joint, np.zeros_like(y_score_joint))),
        "Joint_AUPRC": float(average_precision_score(y_true_joint, y_score_joint)),
        "Individual_AUPRC": float(np.mean(individual_auprc)),
        "Null_AUPRC": float(average_precision_score(y_true_joint, np.zeros_like(y_score_joint))),
        "Joint_SHD": float(
            np.sum(np.abs((y_score_joint >= 0.5).astype(int) - y_true_joint.astype(int)))
        ),
    }


def save_system_metrics_netcdf(path: Path, metrics: dict[str, float], *, description: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ds = xr.Dataset(
        data_vars={metric: float(value) for metric, value in metrics.items()},
        attrs={"description": description},
    )
    ds.to_netcdf(path)


def maybe_read_reference_metrics(reference_path: Path) -> dict[str, float] | None:
    if not reference_path.exists():
        return None
    with xr.open_dataset(reference_path) as ds:
        return {key: float(ds[key].item()) for key in METRIC_COLUMNS if key in ds}


def main() -> None:
    args = parse_args()
    if args.tau_max < 1:
        raise SystemExit("--tau-max must be >= 1.")
    if not (0.0 < args.pc_alpha < 1.0):
        raise SystemExit("--pc-alpha must lie strictly between 0 and 1.")

    experiment_dir = args.experiment_dir.expanduser().resolve()
    data_dir = experiment_dir / "data"
    if not data_dir.is_dir():
        raise SystemExit(
            f"Expected a data/ subfolder under {experiment_dir}.\n"
            "Example: data/simple/noise=0.00_confounder=False"
        )

    files = sorted(data_dir.glob(args.system_glob))
    if not files:
        raise SystemExit(f"No files matching {args.system_glob!r} under {data_dir}.")
    if args.max_systems is not None:
        if args.max_systems < 1:
            raise SystemExit("--max-systems must be positive.")
        files = files[: args.max_systems]

    out = args.out.expanduser().resolve()
    predictions_dir = out / "predictions"
    eval_dir = out / "eval" / "pcmciplus_reproduced"
    out.mkdir(parents=True, exist_ok=True)

    config = PCMCIConfig(
        tau_max=args.tau_max,
        pc_alpha=args.pc_alpha,
        standardize=not args.no_standardize,
        safe_failures=not args.fail_fast,
    )
    config_record: dict[str, Any] = {
        **asdict(config),
        "experiment_dir": str(experiment_dir),
        "n_system_files_requested": len(files),
        "system_glob": args.system_glob,
        "python": sys.version,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "xarray": xr.__version__,
        "tigramite": getattr(tigramite, "__version__", "unknown"),
        "implementation": (
            "Tigramite PCMCI+ with ParCorr(significance='analytic'); "
            "tau_min=tau_max; binary adjacency=p_matrix[..., -1] < pc_alpha"
        ),
    }
    (out / "config.json").write_text(json.dumps(config_record, indent=2), encoding="utf-8")

    print(f"Experiment: {experiment_dir}")
    print(f"Systems: {len(files)}")
    print(f"PCMCI+: tau_min=tau_max={args.tau_max}, pc_alpha={args.pc_alpha}")
    print(f"Global trajectory/time z-standardization: {not args.no_standardize}")
    print(f"Output: {out}")

    per_system_records: list[dict[str, Any]] = []
    error_records: list[dict[str, Any]] = []
    comparison_records: list[dict[str, Any]] = []

    reference_dir = experiment_dir / "eval" / "pcmciplus"

    for system_number, path in enumerate(files, start=1):
        print(f"[{system_number}/{len(files)}] {path.name}", flush=True)

        try:
            trajectories, adjacency = load_causaldynamics_simple(
                path, standardize=not args.no_standardize
            )
        except Exception as exc:
            if args.fail_fast:
                raise
            error_records.append(
                {
                    "system_id": path.stem,
                    "trajectory": None,
                    "stage": "load",
                    "error": repr(exc),
                    "traceback": traceback.format_exc(),
                }
            )
            print(f"  load failed; skipping: {exc}", flush=True)
            continue

        # Match the official evaluator: systems with a singular truth graph are skipped.
        #if np.all(adjacency == 1) or np.all(adjacency == 0):
        #    print("  skipped: ground truth is all ones or all zeros", flush=True)
        #    continue

        binary_predictions: list[np.ndarray] = []
        pvalue_predictions: list[np.ndarray] = []
        n_failed = 0

        for trajectory_idx, trajectory in enumerate(trajectories):
            try:
                binary, pvals = run_pcmciplus_trajectory(
                    trajectory,
                    tau_max=args.tau_max,
                    pc_alpha=args.pc_alpha,
                    verbosity=args.verbosity,
                )
                if binary.shape != adjacency.shape:
                    raise ValueError(
                        f"Prediction shape {binary.shape} does not match adjacency {adjacency.shape}."
                    )
                binary_predictions.append(binary)
                pvalue_predictions.append(pvals)
            except Exception as exc:
                if args.fail_fast:
                    raise
                n_failed += 1
                error_records.append(
                    {
                        "system_id": path.stem,
                        "trajectory": trajectory_idx,
                        "stage": "pcmci_plus",
                        "error": repr(exc),
                        "traceback": traceback.format_exc(),
                    }
                )
                # Exact official safe-run policy: substitute a zero graph.
                binary_predictions.append(np.zeros_like(adjacency, dtype=np.uint8))
                pvalue_predictions.append(np.ones_like(adjacency, dtype=float))

        binary_stack = np.asarray(binary_predictions, dtype=np.uint8)
        pvalue_stack = np.asarray(pvalue_predictions, dtype=float)

        try:
            metrics = official_score(binary_stack, adjacency)
        except Exception as exc:
            if args.fail_fast:
                raise
            error_records.append(
                {
                    "system_id": path.stem,
                    "trajectory": None,
                    "stage": "score",
                    "error": repr(exc),
                    "traceback": traceback.format_exc(),
                }
            )
            # Match official safe scoring: a batch of zero graphs.
            binary_stack = np.zeros(
                (trajectories.shape[0], *adjacency.shape), dtype=np.uint8
            )
            pvalue_stack = np.ones_like(binary_stack, dtype=float)
            metrics = official_score(binary_stack, adjacency)

        predictions_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            predictions_dir / f"{path.stem}.npz",
            binary_adjacency_target_by_source=binary_stack,
            pvalues_target_by_source=pvalue_stack,
            ground_truth_target_by_source=adjacency,
        )

        save_system_metrics_netcdf(
            eval_dir / f"{path.stem}.nc",
            metrics,
            description="CausalDynamics PCMCI+ replication",
        )

        row: dict[str, Any] = {
            "system_id": path.stem,
            "input_file": str(path),
            "n_trajectories": int(trajectories.shape[0]),
            "n_timepoints": int(trajectories.shape[1]),
            "n_variables": int(trajectories.shape[2]),
            "n_failed_trajectories": n_failed,
            **metrics,
        }
        per_system_records.append(row)

        if args.compare_reference:
            reference_metrics = maybe_read_reference_metrics(reference_dir / f"{path.stem}.nc")
            if reference_metrics is not None:
                comparison_row: dict[str, Any] = {"system_id": path.stem}
                for metric in METRIC_COLUMNS:
                    reproduced = metrics.get(metric, np.nan)
                    reference = reference_metrics.get(metric, np.nan)
                    comparison_row[f"reproduced_{metric}"] = reproduced
                    comparison_row[f"reference_{metric}"] = reference
                    comparison_row[f"delta_{metric}"] = reproduced - reference
                comparison_records.append(comparison_row)

    metrics_df = pd.DataFrame(per_system_records)
    metrics_df.to_csv(out / "metrics_per_system.csv", index=False)

    if metrics_df.empty:
        raise SystemExit("No systems were successfully evaluated. See errors.csv for diagnostics.")

    summary_metrics = metrics_df[METRIC_COLUMNS].mean(numeric_only=True).to_dict()
    summary = {
        "n_systems": int(len(metrics_df)),
        "n_trajectories_total": int(metrics_df["n_trajectories"].sum()),
        "n_failed_trajectories_total": int(metrics_df["n_failed_trajectories"].sum()),
        **summary_metrics,
    }
    pd.DataFrame([summary]).to_csv(out / "metrics_summary.csv", index=False)

    if error_records:
        pd.DataFrame(error_records).to_csv(out / "errors.csv", index=False)

    if comparison_records:
        comparison_df = pd.DataFrame(comparison_records)
        comparison_df.to_csv(out / "comparison_to_reference.csv", index=False)
        delta_cols = [column for column in comparison_df.columns if column.startswith("delta_")]
        comparison_summary = comparison_df[delta_cols].mean(numeric_only=True).to_dict()
        comparison_summary["n_systems_compared"] = int(len(comparison_df))
        pd.DataFrame([comparison_summary]).to_csv(
            out / "comparison_summary_to_reference.csv", index=False
        )

    print("\nExperiment-level mean across system files:")
    for metric in METRIC_COLUMNS:
        print(f"  {metric:18s} {summary[metric]:.6f}")
    print(f"  systems              {summary['n_systems']}")
    print(f"  trajectories         {summary['n_trajectories_total']}")
    print(f"  failed trajectories  {summary['n_failed_trajectories_total']}")

    if comparison_records:
        print("\nMean reproduced - reference differences:")
        comparison_summary = pd.read_csv(out / "comparison_summary_to_reference.csv").iloc[0]
        for metric in METRIC_COLUMNS:
            print(f"  delta_{metric:12s} {comparison_summary[f'delta_{metric}']:.6g}")


if __name__ == "__main__":
    main()
