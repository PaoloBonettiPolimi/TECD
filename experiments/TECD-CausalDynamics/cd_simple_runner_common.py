#!/usr/bin/env python3
"""
Shared utilities for fair CausalDynamics Simple-tier runners.

The key input is the baseline audit's `baseline_metrics_per_system.csv`.
For each condition, the helper derives the intersection of system IDs that
have stored results for every audited baseline. A new method using this cohort
is therefore evaluated on exactly the same system files as the comparison
baselines for that condition.

This module is imported by:
  - run_tefs_causaldynamics_matched.py
  - run_densevar_causaldynamics_matched.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterable, Optional, Sequence

import numpy as np
import pandas as pd
import xarray as xr
from sklearn.metrics import average_precision_score, roc_auc_score

OFFICIAL_METRICS = [
    "Joint_AUROC",
    "Individual_AUROC",
    "Null_AUROC",
    "Joint_AUPRC",
    "Individual_AUPRC",
    "Null_AUPRC",
    "Joint_SHD",
]

OFFDIAG_METRICS = [
    "Offdiag_Joint_AUROC",
    "Offdiag_Individual_AUROC",
    "Offdiag_Null_AUROC",
    "Offdiag_Joint_AUPRC",
    "Offdiag_Individual_AUPRC",
    "Offdiag_Null_AUPRC",
    "Offdiag_Joint_SHD",
]


def discover_conditions(simple_root: Path, requested: Optional[Sequence[str]]) -> list[Path]:
    simple_root = Path(simple_root)
    candidates = sorted(
        path
        for path in simple_root.glob("noise=*_confounder=*")
        if path.is_dir() and (path / "data").is_dir()
    )
    if requested:
        requested_set = set(requested)
        candidates = [path for path in candidates if path.name in requested_set]
        missing = requested_set - {path.name for path in candidates}
        if missing:
            raise FileNotFoundError(
                f"Requested condition(s) not found under {simple_root}: {sorted(missing)}"
            )
    if not candidates:
        raise FileNotFoundError(f"No CausalDynamics condition folders found under {simple_root}")
    return candidates


def _read_baseline_cohorts(
    baseline_metrics: Path,
    selected_conditions: Sequence[str],
) -> tuple[dict[str, set[str]], list[str]]:
    baseline_metrics = Path(baseline_metrics)
    if not baseline_metrics.exists():
        raise FileNotFoundError(
            f"Baseline audit file not found: {baseline_metrics}\n"
            "Expected the `baseline_metrics_per_system.csv` written by "
            "audit_causaldynamics_simple_baselines.py."
        )

    df = pd.read_csv(baseline_metrics)
    required_columns = {"condition", "method", "system_id"}
    missing = required_columns - set(df.columns)
    if missing:
        raise ValueError(
            f"{baseline_metrics} is missing required column(s): {sorted(missing)}"
        )

    audited_methods = sorted(df["method"].dropna().unique().tolist())
    if len(audited_methods) < 2:
        raise ValueError(
            "The audit file must contain at least two baseline methods to derive a common cohort."
        )

    cohorts: dict[str, set[str]] = {}
    for condition in selected_conditions:
        local = df.loc[df["condition"].eq(condition)]
        if local.empty:
            raise ValueError(
                f"Condition {condition!r} has no rows in baseline audit file {baseline_metrics}."
            )

        local_methods = set(local["method"].dropna().unique().tolist())
        missing_methods = set(audited_methods) - local_methods
        if missing_methods:
            raise ValueError(
                f"Condition {condition!r} lacks baseline method(s) in audit file: "
                f"{sorted(missing_methods)}"
            )

        by_method = [
            set(group["system_id"].dropna().astype(str))
            for _, group in local.groupby("method", sort=True)
        ]
        common = set.intersection(*by_method)
        if not common:
            raise ValueError(
                f"No common system IDs across all audited methods for {condition!r}."
            )
        cohorts[condition] = common

    return cohorts, audited_methods


def select_matched_system_files(
    *,
    simple_root: Path,
    conditions: Sequence[Path],
    baseline_metrics: Path,
    cross_condition_common: bool = False,
    max_systems: Optional[int] = None,
) -> tuple[dict[str, list[Path]], pd.DataFrame, list[str]]:
    """
    Select raw .nc files matching the audit-derived baseline-common cohort.

    `cross_condition_common=False` (default) is the fair head-to-head setting:
    each condition uses its own baseline-common set.

    `cross_condition_common=True` additionally intersects those condition-level
    cohorts across all selected conditions. Use it only for a fixed-system
    noise curve across multiple conditions.
    """
    condition_names = [path.name for path in conditions]
    cohorts, audited_methods = _read_baseline_cohorts(baseline_metrics, condition_names)

    if cross_condition_common:
        global_common = set.intersection(*(cohorts[name] for name in condition_names))
        if not global_common:
            raise ValueError(
                "No system IDs are common across all selected conditions after applying "
                "the baseline-common cohort restriction."
            )
        cohorts = {name: set(global_common) for name in condition_names}

    files_by_condition: dict[str, list[Path]] = {}
    manifest_rows: list[dict[str, object]] = []

    for condition in conditions:
        data_dir = condition / "data"
        available = {path.stem: path for path in data_dir.glob("*.nc")}
        selected_ids = sorted(cohorts[condition.name])

        absent_raw = sorted(set(selected_ids) - set(available))
        if absent_raw:
            raise FileNotFoundError(
                f"{condition.name}: audit cohort refers to raw file(s) absent from {data_dir}: "
                f"{absent_raw}"
            )

        files = [available[system_id] for system_id in selected_ids]
        if max_systems is not None:
            if max_systems < 1:
                raise ValueError("--max-systems must be a positive integer")
            files = files[:max_systems]

        files_by_condition[condition.name] = files
        for path in files:
            manifest_rows.append(
                {
                    "condition": condition.name,
                    "system_id": path.stem,
                    "input_file": str(path),
                    "cohort_rule": "intersection across all baseline methods in audit",
                    "cross_condition_common": bool(cross_condition_common),
                }
            )

    manifest = pd.DataFrame(manifest_rows)
    return files_by_condition, manifest, audited_methods


def load_simple_netcdf(path: Path, *, standardize: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """
    Load one CausalDynamics Simple-tier .nc file with the official evaluator's
    time-series orientation and batch/global standardization.

    Returns
    -------
    timeseries : ndarray, shape (trajectories, time, variables)
    labels : ndarray, shape (targets, sources)
    """
    try:
        with xr.open_dataset(path) as ds:
            if "time_series" not in ds or "adjacency_matrix" not in ds:
                raise KeyError(
                    f"{path} must contain time_series and adjacency_matrix; "
                    f"found {list(ds.data_vars)}"
                )

            raw = ds["time_series"].to_numpy()
            labels = ds["adjacency_matrix"].to_numpy().astype(int)
    except (ImportError, ValueError):
        # The downloaded .nc files are HDF5/NetCDF4. This fallback keeps the
        # runners usable in lightweight environments where xarray is present
        # but neither netCDF4 nor h5netcdf is installed.
        import h5py

        with h5py.File(path, "r") as handle:
            if "time_series" not in handle or "adjacency_matrix" not in handle:
                raise KeyError(
                    f"{path} must contain time_series and adjacency_matrix; "
                    f"found {list(handle.keys())}"
                )
            raw = np.asarray(handle["time_series"])
            labels = np.asarray(handle["adjacency_matrix"]).astype(int)

    # Match CausalDynamics eval.py for possible partially observed files.
    if raw.ndim == 4:
        raw = raw[..., 0]
    if raw.ndim != 3:
        raise ValueError(
            f"Expected Simple-tier time_series with shape (time, trajectory, variable), "
            f"got {raw.shape} in {path}"
        )

    timeseries = np.nan_to_num(
        raw, nan=0.0, posinf=0.0, neginf=0.0
    ).transpose(1, 0, 2)

    if labels.shape != (timeseries.shape[2], timeseries.shape[2]):
        raise ValueError(
            f"Label shape {labels.shape} incompatible with {timeseries.shape[2]} observed variables "
            f"in {path}"
        )

    if standardize:
        # Exact CausalDynamics eval.py convention: one mean/std per variable,
        # computed jointly over all trajectories and all time points in a system file.
        mean = timeseries.mean(axis=(0, 1), keepdims=True)
        std = timeseries.std(axis=(0, 1), keepdims=True)
        timeseries = (timeseries - mean) / (std + 1e-8)

    return timeseries.astype(float), labels


def _score_arrays(preds: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    """Score B x D x D predictions against one D x D label matrix."""
    preds = np.asarray(preds, dtype=float)
    labels = np.asarray(labels, dtype=int)

    if preds.ndim == 2:
        preds = preds[None, ...]
    if preds.ndim != 3:
        raise ValueError(f"Expected predictions shaped B x D x D, got {preds.shape}")
    if preds.shape[1:] != labels.shape:
        raise ValueError(
            f"Prediction/label shape mismatch: {preds.shape[1:]} versus {labels.shape}"
        )

    if np.all(labels == 0) or np.all(labels == 1):
        return {
            "Joint_AUROC": np.nan,
            "Individual_AUROC": np.nan,
            "Null_AUROC": np.nan,
            "Joint_AUPRC": np.nan,
            "Individual_AUPRC": np.nan,
            "Null_AUPRC": np.nan,
            "Joint_SHD": np.nan,
        }

    repeated_labels = np.repeat(labels[None, ...], preds.shape[0], axis=0)

    individual_auroc = [
        roc_auc_score(repeated_labels[idx].ravel(), preds[idx].ravel())
        for idx in range(preds.shape[0])
    ]
    individual_auprc = [
        average_precision_score(repeated_labels[idx].ravel(), preds[idx].ravel())
        for idx in range(preds.shape[0])
    ]

    y_true = repeated_labels.ravel()
    y_score = preds.ravel()

    return {
        "Joint_AUROC": float(roc_auc_score(y_true, y_score)),
        "Individual_AUROC": float(np.mean(individual_auroc)),
        "Null_AUROC": float(roc_auc_score(y_true, np.zeros_like(y_score))),
        "Joint_AUPRC": float(average_precision_score(y_true, y_score)),
        "Individual_AUPRC": float(np.mean(individual_auprc)),
        "Null_AUPRC": float(average_precision_score(y_true, np.zeros_like(y_score))),
        "Joint_SHD": float(
            np.sum(np.abs((preds >= 0.5).astype(int) - repeated_labels))
        ),
    }


def causal_dynamics_scores(
    preds: np.ndarray,
    labels: np.ndarray,
    *,
    add_offdiagonal_metrics: bool = True,
) -> dict[str, float]:
    """
    Return official CausalDynamics metrics plus optional off-diagonal-only
    diagnostics. Official metrics include the diagonal, exactly like the
    benchmark's score.py.
    """
    output = _score_arrays(preds, labels)

    if not add_offdiagonal_metrics:
        return output

    preds_arr = np.asarray(preds, dtype=float)
    if preds_arr.ndim == 2:
        preds_arr = preds_arr[None, ...]
    labels_arr = np.asarray(labels, dtype=int)

    offdiag_mask = ~np.eye(labels_arr.shape[0], dtype=bool)
    offdiag_preds = preds_arr[:, offdiag_mask].reshape(preds_arr.shape[0], -1)
    offdiag_labels = labels_arr[offdiag_mask]

    if np.all(offdiag_labels == 0) or np.all(offdiag_labels == 1):
        offdiag = {
            "Joint_AUROC": np.nan,
            "Individual_AUROC": np.nan,
            "Null_AUROC": np.nan,
            "Joint_AUPRC": np.nan,
            "Individual_AUPRC": np.nan,
            "Null_AUPRC": np.nan,
            "Joint_SHD": np.nan,
        }
    else:
        repeated = np.repeat(offdiag_labels[None, :], offdiag_preds.shape[0], axis=0)
        individual_auroc = [
            roc_auc_score(repeated[idx], offdiag_preds[idx])
            for idx in range(offdiag_preds.shape[0])
        ]
        individual_auprc = [
            average_precision_score(repeated[idx], offdiag_preds[idx])
            for idx in range(offdiag_preds.shape[0])
        ]
        y_true = repeated.ravel()
        y_score = offdiag_preds.ravel()
        offdiag = {
            "Joint_AUROC": float(roc_auc_score(y_true, y_score)),
            "Individual_AUROC": float(np.mean(individual_auroc)),
            "Null_AUROC": float(roc_auc_score(y_true, np.zeros_like(y_score))),
            "Joint_AUPRC": float(average_precision_score(y_true, y_score)),
            "Individual_AUPRC": float(np.mean(individual_auprc)),
            "Null_AUPRC": float(average_precision_score(y_true, np.zeros_like(y_score))),
            "Joint_SHD": float(
                np.sum(np.abs((offdiag_preds >= 0.5).astype(int) - repeated))
            ),
        }

    output.update({f"Offdiag_{key}": value for key, value in offdiag.items()})
    return output


def save_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def write_method_summaries(metrics: pd.DataFrame, setting_dir: Path) -> None:
    """
    Save per-condition macro means across system files.

    This is intentionally the same aggregation level as the audit: first score
    all trajectories jointly within each system file, then average each metric
    across the selected system files in a condition.
    """
    metric_cols = [col for col in OFFICIAL_METRICS + OFFDIAG_METRICS if col in metrics.columns]
    summary = metrics.groupby("condition", as_index=False)[metric_cols].mean()
    counts = (
        metrics.groupby("condition", as_index=False)
        .size()
        .rename(columns={"size": "n_systems"})
    )
    summary = summary.merge(counts, on="condition", how="left")
    summary.to_csv(setting_dir / "metrics_summary_macro_over_systems.csv", index=False)
