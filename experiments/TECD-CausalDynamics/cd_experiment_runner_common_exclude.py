#!/usr/bin/env python3
"""
Shared utilities for CausalDynamics experiment-level runners.

Unlike the Simple tier, climate experiments are separate experiment folders,
for example:

  data/climate/coupled_atmos_ocean/
  data/climate/coupled_enso/

Each folder must contain:
  data/*.nc
  eval/<baseline>/*.nc     (optional for method runs, required for matched cohort)

The loader deliberately follows the official CausalDynamics eval.py:
- time_series: (time, trajectory, variable) -> (trajectory, time, variable)
- if a fourth component dimension exists, use component 0
- replace NaN/inf with zero
- z-standardize over trajectory and time jointly within each system file
- use adjacency_matrix_summary when present; otherwise adjacency_matrix
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Optional, Sequence

import numpy as np
import pandas as pd
import xarray as xr
from sklearn.metrics import average_precision_score, roc_auc_score

BASELINE_METHODS = {
    "pcmciplus": "PCMCI+",
    "fpcmci": "F-PCMCI",
    "varlingam": "VARLiNGAM",
    "dynotears": "DYNOTEARS",
    "ngc_lstm": "NGC",
    "tsci": "TSCI",
    "cutsplus": "CUTS+",
    "rcd": "RCD",
    "grasp": "GRaSP",
    "tcdf": "TCDF",
}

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


def discover_system_files(data_dir: Path) -> list[Path]:
    data_dir = Path(data_dir).expanduser().resolve()
    files = sorted((data_dir / "data").glob("*.nc"))
    if not files:
        raise FileNotFoundError(f"No .nc files found under {data_dir / 'data'}")
    return files


def load_causaldynamics_netcdf(
    path: Path,
    *,
    standardize: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Load one CausalDynamics system according to official eval.py semantics."""
    path = Path(path)
    try:
        with xr.open_dataset(path) as ds:
            if "time_series" not in ds:
                raise KeyError(f"{path} does not contain time_series")
            raw = ds["time_series"].to_numpy()
            if "adjacency_matrix_summary" in ds:
                labels = ds["adjacency_matrix_summary"].to_numpy().astype(int)
                label_name = "adjacency_matrix_summary"
            elif "adjacency_matrix" in ds:
                labels = ds["adjacency_matrix"].to_numpy().astype(int)
                label_name = "adjacency_matrix"
            else:
                raise KeyError(
                    f"{path} contains neither adjacency_matrix_summary nor adjacency_matrix"
                )
    except (ImportError, ValueError):
        import h5py
        with h5py.File(path, "r") as handle:
            if "time_series" not in handle:
                raise KeyError(f"{path} does not contain time_series")
            raw = np.asarray(handle["time_series"])
            if "adjacency_matrix_summary" in handle:
                labels = np.asarray(handle["adjacency_matrix_summary"]).astype(int)
                label_name = "adjacency_matrix_summary"
            elif "adjacency_matrix" in handle:
                labels = np.asarray(handle["adjacency_matrix"]).astype(int)
                label_name = "adjacency_matrix"
            else:
                raise KeyError(
                    f"{path} contains neither adjacency_matrix_summary nor adjacency_matrix"
                )

    if raw.ndim == 4:
        raw = raw[..., 0]
    if raw.ndim != 3:
        raise ValueError(
            f"Expected time_series shaped (time, trajectory, variable) or 4D, got {raw.shape}."
        )

    series = np.nan_to_num(raw, nan=0.0, posinf=0.0, neginf=0.0).transpose(1, 0, 2)
    if labels.shape != (series.shape[-1], series.shape[-1]):
        raise ValueError(
            f"Labels in {path} ({label_name}, shape={labels.shape}) do not match "
            f"the observed variable dimension D={series.shape[-1]}."
        )

    if standardize:
        series = (series - series.mean(axis=(0, 1), keepdims=True)) / (
            series.std(axis=(0, 1), keepdims=True) + 1e-8
        )
    return series.astype(float), labels


def select_experiment_matched_files(
    *,
    data_dir: Path,
    baseline_metrics: Path,
    max_systems: Optional[int] = None,
    exclude_methods: Optional[Sequence[str]] = None,
) -> tuple[list[Path], pd.DataFrame, list[str]]:
    """
    Restrict a method run to raw data files that have a result for every
    baseline recorded in an experiment-level audit.
    """
    data_dir = Path(data_dir).expanduser().resolve()
    baseline_metrics = Path(baseline_metrics).expanduser().resolve()
    if not baseline_metrics.exists():
        raise FileNotFoundError(f"Baseline metrics file not found: {baseline_metrics}")

    df = pd.read_csv(baseline_metrics)
    required = {"method", "system_id"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Baseline metrics is missing columns: {sorted(missing)}")

    all_expected = set(BASELINE_METHODS.values())
    excluded = set(exclude_methods or [])
    unknown_exclusions = excluded - all_expected
    if unknown_exclusions:
        raise ValueError(
            f"Unknown excluded baseline method(s): {sorted(unknown_exclusions)}. "
            f"Choose from {sorted(all_expected)}"
        )
    required_methods = all_expected - excluded
    if not required_methods:
        raise ValueError("At least one baseline method must remain in the cohort definition.")

    methods_present = set(df["method"].dropna().astype(str).unique())
    missing_expected = required_methods - methods_present
    if missing_expected:
        raise ValueError(
            "The audit does not contain all baseline methods required for this cohort: "
            f"{sorted(missing_expected)}"
        )

    df = df[df["method"].isin(required_methods)].copy()
    system_sets = [
        set(group["system_id"].dropna().astype(str))
        for _, group in df.groupby("method", sort=True)
    ]
    common_ids = set.intersection(*system_sets)
    if not common_ids:
        raise ValueError(
            "No common system IDs across the baselines required for this cohort."
        )

    available = {path.stem: path for path in discover_system_files(data_dir)}
    unknown = sorted(common_ids - set(available))
    if unknown:
        raise FileNotFoundError(
            "Audit cohort contains system IDs absent from the current data folder: "
            f"{unknown}"
        )

    files = [available[sid] for sid in sorted(common_ids)]
    if max_systems is not None:
        if max_systems < 1:
            raise ValueError("--max-systems must be >= 1")
        files = files[:max_systems]

    manifest = pd.DataFrame(
        {
            "system_id": [path.stem for path in files],
            "input_file": [str(path) for path in files],
            "cohort_rule": (
                "intersection across required audited CausalDynamics baselines; "
                f"excluded={sorted(excluded)}"
            ),
        }
    )
    return files, manifest, sorted(required_methods)


def _score(preds: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    preds = np.asarray(preds, dtype=float)
    labels = np.asarray(labels, dtype=int)
    if preds.ndim == 2:
        preds = preds[None, ...]
    if preds.ndim != 3 or preds.shape[1:] != labels.shape:
        raise ValueError(f"Expected BxDxD predictions matching labels; got {preds.shape} and {labels.shape}")

    if np.all(labels == 0) or np.all(labels == 1):
        return {metric: np.nan for metric in OFFICIAL_METRICS}

    labels_repeated = np.repeat(labels[None], preds.shape[0], axis=0)
    individual_auroc = [
        roc_auc_score(labels_repeated[idx].ravel(), preds[idx].ravel())
        for idx in range(preds.shape[0])
    ]
    individual_auprc = [
        average_precision_score(labels_repeated[idx].ravel(), preds[idx].ravel())
        for idx in range(preds.shape[0])
    ]
    y_true = labels_repeated.ravel()
    y_score = preds.ravel()
    return {
        "Joint_AUROC": float(roc_auc_score(y_true, y_score)),
        "Individual_AUROC": float(np.mean(individual_auroc)),
        "Null_AUROC": float(roc_auc_score(y_true, np.zeros_like(y_score))),
        "Joint_AUPRC": float(average_precision_score(y_true, y_score)),
        "Individual_AUPRC": float(np.mean(individual_auprc)),
        "Null_AUPRC": float(average_precision_score(y_true, np.zeros_like(y_score))),
        "Joint_SHD": float(np.sum(np.abs((preds >= 0.5).astype(int) - labels_repeated))),
    }


def causal_dynamics_scores(
    preds: np.ndarray,
    labels: np.ndarray,
    *,
    add_offdiagonal_metrics: bool = True,
) -> dict[str, float]:
    """Official CausalDynamics metrics plus off-diagonal diagnostics."""
    output = _score(preds, labels)
    if not add_offdiagonal_metrics:
        return output

    preds_arr = np.asarray(preds, dtype=float)
    if preds_arr.ndim == 2:
        preds_arr = preds_arr[None]
    mask = ~np.eye(labels.shape[0], dtype=bool)
    off_preds = preds_arr[:, mask].reshape(preds_arr.shape[0], -1)
    off_labels = labels[mask]
    if np.all(off_labels == 0) or np.all(off_labels == 1):
        off = {metric: np.nan for metric in OFFICIAL_METRICS}
    else:
        repeated = np.repeat(off_labels[None], off_preds.shape[0], axis=0)
        ind_auc = [
            roc_auc_score(repeated[i], off_preds[i])
            for i in range(off_preds.shape[0])
        ]
        ind_pr = [
            average_precision_score(repeated[i], off_preds[i])
            for i in range(off_preds.shape[0])
        ]
        y_true = repeated.ravel()
        y_score = off_preds.ravel()
        off = {
            "Joint_AUROC": float(roc_auc_score(y_true, y_score)),
            "Individual_AUROC": float(np.mean(ind_auc)),
            "Null_AUROC": float(roc_auc_score(y_true, np.zeros_like(y_score))),
            "Joint_AUPRC": float(average_precision_score(y_true, y_score)),
            "Individual_AUPRC": float(np.mean(ind_pr)),
            "Null_AUPRC": float(average_precision_score(y_true, np.zeros_like(y_score))),
            "Joint_SHD": float(np.sum(np.abs((off_preds >= 0.5).astype(int) - repeated))),
        }
    output.update({f"Offdiag_{key}": value for key, value in off.items()})
    return output


def write_method_summary(metrics: pd.DataFrame, output_dir: Path) -> None:
    cols = [name for name in OFFICIAL_METRICS + OFFDIAG_METRICS if name in metrics.columns]
    summary = metrics[cols].mean(axis=0).to_frame().T
    summary.insert(0, "n_systems", len(metrics))
    summary.to_csv(output_dir / "metrics_summary_macro_over_systems.csv", index=False)


def save_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
