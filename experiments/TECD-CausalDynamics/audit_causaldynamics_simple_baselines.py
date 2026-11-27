#!/usr/bin/env python3
"""
Audit the precomputed CausalDynamics Simple-tier baseline results.

This script does NOT re-run PCMCI+, F-PCMCI, VARLiNGAM, DYNOTEARS, NGC, TSCI,
CUTS+, RCD, GRaSP, or TCDF. It reproduces the score aggregation used by the
downloaded benchmark release by reading the scalar metrics already stored in:

    <simple-root>/<condition>/eval/<method>/<system>.nc

Why run this first?
-------------------
The current downloaded CausalDynamics release may not be identical to the
cohort/version used for the paper's rounded Table 2. This audit tells you:

  1. the current-release score for every supplied baseline;
  2. how many system files each method actually evaluated;
  3. whether all methods use the same system cohort;
  4. the exact discrepancy between current local results and Table 2's
     Simple/Default values.

It writes:
  baseline_metrics_per_system.csv
  baseline_summary_as_released.csv
  baseline_summary_common_systems.csv
  simple_default_vs_table2.csv              (optional)
  audit_manifest.json

Metric names are preserved from CausalDynamics:
  Joint_AUROC, Individual_AUROC, Null_AUROC,
  Joint_AUPRC, Individual_AUPRC, Null_AUPRC, Joint_SHD

Example:
  python audit_causaldynamics_simple_baselines.py \
      --simple-root /path/to/data/simple \
      --out audit_cd_simple \
      --compare-paper-default

Only one condition:
  python audit_causaldynamics_simple_baselines.py \
      --simple-root /path/to/data/simple \
      --out audit_cd_default \
      --conditions noise=0.00_confounder=False \
      --compare-paper-default

Requirements:
  pip install h5py pandas numpy
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Iterable, List

import h5py
import numpy as np
import pandas as pd


METHODS: Dict[str, str] = {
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

METHOD_ORDER = list(METHODS.values())

METRICS = [
    "Joint_AUROC",
    "Individual_AUROC",
    "Null_AUROC",
    "Joint_AUPRC",
    "Individual_AUPRC",
    "Null_AUPRC",
    "Joint_SHD",
]

DEFAULT_CONDITION = "noise=0.00_confounder=False"

# Values transcribed from the paper's Table 2, Simple / Default row.
# They are rounded to two decimals in the paper; deltas should therefore be
# interpreted only to about +/- 0.005.
PAPER_SIMPLE_DEFAULT = {
    "PCMCI+": {"Joint_AUROC": 0.52, "Joint_AUPRC": 0.71},
    "F-PCMCI": {"Joint_AUROC": 0.51, "Joint_AUPRC": 0.70},
    "VARLiNGAM": {"Joint_AUROC": 0.50, "Joint_AUPRC": 0.69},
    "DYNOTEARS": {"Joint_AUROC": 0.43, "Joint_AUPRC": 0.67},
    "NGC": {"Joint_AUROC": 0.50, "Joint_AUPRC": 0.69},
    "TSCI": {"Joint_AUROC": 0.46, "Joint_AUPRC": 0.68},
    "CUTS+": {"Joint_AUROC": 0.50, "Joint_AUPRC": 0.69},
    "RCD": {"Joint_AUROC": 0.50, "Joint_AUPRC": 0.69},
    "GRaSP": {"Joint_AUROC": 0.52, "Joint_AUPRC": 0.71},
    "TCDF": {"Joint_AUROC": 0.51, "Joint_AUPRC": 0.70},
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Aggregate supplied CausalDynamics Simple-tier baseline metrics."
    )
    parser.add_argument(
        "--simple-root",
        type=Path,
        required=True,
        help="Path to the downloaded 'data/simple' directory.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("audit_causaldynamics_simple"),
        help="Output directory.",
    )
    parser.add_argument(
        "--conditions",
        nargs="+",
        default=None,
        help=(
            "Optional condition directory names, e.g. "
            "noise=0.00_confounder=False. Default: audit every condition."
        ),
    )
    parser.add_argument(
        "--compare-paper-default",
        action="store_true",
        help=(
            "Compare the local Simple/Default aggregate with the two-decimal "
            "values shown in the paper's Table 2."
        ),
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help=(
            "Fail when an expected eval method directory or metric file is absent. "
            "Default: report the issue and continue."
        ),
    )
    return parser.parse_args()


def read_metric_file(path: Path) -> Dict[str, float]:
    """Read scalar NetCDF/HDF5 metrics without requiring xarray/netCDF4."""
    values: Dict[str, float] = {}

    with h5py.File(path, "r") as handle:
        for name in METRICS:
            if name in handle:
                values[name] = float(handle[name][()])
            else:
                values[name] = np.nan

        description = handle.attrs.get("description", "")
        if isinstance(description, bytes):
            description = description.decode("utf-8", errors="replace")
        values["description"] = str(description)

    return values


def discover_conditions(simple_root: Path, requested: List[str] | None) -> List[Path]:
    if not simple_root.exists():
        raise FileNotFoundError(f"simple root does not exist: {simple_root}")

    all_conditions = sorted(
        path for path in simple_root.iterdir()
        if path.is_dir() and path.name.startswith("noise=")
    )

    if requested is None:
        return all_conditions

    requested_set = set(requested)
    selected = [path for path in all_conditions if path.name in requested_set]
    missing = sorted(requested_set - {path.name for path in selected})

    if missing:
        raise FileNotFoundError(
            "Requested condition(s) not found:\n"
            + "\n".join(f"  - {name}" for name in missing)
            + "\nAvailable:\n"
            + "\n".join(f"  - {path.name}" for path in all_conditions)
        )

    return selected


def collect_per_system(
    conditions: Iterable[Path],
    *,
    strict: bool,
) -> tuple[pd.DataFrame, List[str]]:
    rows: List[Dict[str, object]] = []
    issues: List[str] = []

    for condition_dir in conditions:
        eval_root = condition_dir / "eval"

        if not eval_root.exists():
            message = f"Missing eval folder: {eval_root}"
            if strict:
                raise FileNotFoundError(message)
            issues.append(message)
            continue

        for slug, label in METHODS.items():
            method_dir = eval_root / slug

            if not method_dir.exists():
                message = f"Missing method folder: {method_dir}"
                if strict:
                    raise FileNotFoundError(message)
                issues.append(message)
                continue

            files = sorted(method_dir.glob("*.nc"))

            if not files:
                message = f"No metric files found: {method_dir}"
                if strict:
                    raise FileNotFoundError(message)
                issues.append(message)
                continue

            for metric_path in files:
                try:
                    values = read_metric_file(metric_path)
                except Exception as exc:
                    message = f"Could not read {metric_path}: {exc}"
                    if strict:
                        raise RuntimeError(message) from exc
                    issues.append(message)
                    continue

                system_id = metric_path.stem

                row: Dict[str, object] = {
                    "condition": condition_dir.name,
                    "method_slug": slug,
                    "method": label,
                    "system_id": system_id,
                    "metric_file": str(metric_path),
                }
                row.update(values)
                rows.append(row)

    if not rows:
        raise RuntimeError("No valid baseline metric files were collected.")

    return pd.DataFrame(rows), issues


def summarize_as_released(per_system: pd.DataFrame) -> pd.DataFrame:
    """Mean each method's available system metrics, matching local release style."""
    summary = (
        per_system
        .groupby(["condition", "method_slug", "method"], as_index=False)
        .agg(
            n_system_files=("system_id", "nunique"),
            **{metric: (metric, "mean") for metric in METRICS},
        )
    )
    return summary


def summarize_common_systems(per_system: pd.DataFrame) -> pd.DataFrame:
    """
    Recompute summaries on the subset of system IDs that exists for every
    baseline method within a given condition. This removes method-specific
    availability differences from a cross-method comparison.
    """
    outputs: List[pd.DataFrame] = []

    for condition, frame in per_system.groupby("condition", sort=True):
        by_method = {
            method: set(group["system_id"])
            for method, group in frame.groupby("method")
        }

        if set(by_method) != set(METHOD_ORDER):
            # Missing complete methods are handled in the as-released table.
            continue

        common_ids = set.intersection(*by_method.values())

        if not common_ids:
            continue

        restricted = frame[frame["system_id"].isin(common_ids)].copy()

        summary = (
            restricted
            .groupby(["condition", "method_slug", "method"], as_index=False)
            .agg(
                n_common_systems=("system_id", "nunique"),
                **{metric: (metric, "mean") for metric in METRICS},
            )
        )

        summary["common_system_pool"] = len(common_ids)
        outputs.append(summary)

    if not outputs:
        return pd.DataFrame()

    return pd.concat(outputs, ignore_index=True)


def paper_default_comparison(
    summary: pd.DataFrame,
) -> pd.DataFrame:
    local = summary.loc[
        summary["condition"].eq(DEFAULT_CONDITION),
        ["method", "n_system_files", "Joint_AUROC", "Joint_AUPRC"],
    ].copy()

    if local.empty:
        return pd.DataFrame()

    local["paper_Joint_AUROC"] = local["method"].map(
        lambda method: PAPER_SIMPLE_DEFAULT.get(method, {}).get("Joint_AUROC", np.nan)
    )
    local["paper_Joint_AUPRC"] = local["method"].map(
        lambda method: PAPER_SIMPLE_DEFAULT.get(method, {}).get("Joint_AUPRC", np.nan)
    )

    local["delta_AUROC_local_minus_paper"] = (
        local["Joint_AUROC"] - local["paper_Joint_AUROC"]
    )
    local["delta_AUPRC_local_minus_paper"] = (
        local["Joint_AUPRC"] - local["paper_Joint_AUPRC"]
    )

    local["paper_values_note"] = (
        "Table 2 values are rounded to two decimals; absolute deltas below "
        "about 0.005 are not meaningful."
    )

    return local.sort_values(
        "method",
        key=lambda series: pd.Categorical(series, categories=METHOD_ORDER, ordered=True),
    )


def print_default_scoreboard(summary: pd.DataFrame) -> None:
    default = summary.loc[
        summary["condition"].eq(DEFAULT_CONDITION),
        ["method", "n_system_files", "Joint_AUROC", "Joint_AUPRC"],
    ].copy()

    if default.empty:
        return

    default = default.sort_values(
        "method",
        key=lambda series: pd.Categorical(series, categories=METHOD_ORDER, ordered=True),
    )

    print("\nCurrent release: Simple / Default")
    print(
        default.to_string(
            index=False,
            formatters={
                "Joint_AUROC": "{:.6f}".format,
                "Joint_AUPRC": "{:.6f}".format,
            },
        )
    )


def main() -> None:
    args = parse_args()

    simple_root = args.simple_root.expanduser().resolve()
    out = args.out.expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)

    conditions = discover_conditions(simple_root, args.conditions)
    per_system, issues = collect_per_system(conditions, strict=args.strict)

    as_released = summarize_as_released(per_system)
    common_systems = summarize_common_systems(per_system)

    sort_columns = ["condition", "method"]
    as_released = as_released.sort_values(sort_columns).reset_index(drop=True)
    if not common_systems.empty:
        common_systems = common_systems.sort_values(sort_columns).reset_index(drop=True)

    per_system.to_csv(out / "baseline_metrics_per_system.csv", index=False)
    as_released.to_csv(out / "baseline_summary_as_released.csv", index=False)
    if not common_systems.empty:
        common_systems.to_csv(
            out / "baseline_summary_common_systems.csv",
            index=False,
        )

    if args.compare_paper_default:
        paper_comparison = paper_default_comparison(as_released)
        paper_comparison.to_csv(out / "simple_default_vs_table2.csv", index=False)

    manifest = {
        "simple_root": str(simple_root),
        "conditions": [condition.name for condition in conditions],
        "methods": METHODS,
        "n_per_system_rows": int(len(per_system)),
        "issues": issues,
        "note": (
            "as_released averages every metric file already supplied for one "
            "method and condition. common_systems recomputes means only on the "
            "system-file intersection across all ten methods."
        ),
    }

    with (out / "audit_manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)

    print(f"Read {len(per_system)} released metric files.")
    print(f"Wrote: {out / 'baseline_summary_as_released.csv'}")
    if not common_systems.empty:
        print(f"Wrote: {out / 'baseline_summary_common_systems.csv'}")
    if args.compare_paper_default:
        print(f"Wrote: {out / 'simple_default_vs_table2.csv'}")

    print_default_scoreboard(as_released)

    if issues:
        print(f"\nCompleted with {len(issues)} non-fatal issue(s).")
        for issue in issues[:20]:
            print(" -", issue)
        if len(issues) > 20:
            print(f" - ... {len(issues) - 20} more")


if __name__ == "__main__":
    main()
