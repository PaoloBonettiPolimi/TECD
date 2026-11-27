#!/usr/bin/env python3
"""
Audit precomputed CausalDynamics baselines for one experiment directory.

Use this for climate experiments, for example:
  python audit_causaldynamics_experiment_baselines.py \
    --data-dir /path/to/data/climate/coupled_atmos_ocean \
    --out audit_maooam

  python audit_causaldynamics_experiment_baselines.py \
    --data-dir /path/to/data/climate/coupled_enso \
    --out audit_enso

It reads the existing scalar metric files in:
  <data-dir>/eval/<baseline>/<system>.nc

It does not rerun the baselines. The important output
`baseline_metrics_per_system.csv` is used by the matched TEFS runner to select
the exact system-file intersection shared by all ten supplied baseline methods.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from cd_experiment_runner_common import BASELINE_METHODS, OFFICIAL_METRICS, discover_system_files, save_json


def read_metrics(path: Path) -> dict[str, float]:
    with h5py.File(path, "r") as handle:
        return {
            metric: float(handle[metric][()]) if metric in handle else np.nan
            for metric in OFFICIAL_METRICS
        }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Aggregate supplied CausalDynamics baseline scores for one experiment."
    )
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Fail if an expected baseline/method result is absent instead of reporting it.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_dir = args.data_dir.expanduser().resolve()
    out = args.out.expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)

    data_files = {path.stem: path for path in discover_system_files(data_dir)}
    rows = []
    issues = []

    for slug, method in BASELINE_METHODS.items():
        eval_dir = data_dir / "eval" / slug
        if not eval_dir.exists():
            message = f"Missing baseline eval directory: {eval_dir}"
            if args.strict:
                raise FileNotFoundError(message)
            issues.append(message)
            continue

        for system_id, raw_path in data_files.items():
            metric_path = eval_dir / f"{system_id}.nc"
            if not metric_path.exists():
                message = f"Missing {method} metric file for {system_id}: {metric_path}"
                if args.strict:
                    raise FileNotFoundError(message)
                issues.append(message)
                continue

            try:
                values = read_metrics(metric_path)
            except Exception as exc:
                message = f"Could not read {metric_path}: {exc}"
                if args.strict:
                    raise RuntimeError(message) from exc
                issues.append(message)
                continue

            rows.append(
                {
                    "method_slug": slug,
                    "method": method,
                    "system_id": system_id,
                    "input_file": str(raw_path),
                    "metric_file": str(metric_path),
                    **values,
                }
            )

    if not rows:
        raise RuntimeError("No readable baseline metric files found.")

    per_system = pd.DataFrame(rows)
    summary_as_released = (
        per_system.groupby(["method_slug", "method"], as_index=False)
        .agg(
            n_systems=("system_id", "nunique"),
            **{metric: (metric, "mean") for metric in OFFICIAL_METRICS},
        )
        .sort_values("method")
    )

    available_methods = set(per_system["method"].unique())
    expected_methods = set(BASELINE_METHODS.values())
    missing_methods = expected_methods - available_methods

    common_summary = pd.DataFrame()
    cohort_manifest = pd.DataFrame()
    if not missing_methods:
        ids_by_method = [
            set(group["system_id"])
            for _, group in per_system.groupby("method", sort=True)
        ]
        common_ids = set.intersection(*ids_by_method)
        if common_ids:
            common = per_system[per_system["system_id"].isin(common_ids)]
            common_summary = (
                common.groupby(["method_slug", "method"], as_index=False)
                .agg(
                    n_common_systems=("system_id", "nunique"),
                    **{metric: (metric, "mean") for metric in OFFICIAL_METRICS},
                )
                .sort_values("method")
            )
            cohort_manifest = (
                common[["system_id", "input_file"]]
                .drop_duplicates()
                .sort_values("system_id")
                .reset_index(drop=True)
            )

    per_system.to_csv(out / "baseline_metrics_per_system.csv", index=False)
    summary_as_released.to_csv(out / "baseline_summary_as_released.csv", index=False)
    if not common_summary.empty:
        common_summary.to_csv(out / "baseline_summary_common_systems.csv", index=False)
        cohort_manifest.to_csv(out / "common_cohort_manifest.csv", index=False)

    save_json(
        out / "audit_manifest.json",
        {
            "data_dir": str(data_dir),
            "n_raw_systems": len(data_files),
            "baseline_methods_found": sorted(available_methods),
            "baseline_methods_missing": sorted(missing_methods),
            "n_metric_rows": len(per_system),
            "issues": issues,
        },
    )

    print(f"Read {len(per_system)} provided baseline metric files for {len(data_files)} raw system files.")
    print(f"Wrote {out / 'baseline_summary_as_released.csv'}")
    if not common_summary.empty:
        print(f"Wrote {out / 'baseline_summary_common_systems.csv'}")
        print(f"Matched cohort: {len(cohort_manifest)} system file(s)")
    if issues:
        print(f"Completed with {len(issues)} non-fatal issue(s); see audit_manifest.json.")


if __name__ == "__main__":
    main()
