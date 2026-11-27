#!/usr/bin/env python3
"""
Run the public CauseMe-compatible linear VAR baseline on every realization in
one downloaded CauseMe experiment archive and create an uploadable package.

Example
-------
python run_var_causeme.py \
  --experiments-root FinalCLIM2_N-10_T-250.zip \
  --out causeme_var_finalclim2 \
  --maxlags 2

For several CauseMe parameter settings in one run:
python run_var_causeme.py \
  --experiments-root FinalCLIM2_N-10_T-250.zip \
  --out causeme_var_finalclim2 \
  --maxlags 1 2 3 6

Output layout for maxlags=2:
  causeme_var_finalclim2/
    varmodel_maxlags_2/
      val_matrix/FinalCLIM2_N-10_T-250_0001.npy
      p_matrix/FinalCLIM2_N-10_T-250_0001.npy
      lag_matrix/FinalCLIM2_N-10_T-250_0001.npy
      manifest.csv
      method_meta.json
    varmodel_maxlags_2.zip

Matrix convention used by CauseMe:
  matrix[source, target] = score / p-value / selected lag for source --> target
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import zipfile
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import statsmodels
import statsmodels.tsa.api as tsa


def maybe_extract(experiments_root: Path, out_dir: Path) -> Path:
    """Return a directory containing experiment files; unpack a zip if needed."""
    if experiments_root.is_file() and experiments_root.suffix.lower() == ".zip":
        extracted_dir = out_dir / "_extracted_experiments"
        if not extracted_dir.exists():
            extracted_dir.mkdir(parents=True, exist_ok=True)
            shutil.unpack_archive(str(experiments_root), str(extracted_dir))
        return extracted_dir

    if experiments_root.is_dir():
        return experiments_root

    raise FileNotFoundError(
        f"Expected an experiment directory or .zip archive, got: {experiments_root}"
    )


def find_data_files(root: Path) -> list[Path]:
    """CauseMe downloaded experiments here are plain whitespace-delimited .txt matrices."""
    files = [
        path
        for path in root.rglob("*.txt")
        if path.is_file() and not path.name.startswith(".")
    ]
    return sorted(files)


def load_causeme_matrix(path: Path) -> np.ndarray:
    """
    Load one CauseMe realization.

    FinalCLIM2_N-10_T-250 files are headerless whitespace-delimited matrices
    of shape T x N, so there is no TIME_COLUMN to remove.
    """
    data = np.loadtxt(path, dtype=float)

    if data.ndim != 2:
        raise ValueError(f"{path}: expected a 2D matrix, got shape {data.shape}")

    T, N = data.shape
    if T < 2 or N < 2:
        raise ValueError(f"{path}: expected at least 2 time points and 2 variables, got {data.shape}")

    if not np.isfinite(data).all():
        raise ValueError(f"{path}: data contain NaN or infinite values")

    if np.any(data.std(axis=0) == 0):
        constant = np.where(data.std(axis=0) == 0)[0].tolist()
        raise ValueError(f"{path}: constant variable columns cannot be standardized: {constant}")

    return data


def causeme_linear_var(
    data: np.ndarray,
    *,
    maxlags: int,
    correct_pvalues: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Literal reimplementation of IPL-UV/causeme-simple-methods linear_var.

    - standardize each variable with NumPy's population standard deviation;
    - fit a dense VAR(maxlags) with trend='n';
    - for each source i -> target j, choose the lag with the smallest
      coefficient-level p-value;
    - use abs(coefficient) at that lag as the CauseMe score;
    - optionally Bonferroni-correct the selected p-value across maxlags.
    """
    if not isinstance(maxlags, int) or maxlags < 1:
        raise ValueError("maxlags must be a positive integer")

    # Public CauseMe reference code modifies data in place. Copying here keeps
    # the input array intact while producing the same standardized values.
    x = np.asarray(data, dtype=float).copy()
    T, N = x.shape

    if T <= maxlags:
        raise ValueError(f"Need T > maxlags, got T={T}, maxlags={maxlags}")

    # Exact standardization behavior of the public CauseMe reference function.
    x -= x.mean(axis=0)
    x /= x.std(axis=0)

    # Dense multivariate OLS VAR, no intercept/trend.
    results = tsa.var.var_model.VAR(x).fit(maxlags=maxlags, trend="n")

    # coefs[lag - 1, target, source]
    coefficients = results.coefs
    # pvalues[(lag - 1) * N + source, target]
    coefficient_pvalues = results.pvalues

    val_matrix = np.zeros((N, N), dtype=np.float32)
    p_matrix = np.ones((N, N), dtype=np.float32)
    lag_matrix = np.zeros((N, N), dtype=np.uint8)

    for target in range(N):
        for source in range(N):
            # p-values for source -> target at lags 1..maxlags.
            lag_rows = (np.arange(1, maxlags + 1) - 1) * N + source
            selected_lag = int(
                np.argmin(coefficient_pvalues[lag_rows, target])
            ) + 1

            p_matrix[source, target] = coefficient_pvalues[
                (selected_lag - 1) * N + source,
                target,
            ]
            val_matrix[source, target] = abs(
                coefficients[selected_lag - 1, target, source]
            )
            lag_matrix[source, target] = selected_lag

    if correct_pvalues:
        p_matrix *= float(maxlags)
        p_matrix[p_matrix > 1.0] = 1.0

    return val_matrix, p_matrix, lag_matrix


def safe_stem(path: Path, root: Path) -> str:
    """Keep filenames aligned with CauseMe realization IDs."""
    rel = path.relative_to(root).with_suffix("")
    return re.sub(r"[^A-Za-z0-9_.-]+", "__", str(rel))


def save_npy(path: Path, matrix: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, matrix)


def zip_folder(folder: Path) -> Path:
    zip_path = folder.with_suffix(".zip")
    if zip_path.exists():
        zip_path.unlink()

    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(folder.rglob("*")):
            if path.is_file():
                zf.write(path, path.relative_to(folder))

    return zip_path


def run_one_setting(
    files: Iterable[Path],
    *,
    root: Path,
    out: Path,
    maxlags: int,
    correct_pvalues: bool,
) -> Path:
    setting_dir = out / f"varmodel_maxlags_{maxlags}"
    val_dir = setting_dir / "val_matrix"
    p_dir = setting_dir / "p_matrix"
    lag_dir = setting_dir / "lag_matrix"

    manifest: list[dict[str, object]] = []

    file_list = list(files)
    print(f"\n=== varmodel (maxlags={maxlags}) ===")

    for number, path in enumerate(file_list, start=1):
        experiment_id = safe_stem(path, root)
        print(f"[{number}/{len(file_list)}] {experiment_id}", flush=True)

        data = load_causeme_matrix(path)
        values, pvalues, lags = causeme_linear_var(
            data,
            maxlags=maxlags,
            correct_pvalues=correct_pvalues,
        )

        save_npy(val_dir / experiment_id, values)
        save_npy(p_dir / experiment_id, pvalues)
        save_npy(lag_dir / experiment_id, lags)

        manifest.append(
            {
                "experiment_id": experiment_id,
                "input_file": str(path),
                "n_time": int(data.shape[0]),
                "n_vars": int(data.shape[1]),
                "maxlags": int(maxlags),
                "val_matrix": str((Path("val_matrix") / f"{experiment_id}.npy")),
                "p_matrix": str((Path("p_matrix") / f"{experiment_id}.npy")),
                "lag_matrix": str((Path("lag_matrix") / f"{experiment_id}.npy")),
            }
        )

    pd.DataFrame(manifest).to_csv(setting_dir / "manifest.csv", index=False)

    metadata = {
        "method": "varmodel",
        "parameters": {"maxlags": int(maxlags)},
        "correct_pvalues": bool(correct_pvalues),
        "matrix_convention": "row=source, column=target, entry denotes source -> target",
        "score_definition": "absolute standardized VAR coefficient at the lag with the smallest coefficient-level p-value",
        "preprocessing": "per-variable centering and scaling only; no external time column or extra preprocessing",
        "numpy_version": np.__version__,
        "statsmodels_version": statsmodels.__version__,
    }

    with (setting_dir / "method_meta.json").open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)

    submission_zip = zip_folder(setting_dir)
    print(f"Created submission package: {submission_zip}")
    return submission_zip


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run CauseMe-compatible linear VAR and make CauseMe upload packages."
    )
    parser.add_argument(
        "--experiments-root",
        type=Path,
        required=True,
        help="CauseMe experiment directory or downloaded .zip archive.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("causeme_var_outputs"),
        help="Directory in which result folders and zip packages are created.",
    )
    parser.add_argument(
        "--maxlags",
        type=int,
        nargs="+",
        default=[2],
        help="One or more positive VAR lag limits, e.g. --maxlags 1 2 3 6.",
    )
    parser.add_argument(
        "--no-pvalue-correction",
        action="store_true",
        help="Disable CauseMe reference code's p-value correction across maxlags.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Process only the first K realizations for a quick smoke test.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="List discovered realization files without running the VAR.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if any(p < 1 for p in args.maxlags):
        raise SystemExit("Every --maxlags value must be >= 1.")

    out = args.out.expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)

    root = maybe_extract(args.experiments_root.expanduser().resolve(), out)
    files = find_data_files(root)

    if not files:
        raise SystemExit(f"No .txt experiment files found under {root}")

    if args.limit is not None:
        if args.limit < 1:
            raise SystemExit("--limit must be >= 1")
        files = files[:args.limit]

    print(f"Found {len(files)} realization file(s) under: {root}")
    print(f"NumPy: {np.__version__} | statsmodels: {statsmodels.__version__}")

    # For FinalCLIM2_N-10_T-250 this should print T=250, N=10.
    first = load_causeme_matrix(files[0])
    print(f"First realization shape: T={first.shape[0]}, N={first.shape[1]}")

    if args.dry_run:
        for path in files[:20]:
            print(" -", path.name)
        if len(files) > 20:
            print(f" ... and {len(files) - 20} more")
        return

    output_zips = []
    for maxlags in args.maxlags:
        output_zips.append(
            run_one_setting(
                files,
                root=root,
                out=out,
                maxlags=maxlags,
                correct_pvalues=not args.no_pvalue_correction,
            )
        )

    pd.DataFrame({"submission_zip": [str(path) for path in output_zips]}).to_csv(
        out / "submission_zips.csv",
        index=False,
    )
    print("\nDone.")


if __name__ == "__main__":
    main()
