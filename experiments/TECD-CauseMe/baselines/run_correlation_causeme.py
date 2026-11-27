#!/usr/bin/env python3
"""
Run a lagged Pearson-correlation baseline on a downloaded CauseMe experiment.

For every realization, source i, target j, and lag tau = 1..tau_max:
    r(i -> j, tau) = corr(X_i[0:T-tau], X_j[tau:T])

The selected CauseMe-style score is:
    tau* = argmax_tau |r(i -> j, tau)|
    score[i, j] = |r(i -> j, tau*)|
    lag[i, j] = tau*

The p-value is the two-sided Pearson p-value at the SAME selected lag.
For n = T - tau* aligned pairs, the usual null test is
    t = r sqrt((n-2)/(1-r^2)) ~ t_(n-2),
    p = 2 * P(T_(n-2) >= |t|).

By default this p-value is NOT corrected across searched lags. Use
--pvalue-corrections bonferroni to submit min(1, tau_max * p) instead.

Output layout matches CauseMe-style matrix bundles:
    <out>/correlation_tau_max_<tau>_p<mode>/
        val_matrix/<experiment>.npy
        p_matrix/<experiment>.npy
        lag_matrix/<experiment>.npy
        manifest.csv
        method_meta.json
    <out>/correlation_tau_max_<tau>_p<mode>.zip

Example:
    python run_correlation_causeme.py \
        --experiments-root FinalCLIM2_N-10_T-250.zip \
        --out causeme_corr_finalclim2 \
        --tau-max 6 \
        --pvalue-corrections none bonferroni
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import warnings
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from scipy.stats import pearsonr


@dataclass(frozen=True)
class CorrelationConfig:
    tau_max: int
    pvalue_correction: str
    keep_self_links: bool


def safe_stem(path: Path, root: Path) -> str:
    rel = path.relative_to(root).with_suffix("")
    return re.sub(r"[^A-Za-z0-9_.-]+", "__", str(rel))


def maybe_extract(root: Path, out: Path) -> Path:
    if root.is_file() and root.suffix.lower() == ".zip":
        extracted = out / "_extracted_experiments"
        if not extracted.exists():
            extracted.mkdir(parents=True, exist_ok=True)
            shutil.unpack_archive(str(root), str(extracted))
        return extracted
    return root


def looks_like_data_file(path: Path) -> bool:
    if path.name.startswith(".") or path.suffix.lower() not in {".csv", ".txt", ".tsv", ".dat", ".npy", ".npz"}:
        return False
    bad = {"truth", "target", "label", "causal", "graph", "readme", "meta", "manifest", "val_matrix", "p_matrix", "lag_matrix", "result", "score"}
    text = "/".join(part.lower() for part in path.parts)
    return not any(token in text for token in bad)


def find_experiment_files(root: Path, include_glob: str | None = None) -> list[Path]:
    if include_glob:
        files = [p for p in root.rglob(include_glob) if p.is_file()]
    else:
        files = [p for p in root.rglob("*") if p.is_file() and looks_like_data_file(p)]
    return sorted(dict.fromkeys(files))


def load_timeseries(path: Path, *, transpose: bool, standardize: bool, interpolate: bool) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".npy":
        df = pd.DataFrame(np.load(path, allow_pickle=False))
    elif suffix == ".npz":
        archive = np.load(path, allow_pickle=False)
        if not archive.files:
            raise ValueError(f"No arrays found in {path}")
        df = pd.DataFrame(archive[archive.files[0]])
    else:
        # CauseMe experiment matrices are normally headerless numeric text files.
        df = pd.read_csv(path, sep=None, engine="python", comment="#", header=None)
        df = df.apply(pd.to_numeric, errors="coerce")

    df = pd.DataFrame(df).dropna(axis=0, how="all").dropna(axis=1, how="all")
    if transpose:
        df = df.T
    if df.ndim != 2 or min(df.shape) < 2:
        raise ValueError(f"Expected T x N data with both dimensions >= 2; got {df.shape} from {path}")

    df = df.astype(float)
    if interpolate:
        df = df.interpolate(axis=0, limit_direction="both").ffill().bfill()
    df = df.dropna(axis=0, how="any")
    if len(df) < 4:
        raise ValueError(f"Too few complete time points in {path}: {len(df)}")

    # Pearson r is scale-invariant; this option is for diagnostic comparability.
    if standardize:
        std = df.std(axis=0, ddof=0).replace(0.0, 1.0)
        df = (df - df.mean(axis=0)) / std

    df.columns = [f"X{i}" for i in range(df.shape[1])]
    return df.reset_index(drop=True)


def lagged_pearson_matrices(sample: pd.DataFrame, cfg: CorrelationConfig):
    """Return score, pvalue, lag matrices with row=source and column=target."""
    values = sample.to_numpy(dtype=float)
    T, N = values.shape
    if cfg.tau_max < 1 or T <= cfg.tau_max + 2:
        raise ValueError(f"Need tau_max >= 1 and T > tau_max + 2; got T={T}, tau_max={cfg.tau_max}")

    scores = np.zeros((N, N), dtype=np.float32)
    pvalues = np.ones((N, N), dtype=np.float32)
    lags = np.zeros((N, N), dtype=np.uint8)

    for source in range(N):
        for target in range(N):
            if source == target and not cfg.keep_self_links:
                continue

            r_by_lag = np.zeros(cfg.tau_max, dtype=float)
            p_by_lag = np.ones(cfg.tau_max, dtype=float)

            for tau in range(1, cfg.tau_max + 1):
                x = values[:-tau, source]
                y = values[tau:, target]

                if np.std(x) == 0.0 or np.std(y) == 0.0:
                    r, p = 0.0, 1.0
                else:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        r, p = pearsonr(x, y)
                    r = 0.0 if not np.isfinite(r) else float(r)
                    p = 1.0 if not np.isfinite(p) else float(p)

                r_by_lag[tau - 1] = r
                p_by_lag[tau - 1] = p

            # Hypothesized CauseMe correlation rule: strongest absolute correlation.
            idx = int(np.argmax(np.abs(r_by_lag)))
            selected_lag = idx + 1
            selected_r = float(r_by_lag[idx])
            selected_raw_p = float(p_by_lag[idx])

            if cfg.pvalue_correction == "none":
                submitted_p = selected_raw_p
            elif cfg.pvalue_correction == "bonferroni":
                submitted_p = min(1.0, cfg.tau_max * selected_raw_p)
            else:
                raise ValueError(f"Unknown pvalue correction: {cfg.pvalue_correction}")

            scores[source, target] = abs(selected_r)
            pvalues[source, target] = submitted_p
            lags[source, target] = selected_lag

    return scores, pvalues, lags


def save_matrix(base: Path, matrix: np.ndarray, fmt: str) -> Path:
    base.parent.mkdir(parents=True, exist_ok=True)
    if fmt == "npy":
        path = base.with_suffix(".npy")
        np.save(path, matrix)
    elif fmt == "csv":
        path = base.with_suffix(".csv")
        np.savetxt(path, matrix, delimiter=",", fmt="%.9g")
    else:
        path = base.with_suffix(".txt")
        np.savetxt(path, matrix, fmt="%.9g")
    return path


def zip_dir(folder: Path) -> Path:
    zip_path = folder.with_suffix(".zip")
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(folder.rglob("*")):
            if path.is_file():
                archive.write(path, path.relative_to(folder))
    return zip_path


def run_setting(files: Sequence[Path], root: Path, out: Path, cfg: CorrelationConfig, args: argparse.Namespace) -> Path:
    name = f"correlation_tau_max_{cfg.tau_max}_p{cfg.pvalue_correction}"
    setting_dir = out / name
    val_dir = setting_dir / "val_matrix"
    p_dir = setting_dir / "p_matrix"
    lag_dir = setting_dir / "lag_matrix"
    manifest = []

    print(f"\n=== {name} ===", flush=True)
    for number, path in enumerate(files, start=1):
        experiment_id = safe_stem(path, root)
        print(f"[{number}/{len(files)}] {experiment_id}", flush=True)
        sample = load_timeseries(path, transpose=args.transpose, standardize=args.standardize, interpolate=args.interpolate)
        scores, pvalues, lags = lagged_pearson_matrices(sample, cfg)

        score_path = save_matrix(val_dir / experiment_id, scores, args.output_format)
        p_path = save_matrix(p_dir / experiment_id, pvalues, args.output_format)
        lag_path = save_matrix(lag_dir / experiment_id, lags, args.output_format)
        manifest.append({
            "experiment_id": experiment_id,
            "input_file": str(path),
            "n_time": int(sample.shape[0]),
            "n_vars": int(sample.shape[1]),
            "tau_max": cfg.tau_max,
            "pvalue_correction": cfg.pvalue_correction,
            "val_matrix": str(score_path.relative_to(setting_dir)),
            "p_matrix": str(p_path.relative_to(setting_dir)),
            "lag_matrix": str(lag_path.relative_to(setting_dir)),
        })

    pd.DataFrame(manifest).to_csv(setting_dir / "manifest.csv", index=False)
    meta = {
        **asdict(cfg),
        "method_name": "correlation",
        "matrix_convention": "row=source, column=target, entry=source -> target",
        "score_definition": "max_tau abs(PearsonCorr(source[t-tau], target[t]))",
        "lag_definition": "lag attaining the maximum absolute Pearson correlation",
        "pvalue_definition": "two-sided Pearson p-value at that selected lag",
        "pvalue_warning": (
            "Nominal p-values assume independent aligned pairs. They do not account for time-series autocorrelation; "
            "and with pvalue_correction='none' they do not account for selection over tau_max lags."
        ),
        "n_files": len(files),
        "standardize": bool(args.standardize),
        "interpolate": bool(args.interpolate),
    }
    with (setting_dir / "method_meta.json").open("w", encoding="utf-8") as handle:
        json.dump(meta, handle, indent=2)
    return zip_dir(setting_dir)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create CauseMe submissions from maximum absolute lagged Pearson correlations.")
    parser.add_argument("--experiments-root", type=Path, required=True, help="CauseMe downloaded directory or .zip archive.")
    parser.add_argument("--out", type=Path, default=Path("causeme_correlation_outputs"))
    parser.add_argument("--include-glob", default=None, help="Optional file glob, for example '*.txt'.")
    parser.add_argument("--tau-max", type=int, default=6)
    parser.add_argument("--pvalue-corrections", nargs="+", choices=["none", "bonferroni"], default=["none"])
    parser.add_argument("--standardize", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--interpolate", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--transpose", action="store_true")
    parser.add_argument("--drop-self-links", action="store_true", help="Default retains lagged self-links.")
    parser.add_argument("--output-format", choices=["npy", "csv", "txt"], default="npy")
    parser.add_argument("--limit", type=int, default=None, help="Optional smoke-test limit on realizations.")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.tau_max < 1:
        raise SystemExit("--tau-max must be >= 1")
    args.out.mkdir(parents=True, exist_ok=True)
    root = maybe_extract(args.experiments_root.expanduser().resolve(), args.out.resolve())
    files = find_experiment_files(root, args.include_glob)
    if not files:
        raise SystemExit(f"No experiment files found under {root}. Try --include-glob '*.txt'.")
    if args.limit is not None:
        if args.limit < 1:
            raise SystemExit("--limit must be positive")
        files = files[:args.limit]
    print(f"Found {len(files)} experiment files under {root}")
    if args.dry_run:
        for path in files[:30]:
            print(" -", path)
        return

    packages = []
    for correction in args.pvalue_corrections:
        cfg = CorrelationConfig(
            tau_max=args.tau_max,
            pvalue_correction=correction,
            keep_self_links=not args.drop_self_links,
        )
        packages.append(run_setting(files, root, args.out, cfg, args))

    pd.DataFrame({
        "submission_zip": [str(path) for path in packages],
        "tau_max": args.tau_max,
        "pvalue_correction": args.pvalue_corrections,
        "n_experiment_files": len(files),
    }).to_csv(args.out / "submission_zips.csv", index=False)

    print("\nDone. Created:")
    for package in packages:
        print(" -", package)


if __name__ == "__main__":
    main()
