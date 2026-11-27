#!/usr/bin/env python3
"""
Create CauseMe submission zips from simple baseline scores:

  1) instantaneous absolute correlation
  2) max lagged absolute correlation
  3) bivariate lag-max transfer entropy, using tefs_local.estimation

The output format follows the same matrix-package convention as run_tefs_causeme.py:

  <setting>/val_matrix/<experiment>.npy   # score[source, target]
  <setting>/lag_matrix/<experiment>.npy   # selected lag[source, target]
  <setting>.zip

Example:

  python run_simple_scores_causeme.py \
    --experiments-root data/FinalCLIM2_N-10_T-250.zip \
    --out simple_scores_FinalCLIM2_N-10_T-250 \
    --tefs-root . \
    --n-jobs 8 --include-glob '*.txt'

For a quick run without TE:

  python run_simple_scores_causeme.py ... --methods corr0 corr_lagged
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import re
import shutil
import sys
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from itertools import product
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


# -----------------------------
# Data loading, matching the TEFS runner style
# -----------------------------


def _str2bool(v: str | bool) -> bool:
    if isinstance(v, bool):
        return v
    x = str(v).strip().lower()
    if x in {"1", "true", "t", "yes", "y"}:
        return True
    if x in {"0", "false", "f", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError(f"Cannot parse boolean from {v!r}")


def _parse_lag_set(s: str | Sequence[int]) -> Tuple[int, ...]:
    """Parse '1,2,3', '1:6', '0:2', or a sequence of ints."""
    if isinstance(s, (list, tuple)):
        vals = tuple(sorted({int(x) for x in s}))
    else:
        text = str(s).strip()
        if not text:
            raise argparse.ArgumentTypeError("Empty lag set")
        if ":" in text and not any(sep in text for sep in [",", ";", " "]):
            a, b = text.split(":", 1)
            start, stop = int(a), int(b)
            step = 1 if stop >= start else -1
            vals = tuple(range(start, stop + step, step))
        else:
            vals = tuple(sorted({int(x) for x in re.split(r"[,;:\s]+", text) if x != ""}))
    if not vals:
        raise argparse.ArgumentTypeError(f"Empty lag set: {s!r}")
    if any(x < 0 for x in vals):
        raise argparse.ArgumentTypeError(f"Lags must be non-negative: {s!r}")
    return vals


def _lag_tag(lags: Sequence[int]) -> str:
    return "l" + "-".join(str(x) for x in lags)


def _safe_stem(path: Path, root: Path) -> str:
    rel = path.relative_to(root).with_suffix("")
    return re.sub(r"[^A-Za-z0-9_.-]+", "__", str(rel))


def _resolve_k(k_spec: str, n_time: int) -> int:
    k = str(k_spec).strip().lower()
    if k in {"sqrt", "-1", "0"}:
        return max(1, int(math.sqrt(n_time)))
    return max(1, int(k))


def _maybe_extract(root: Path, out: Path) -> Path:
    if root.is_file() and root.suffix.lower() == ".zip":
        extracted = out / "_extracted_experiments"
        if not extracted.exists():
            extracted.mkdir(parents=True, exist_ok=True)
            shutil.unpack_archive(str(root), str(extracted))
        return extracted
    return root


def _looks_like_data_file(path: Path) -> bool:
    if path.name.startswith("."):
        return False
    if path.suffix.lower() not in {".csv", ".txt", ".tsv", ".dat", ".npy", ".npz", ".p", ".pkl"}:
        return False
    bad = {
        "truth", "target", "label", "causal", "graph", "readme", "meta", "manifest",
        "val_matrix", "p_matrix", "lag_matrix", "result", "score",
    }
    text = "/".join(p.lower() for p in path.parts)
    return not any(b in text for b in bad)


def find_experiment_files(root: Path, include_glob: Optional[str] = None) -> List[Path]:
    if include_glob:
        files = [p for p in root.rglob(include_glob) if p.is_file()]
    else:
        files = [p for p in root.rglob("*") if p.is_file() and _looks_like_data_file(p)]
    return sorted(dict.fromkeys(files))


def _first_array_from_pickle(obj):
    if isinstance(obj, (pd.DataFrame, pd.Series, np.ndarray, list, tuple)):
        return obj
    if isinstance(obj, dict):
        for key in ("data", "X", "x", "values", "timeseries", "time_series", "sample"):
            if key in obj:
                return obj[key]
        for value in obj.values():
            if isinstance(value, (pd.DataFrame, pd.Series, np.ndarray, list, tuple)):
                return value
    raise ValueError("Could not find a numeric array in pickle")


def load_timeseries(path: Path, *, transpose: bool, standardize: bool, interpolate: bool) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".npy":
        arr = np.load(path, allow_pickle=False)
        df = pd.DataFrame(arr)
    elif suffix == ".npz":
        z = np.load(path, allow_pickle=False)
        key = z.files[0]
        df = pd.DataFrame(z[key])
    elif suffix in {".p", ".pkl"}:
        with open(path, "rb") as f:
            df = pd.DataFrame(_first_array_from_pickle(pickle.load(f)))
    else:
        df = pd.read_csv(path, sep=None, engine="python", comment="#", header=None)
        df = df.apply(pd.to_numeric, errors="coerce")

    df = pd.DataFrame(df).dropna(axis=0, how="all").dropna(axis=1, how="all")
    if transpose:
        df = df.T
    if df.ndim != 2 or min(df.shape) < 2:
        raise ValueError(f"Expected a 2D time-series matrix with at least two variables, got shape {df.shape}")

    df = df.astype(float)
    if interpolate:
        df = df.interpolate(axis=0, limit_direction="both").ffill().bfill()
    df = df.dropna(axis=0, how="any")
    if standardize:
        std = df.std(axis=0, ddof=0).replace(0.0, 1.0)
        df = (df - df.mean(axis=0)) / std
    df.columns = [f"X{i}" for i in range(df.shape[1])]
    return df.reset_index(drop=True)


# -----------------------------
# TEFS estimator import
# -----------------------------


def _ensure_tefs_import(tefs_root: Optional[str]) -> None:
    """
    Accepts either:
      - a folder containing tefs_local/
      - a folder containing tefs_local.zip
      - a direct path to tefs_local.zip
    """
    if not tefs_root:
        return
    root = Path(tefs_root).expanduser().resolve()
    candidates: List[Path] = []
    if root.is_file():
        candidates.append(root)
    else:
        candidates.append(root)
        candidates.append(root / "tefs_local.zip")
        # Common case for a local checkout where tefs_local/ is under the root.
        if (root / "tefs_local").exists():
            candidates.append(root)
    for cand in candidates:
        if cand.exists():
            s = str(cand)
            if s not in sys.path:
                sys.path.insert(0, s)


def _import_te_estimator(tefs_root: Optional[str]):
    _ensure_tefs_import(tefs_root)
    from tefs_local.estimation import estimate_conditional_transfer_entropy

    return estimate_conditional_transfer_entropy


# -----------------------------
# Scoring
# -----------------------------


@dataclass(frozen=True)
class ScoreConfig:
    method: str
    lags: Tuple[int, ...]
    k_spec: str = "5"
    auto_lags: Tuple[int, ...] = (1,)
    abs_corr: bool = True
    square_corr: bool = False
    tefs_root: Optional[str] = None
    te_estimation_method: str = "digamma"

    @property
    def name(self) -> str:
        if self.method == "corr0":
            base = "corr_abs_l0" if self.abs_corr else "corr_signed_l0"
        elif self.method == "corr_lagged":
            base = f"corr_abs_{_lag_tag(self.lags)}" if self.abs_corr else f"corr_signed_{_lag_tag(self.lags)}"
        elif self.method == "te_lagmax":
            base = f"te_bivar_lagmax_k{self.k_spec}_{_lag_tag(self.lags)}_auto{_lag_tag(self.auto_lags)}"
        else:
            base = self.method
        if self.square_corr and self.method.startswith("corr"):
            base += "_squared"
        return base


def _corr_1d(x: np.ndarray, y: np.ndarray, abs_corr: bool, square_corr: bool) -> float:
    x = np.asarray(x, dtype=float).reshape(-1)
    y = np.asarray(y, dtype=float).reshape(-1)
    ok = np.isfinite(x) & np.isfinite(y)
    x = x[ok]
    y = y[ok]
    if x.size < 3:
        return 0.0
    sx = float(np.std(x, ddof=0))
    sy = float(np.std(y, ddof=0))
    if sx <= 0.0 or sy <= 0.0:
        return 0.0
    r = float(np.corrcoef(x, y)[0, 1])
    if not np.isfinite(r):
        return 0.0
    if abs_corr:
        r = abs(r)
    else:
        # CauseMe scores should be non-negative confidence values.
        # If signed correlation is requested, only positive correlations are confidence.
        r = max(0.0, r)
    if square_corr:
        r = r * r
    return max(0.0, float(r))


def correlation_matrices(sample: pd.DataFrame, cfg: ScoreConfig) -> Tuple[np.ndarray, np.ndarray]:
    X = sample.to_numpy(dtype=float)
    t, n = X.shape
    vals = np.zeros((n, n), dtype="float32")
    lags_out = np.zeros((n, n), dtype="uint8")

    for source in range(n):
        for target in range(n):
            if source == target:
                continue
            best_score = -np.inf
            best_lag = 0
            for lag in cfg.lags:
                if lag == 0:
                    xs = X[:, source]
                    yt = X[:, target]
                else:
                    if lag >= t - 2:
                        continue
                    # source at t-lag predicts target at t
                    xs = X[:-lag, source]
                    yt = X[lag:, target]
                score = _corr_1d(xs, yt, abs_corr=cfg.abs_corr, square_corr=cfg.square_corr)
                if score > best_score:
                    best_score = score
                    best_lag = lag
            vals[source, target] = max(0.0, float(best_score if np.isfinite(best_score) else 0.0))
            lags_out[source, target] = int(best_lag)

    np.fill_diagonal(vals, 0.0)
    np.fill_diagonal(lags_out, 0)
    return vals, lags_out


def te_lagmax_matrices(sample: pd.DataFrame, cfg: ScoreConfig) -> Tuple[np.ndarray, np.ndarray]:
    estimate_te = _import_te_estimator(cfg.tefs_root)
    X = sample.to_numpy(dtype=float)
    t, n = X.shape
    k = _resolve_k(cfg.k_spec, t)
    vals = np.zeros((n, n), dtype="float32")
    lags_out = np.zeros((n, n), dtype="uint8")
    empty_z = np.empty((t, 0), dtype=float)

    for source in range(n):
        source_arr = X[:, [source]]
        for target in range(n):
            if source == target:
                continue
            target_arr = X[:, [target]]
            best_score = -np.inf
            best_lag = 0
            for lag in cfg.lags:
                # TE from source(t-lag) to target(t), conditioned on target auto-lags.
                # lag_conditioning=[0] is harmless for empty Z and avoids empty max().
                try:
                    raw = estimate_te(
                        X=source_arr,
                        Y=target_arr,
                        Z=empty_z,
                        k=k,
                        cycle_len=None,
                        lag_features=[int(lag)],
                        lag_target=list(cfg.auto_lags),
                        lag_conditioning=[0],
                        estimation_method=cfg.te_estimation_method,
                    )
                    score = max(0.0, float(raw))
                except Exception as exc:
                    raise RuntimeError(f"TE failed for source={source}, target={target}, lag={lag}, k={k}: {exc}") from exc
                if score > best_score:
                    best_score = score
                    best_lag = int(lag)
            vals[source, target] = max(0.0, float(best_score if np.isfinite(best_score) else 0.0))
            lags_out[source, target] = int(best_lag)

    np.fill_diagonal(vals, 0.0)
    np.fill_diagonal(lags_out, 0)
    vals = np.nan_to_num(vals, nan=0.0, posinf=0.0, neginf=0.0).astype("float32")
    return vals, lags_out


def compute_matrices(sample: pd.DataFrame, cfg: ScoreConfig) -> Tuple[np.ndarray, np.ndarray]:
    if cfg.method in {"corr0", "corr_lagged"}:
        return correlation_matrices(sample, cfg)
    if cfg.method == "te_lagmax":
        return te_lagmax_matrices(sample, cfg)
    raise ValueError(f"Unknown method: {cfg.method}")


# -----------------------------
# Output packaging
# -----------------------------


def _save_matrix(base: Path, arr: np.ndarray, fmt: str) -> Path:
    base.parent.mkdir(parents=True, exist_ok=True)
    if fmt == "npy":
        path = base.with_suffix(".npy")
        np.save(path, arr)
    elif fmt == "csv":
        path = base.with_suffix(".csv")
        np.savetxt(path, arr, delimiter=",", fmt="%.9g")
    else:
        path = base.with_suffix(".txt")
        np.savetxt(path, arr, fmt="%.9g")
    return path


def _zip_dir(folder: Path) -> Path:
    zip_path = folder.with_suffix(".zip")
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(folder.rglob("*")):
            if path.is_file():
                zf.write(path, path.relative_to(folder))
    return zip_path


def _process_one_file(
    path_str: str,
    root_str: str,
    cfg_dict: Dict[str, object],
    transpose: bool,
    standardize: bool,
    interpolate: bool,
) -> Dict[str, object]:
    path = Path(path_str)
    root = Path(root_str)
    cfg = ScoreConfig(**cfg_dict)
    sample = load_timeseries(path, transpose=transpose, standardize=standardize, interpolate=interpolate)
    vals, lags = compute_matrices(sample, cfg)
    return {
        "experiment_id": _safe_stem(path, root),
        "input_file": str(path),
        "n_time": int(sample.shape[0]),
        "n_vars": int(sample.shape[1]),
        "val_matrix": vals,
        "lag_matrix": lags,
    }


def run_setting(files: Sequence[Path], root: Path, out: Path, cfg: ScoreConfig, args: argparse.Namespace) -> Path:
    setting_dir = out / cfg.name
    if setting_dir.exists() and args.overwrite:
        shutil.rmtree(setting_dir)
    setting_dir.mkdir(parents=True, exist_ok=True)

    val_dir = setting_dir / "val_matrix"
    lag_dir = setting_dir / "lag_matrix"
    p_dir = setting_dir / "p_matrix"

    print(f"\n=== {cfg.name} ===", flush=True)

    cfg_dict = asdict(cfg)
    records_by_id: Dict[str, Dict[str, object]] = {}

    if args.n_jobs == 1:
        iterable = files
        for idx, path in enumerate(iterable, 1):
            print(f"[{idx}/{len(files)}] {_safe_stem(path, root)}", flush=True)
            rec = _process_one_file(
                str(path), str(root), cfg_dict, args.transpose, args.standardize, args.interpolate
            )
            records_by_id[str(rec["experiment_id"])] = rec
    else:
        with ProcessPoolExecutor(max_workers=args.n_jobs) as ex:
            futures = {
                ex.submit(
                    _process_one_file,
                    str(path), str(root), cfg_dict,
                    args.transpose, args.standardize, args.interpolate,
                ): path for path in files
            }
            done = 0
            for fut in as_completed(futures):
                done += 1
                path = futures[fut]
                rec = fut.result()
                records_by_id[str(rec["experiment_id"])] = rec
                print(f"[{done}/{len(files)}] {str(rec['experiment_id'])}", flush=True)

    manifest = []
    for path in files:
        exp_id = _safe_stem(path, root)
        rec = records_by_id[exp_id]
        vals = rec["val_matrix"]
        lags = rec["lag_matrix"]
        assert isinstance(vals, np.ndarray)
        assert isinstance(lags, np.ndarray)
        val_path = _save_matrix(val_dir / exp_id, vals, args.output_format)
        lag_path = _save_matrix(lag_dir / exp_id, lags, args.output_format)
        p_path = None
        if args.write_dummy_p_matrix:
            p_path = _save_matrix(p_dir / exp_id, np.ones_like(vals, dtype="float32"), args.output_format)
        offdiag = ~np.eye(vals.shape[0], dtype=bool)
        manifest.append({
            "experiment_id": exp_id,
            "input_file": str(path),
            "n_time": int(rec["n_time"]),
            "n_vars": int(rec["n_vars"]),
            "val_matrix": str(val_path.relative_to(setting_dir)),
            "lag_matrix": str(lag_path.relative_to(setting_dir)),
            "p_matrix": str(p_path.relative_to(setting_dir)) if p_path else "",
            "positive_offdiag": int(np.sum(vals[offdiag] > 0.0)),
            "mean_offdiag_score": float(np.mean(vals[offdiag])),
            "max_offdiag_score": float(np.max(vals[offdiag])),
        })

    pd.DataFrame(manifest).to_csv(setting_dir / "manifest.csv", index=False)
    meta = asdict(cfg) | {
        "dummy_p_matrix": bool(args.write_dummy_p_matrix),
        "standardize": bool(args.standardize),
        "interpolate": bool(args.interpolate),
        "transpose": bool(args.transpose),
        "score_convention": "matrix[source, target] is confidence for source -> target; diagonal is zero",
    }
    with open(setting_dir / "method_meta.json", "w") as f:
        json.dump(meta, f, indent=2)
    return _zip_dir(setting_dir)


def make_configs(args: argparse.Namespace) -> List[ScoreConfig]:
    configs: List[ScoreConfig] = []

    methods = list(args.methods)
    if "corr0" in methods:
        configs.append(ScoreConfig(
            method="corr0", lags=(0,), abs_corr=args.abs_corr, square_corr=args.square_corr
        ))
    if "corr_lagged" in methods:
        configs.append(ScoreConfig(
            method="corr_lagged", lags=_parse_lag_set(args.corr_lags),
            abs_corr=args.abs_corr, square_corr=args.square_corr,
        ))
    if "te_lagmax" in methods:
        for k_spec, lag_raw, auto_raw in product(args.k, args.te_feature_lag_sets, args.te_auto_lag_sets):
            configs.append(ScoreConfig(
                method="te_lagmax",
                lags=_parse_lag_set(lag_raw),
                k_spec=str(k_spec),
                auto_lags=_parse_lag_set(auto_raw),
                tefs_root=args.tefs_root,
                te_estimation_method=args.te_estimation_method,
            ))
    return configs


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run simple correlation and bivariate TE baselines on CauseMe experiments.")
    p.add_argument("--experiments-root", type=Path, required=True, help="Directory or .zip from CauseMe 'Download experiments'.")
    p.add_argument("--out", type=Path, default=Path("causeme_simple_score_outputs"))
    p.add_argument("--include-glob", default=None, help="Optional file glob under experiments-root, e.g. '*.txt'.")
    p.add_argument("--tefs-root", default=None, help="Folder containing tefs_local, folder containing tefs_local.zip, or direct tefs_local.zip path.")

    p.add_argument("--methods", nargs="+", default=["corr0", "corr_lagged", "te_lagmax"],
                   choices=["corr0", "corr_lagged", "te_lagmax"])
    p.add_argument("--corr-lags", default="1:6", help="Lag set for corr_lagged. Examples: '1:6', '0,1,2', '1'.")
    p.add_argument("--abs-corr", type=_str2bool, default=True, help="Use abs(correlation) as nonnegative confidence.")
    p.add_argument("--square-corr", action="store_true", help="Use corr^2 after abs/nonnegative transform.")

    p.add_argument("--k", nargs="+", default=["5"], help="TE k values. Use integers or 'sqrt'.")
    p.add_argument("--te-feature-lag-sets", nargs="+", default=["1:6"], help="TE source lag sets, e.g. '1:6' or '1' '2' '3'.")
    p.add_argument("--te-auto-lag-sets", nargs="+", default=["1"], help="Target auto-lags used in TE conditioning, e.g. '1' or '1,2'.")
    p.add_argument("--te-estimation-method", choices=["digamma", "log"], default="digamma")

    p.add_argument("--n-jobs", type=int, default=1, help="Outer parallelism over experiment files.")
    p.add_argument("--standardize", type=_str2bool, default=True)
    p.add_argument("--interpolate", type=_str2bool, default=True)
    p.add_argument("--transpose", action="store_true", help="Use if matrices are variables x time instead of time x variables.")
    p.add_argument("--output-format", choices=["npy", "csv", "txt"], default="npy")
    p.add_argument("--write-dummy-p-matrix", action="store_true", help="Write all-one p-value placeholders.")
    p.add_argument("--overwrite", dest="overwrite", action="store_true", default=True)
    p.add_argument("--no-overwrite", dest="overwrite", action="store_false")
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    root = _maybe_extract(args.experiments_root.expanduser().resolve(), args.out.resolve())

    files = find_experiment_files(root, args.include_glob)
    if not files:
        raise SystemExit(f"No experiment files found under {root}. Try --include-glob '*.txt' or check the extracted data layout.")

    print(f"Found {len(files)} experiment files under {root}")
    if args.dry_run:
        for f in files[:20]:
            print(" -", f)
        if len(files) > 20:
            print(f" ... {len(files) - 20} more")
        return

    configs = make_configs(args)
    if any(c.method == "te_lagmax" for c in configs):
        # Fail early if TEFS estimator is not importable.
        _import_te_estimator(args.tefs_root)

    zips: List[Path] = []
    for cfg in configs:
        zips.append(run_setting(files, root, args.out, cfg, args))

    index = pd.DataFrame({"submission_zip": [str(p) for p in zips]})
    index.to_csv(args.out / "submission_zips.csv", index=False)
    print(f"\nDone. Wrote {len(zips)} submission zip files. Index: {args.out / 'submission_zips.csv'}")


if __name__ == "__main__":
    main()
