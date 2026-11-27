#!/usr/bin/env python3
"""
Post-process a TEFS CauseMe matrix package using correlation or bivariate TE scores.

This script creates the three post-TEFS variants discussed for CLIM2/CauseMe:

  1) Correlation/TE ranked only inside TEFS support
       score = base_score                    if TEFS selected i -> j
               nontefs_multiplier*base_score otherwise

  2) TEFS-correlation mixture / TEFS bonus
       score = base_score * (1 + alpha * 1[TEFS selected i -> j])

  3) Filter TEFS selected links by correlation or TE importance
       keep only selected links that pass top-k or quantile filters per target.

The input TEFS zip must contain at least:

  val_matrix/<experiment>.npy
  lag_matrix/<experiment>.npy

The output is one CauseMe-uploadable zip per setting:

  <setting>.zip with val_matrix/ and lag_matrix/ at zip root.

Example:

  python make_tefs_corr_hybrids_causeme.py \
    --experiments-root FinalCLIM2_N-10_T-250.zip \
    --tefs-zip tefs_mixed_k15_l0-1_autol1.zip \
    --out tefs_corr_hybrids \
    --base-score corr_lagged --score-lags 1:6 \
    --support-multipliers 0 0.01 0.05 0.10 \
    --bonus-alphas 0.25 0.5 1.0 2.0 \
    --filter-top-k 2 3 4 --filter-score-modes base tefs product

For a TE-based filter/ranking signal instead of correlation, use:

  --base-score te_lagmax --tefs-root /path/to/project_or_tefs_local.zip --k 5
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
from io import BytesIO, StringIO
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from datetime import datetime
from zoneinfo import ZoneInfo

timestamp = datetime.now(ZoneInfo("Europe/Rome")).strftime("%Y%m%d_%H%M%S")

# -----------------------------------------------------------------------------
# Generic data loading, matching the existing CauseMe runners
# -----------------------------------------------------------------------------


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


def _num_tag(x: float | int | str) -> str:
    text = str(x).replace("-", "m").replace(".", "p")
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", text)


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
        "val_matrix", "p_matrix", "lag_matrix", "result", "score", "support",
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


# -----------------------------------------------------------------------------
# Base scores: correlation or bivariate lag-max TE
# -----------------------------------------------------------------------------


def _ensure_tefs_import(tefs_root: Optional[str]) -> None:
    if not tefs_root:
        return
    root = Path(tefs_root).expanduser().resolve()
    candidates: List[Path] = []
    if root.is_file():
        candidates.append(root)
    else:
        candidates.extend([root, root / "tefs_local.zip"])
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


@dataclass(frozen=True)
class BaseScoreConfig:
    base_score: str
    score_lags: Tuple[int, ...]
    abs_corr: bool = True
    square_corr: bool = False
    k_spec: str = "5"
    auto_lags: Tuple[int, ...] = (1,)
    tefs_root: Optional[str] = None
    te_estimation_method: str = "digamma"

    @property
    def name(self) -> str:
        if self.base_score == "corr0":
            base = "corr_abs_l0" if self.abs_corr else "corr_pos_l0"
        elif self.base_score == "corr_lagged":
            base = f"corr_abs_{_lag_tag(self.score_lags)}" if self.abs_corr else f"corr_pos_{_lag_tag(self.score_lags)}"
        elif self.base_score == "te_lagmax":
            base = f"te_bivar_lagmax_k{self.k_spec}_{_lag_tag(self.score_lags)}_auto{_lag_tag(self.auto_lags)}"
        else:
            base = self.base_score
        if self.square_corr and self.base_score.startswith("corr"):
            base += "_squared"
        return base


def _corr_1d(x: np.ndarray, y: np.ndarray, *, abs_corr: bool, square_corr: bool) -> float:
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
    r = abs(r) if abs_corr else max(0.0, r)
    if square_corr:
        r *= r
    return max(0.0, float(r))


def correlation_matrices(sample: pd.DataFrame, cfg: BaseScoreConfig) -> Tuple[np.ndarray, np.ndarray]:
    X = sample.to_numpy(dtype=float)
    t, n = X.shape
    vals = np.zeros((n, n), dtype="float32")
    lags = np.zeros((n, n), dtype="uint8")
    for source in range(n):
        for target in range(n):
            if source == target:
                continue
            best_score = -np.inf
            best_lag = 0
            for lag in cfg.score_lags:
                if lag == 0:
                    xs = X[:, source]
                    yt = X[:, target]
                else:
                    if lag >= t - 2:
                        continue
                    xs = X[:-lag, source]
                    yt = X[lag:, target]
                score = _corr_1d(xs, yt, abs_corr=cfg.abs_corr, square_corr=cfg.square_corr)
                if score > best_score:
                    best_score = score
                    best_lag = int(lag)
            vals[source, target] = max(0.0, float(best_score if np.isfinite(best_score) else 0.0))
            lags[source, target] = int(best_lag)
    np.fill_diagonal(vals, 0.0)
    np.fill_diagonal(lags, 0)
    return vals, lags


def te_lagmax_matrices(sample: pd.DataFrame, cfg: BaseScoreConfig) -> Tuple[np.ndarray, np.ndarray]:
    estimate_te = _import_te_estimator(cfg.tefs_root)
    X = sample.to_numpy(dtype=float)
    t, n = X.shape
    k = _resolve_k(cfg.k_spec, t)
    vals = np.zeros((n, n), dtype="float32")
    lags = np.zeros((n, n), dtype="uint8")
    empty_z = np.empty((t, 0), dtype=float)
    for source in range(n):
        source_arr = X[:, [source]]
        for target in range(n):
            if source == target:
                continue
            target_arr = X[:, [target]]
            best_score = -np.inf
            best_lag = 0
            for lag in cfg.score_lags:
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
                    raise RuntimeError(
                        f"TE failed for source={source}, target={target}, lag={lag}, k={k}: {exc}"
                    ) from exc
                if score > best_score:
                    best_score = score
                    best_lag = int(lag)
            vals[source, target] = max(0.0, float(best_score if np.isfinite(best_score) else 0.0))
            lags[source, target] = int(best_lag)
    np.fill_diagonal(vals, 0.0)
    np.fill_diagonal(lags, 0)
    vals = np.nan_to_num(vals, nan=0.0, posinf=0.0, neginf=0.0).astype("float32")
    return vals, lags


def compute_base_matrices(sample: pd.DataFrame, cfg: BaseScoreConfig) -> Tuple[np.ndarray, np.ndarray]:
    if cfg.base_score in {"corr0", "corr_lagged"}:
        return correlation_matrices(sample, cfg)
    if cfg.base_score == "te_lagmax":
        return te_lagmax_matrices(sample, cfg)
    raise ValueError(f"Unknown base score: {cfg.base_score}")


def _process_one_base_score(
    path_str: str,
    root_str: str,
    cfg_dict: Dict[str, object],
    transpose: bool,
    standardize: bool,
    interpolate: bool,
) -> Dict[str, object]:
    path = Path(path_str)
    root = Path(root_str)
    cfg = BaseScoreConfig(**cfg_dict)
    sample = load_timeseries(path, transpose=transpose, standardize=standardize, interpolate=interpolate)
    vals, lags = compute_base_matrices(sample, cfg)
    return {
        "experiment_id": _safe_stem(path, root),
        "input_file": str(path),
        "n_time": int(sample.shape[0]),
        "n_vars": int(sample.shape[1]),
        "base_matrix": vals,
        "base_lag_matrix": lags,
    }


# -----------------------------------------------------------------------------
# TEFS zip IO and output packaging
# -----------------------------------------------------------------------------


def _load_matrix_bytes(raw: bytes, suffix: str) -> np.ndarray:
    if suffix == ".npy":
        return np.load(BytesIO(raw), allow_pickle=False)
    text = raw.decode("utf-8")
    if suffix == ".csv":
        return np.loadtxt(StringIO(text), delimiter=",")
    return np.loadtxt(StringIO(text))


def read_matrix_package(zip_path: Path) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    vals: Dict[str, np.ndarray] = {}
    lags: Dict[str, np.ndarray] = {}
    with zipfile.ZipFile(zip_path) as zf:
        for name in zf.namelist():
            p = Path(name)
            if len(p.parts) < 2 or p.name.startswith("."):
                continue
            parent = p.parts[-2]
            stem = p.stem
            suffix = p.suffix.lower()
            if parent not in {"val_matrix", "lag_matrix"}:
                continue
            if suffix not in {".npy", ".csv", ".txt"}:
                continue
            arr = _load_matrix_bytes(zf.read(name), suffix)
            if parent == "val_matrix":
                vals[stem] = np.asarray(arr, dtype="float32")
            else:
                lags[stem] = np.asarray(arr, dtype="uint8")
    if not vals:
        raise ValueError(f"No val_matrix entries found in {zip_path}")
    missing_lags = sorted(set(vals) - set(lags))
    if missing_lags:
        raise ValueError(f"Missing lag_matrix entries for {len(missing_lags)} experiments, e.g. {missing_lags[:5]}")
    return vals, lags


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


def _choose_lags(
    vals: np.ndarray,
    support: np.ndarray,
    tefs_lags: np.ndarray,
    base_lags: np.ndarray,
    *,
    use_tefs_lag_on_support: bool = True,
) -> np.ndarray:
    out = np.zeros_like(base_lags, dtype="uint8")
    if use_tefs_lag_on_support:
        out[support] = tefs_lags[support]
        out[(~support) & (vals > 0.0)] = base_lags[(~support) & (vals > 0.0)]
    else:
        out[vals > 0.0] = base_lags[vals > 0.0]
    np.fill_diagonal(out, 0)
    return out


def _offdiag_mask(n: int) -> np.ndarray:
    return ~np.eye(n, dtype=bool)


def make_support_ranked(base_vals: np.ndarray, base_lags: np.ndarray, tefs_vals: np.ndarray, tefs_lags: np.ndarray, support_threshold: float, nontefs_multiplier: float) -> Tuple[np.ndarray, np.ndarray]:
    support = tefs_vals > support_threshold
    vals = base_vals.astype("float64") * np.where(support, 1.0, float(nontefs_multiplier))
    np.fill_diagonal(vals, 0.0)
    lags = _choose_lags(vals, support, tefs_lags, base_lags)
    return vals.astype("float32"), lags


def make_bonus_mixture(base_vals: np.ndarray, base_lags: np.ndarray, tefs_vals: np.ndarray, tefs_lags: np.ndarray, support_threshold: float, alpha: float) -> Tuple[np.ndarray, np.ndarray]:
    support = tefs_vals > support_threshold
    vals = base_vals.astype("float64") * (1.0 + float(alpha) * support.astype("float64"))
    np.fill_diagonal(vals, 0.0)
    lags = _choose_lags(vals, support, tefs_lags, base_lags)
    return vals.astype("float32"), lags


def _filtered_values_from_mode(tefs_vals: np.ndarray, base_vals: np.ndarray, keep: np.ndarray, mode: str) -> np.ndarray:
    if mode == "tefs":
        vals = tefs_vals.astype("float64") * keep
    elif mode == "base":
        vals = base_vals.astype("float64") * keep
    elif mode == "product":
        vals = tefs_vals.astype("float64") * base_vals.astype("float64") * keep
    else:
        raise ValueError(f"Unknown filter score mode: {mode}")
    np.fill_diagonal(vals, 0.0)
    return vals.astype("float32")


def make_tefs_filtered_topk(base_vals: np.ndarray, tefs_vals: np.ndarray, tefs_lags: np.ndarray, support_threshold: float, top_k: int, mode: str) -> Tuple[np.ndarray, np.ndarray]:
    n = tefs_vals.shape[0]
    support = tefs_vals > support_threshold
    keep = np.zeros_like(support, dtype=bool)
    for target in range(n):
        cand = np.flatnonzero(support[:, target])
        cand = cand[cand != target]
        if cand.size == 0:
            continue
        order = cand[np.argsort(base_vals[cand, target])[::-1]]
        keep[order[:max(0, int(top_k))], target] = True
    vals = _filtered_values_from_mode(tefs_vals, base_vals, keep, mode)
    lags = np.where(keep, tefs_lags, 0).astype("uint8")
    np.fill_diagonal(lags, 0)
    return vals, lags


def make_tefs_filtered_quantile(base_vals: np.ndarray, tefs_vals: np.ndarray, tefs_lags: np.ndarray, support_threshold: float, quantile: float, mode: str, min_keep_per_target: int = 1) -> Tuple[np.ndarray, np.ndarray]:
    n = tefs_vals.shape[0]
    support = tefs_vals > support_threshold
    keep = np.zeros_like(support, dtype=bool)
    q = float(quantile)
    for target in range(n):
        cand = np.flatnonzero(support[:, target])
        cand = cand[cand != target]
        if cand.size == 0:
            continue
        scores = base_vals[cand, target]
        thr = float(np.quantile(scores, q))
        selected = cand[scores >= thr]
        if selected.size < min_keep_per_target:
            order = cand[np.argsort(scores)[::-1]]
            selected = order[:min_keep_per_target]
        keep[selected, target] = True
    vals = _filtered_values_from_mode(tefs_vals, base_vals, keep, mode)
    lags = np.where(keep, tefs_lags, 0).astype("uint8")
    np.fill_diagonal(lags, 0)
    return vals, lags


def write_setting(
    name: str,
    out: Path,
    experiment_ids: Sequence[str],
    matrices: Dict[str, Tuple[np.ndarray, np.ndarray]],
    args: argparse.Namespace,
    meta: Dict[str, object],
) -> Path:
    setting_dir = out / name
    if setting_dir.exists() and args.overwrite:
        shutil.rmtree(setting_dir)
    val_dir = setting_dir / "val_matrix"
    lag_dir = setting_dir / "lag_matrix"
    p_dir = setting_dir / "p_matrix"
    manifest = []
    for exp_id in experiment_ids:
        vals, lags = matrices[exp_id]
        vals = np.nan_to_num(vals, nan=0.0, posinf=0.0, neginf=0.0).astype("float32")
        lags = np.asarray(lags, dtype="uint8")
        np.fill_diagonal(vals, 0.0)
        np.fill_diagonal(lags, 0)
        val_path = _save_matrix(val_dir / exp_id, vals, args.output_format)
        lag_path = _save_matrix(lag_dir / exp_id, lags, args.output_format)
        p_path = None
        if args.write_dummy_p_matrix:
            p_path = _save_matrix(p_dir / exp_id, np.ones_like(vals, dtype="float32"), args.output_format)
        offdiag = _offdiag_mask(vals.shape[0])
        manifest.append({
            "experiment_id": exp_id,
            "val_matrix": str(val_path.relative_to(setting_dir)),
            "lag_matrix": str(lag_path.relative_to(setting_dir)),
            "p_matrix": str(p_path.relative_to(setting_dir)) if p_path else "",
            "positive_offdiag": int(np.sum(vals[offdiag] > 0.0)),
            "mean_offdiag_score": float(np.mean(vals[offdiag])),
            "max_offdiag_score": float(np.max(vals[offdiag])),
        })
    pd.DataFrame(manifest).to_csv(setting_dir / "manifest.csv", index=False)
    with open(setting_dir / "method_meta.json", "w") as f:
        json.dump(meta, f, indent=2)
    return _zip_dir(setting_dir)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Create correlation/TE + TEFS hybrid CauseMe submissions.")
    p.add_argument("--experiments-root", type=Path, required=True, help="Directory or .zip from CauseMe 'Download experiments'.")
    p.add_argument("--tefs-zip", type=Path, required=True, help="TEFS output zip containing val_matrix/ and lag_matrix/.")
    p.add_argument("--out", type=Path, default=Path("tefs_corr_hybrid_outputs"))
    p.add_argument("--include-glob", default=None, help="Optional file glob under experiments-root, e.g. '*.txt'.")

    p.add_argument("--base-score", choices=["corr0", "corr_lagged", "te_lagmax"], default="corr_lagged")
    p.add_argument("--score-lags", default="1:6", help="Lags for corr_lagged or te_lagmax; examples: '1:6', '0,1', '1'.")
    p.add_argument("--abs-corr", type=_str2bool, default=True)
    p.add_argument("--square-corr", action="store_true")
    p.add_argument("--k", default="5", help="k for te_lagmax. Use integer or sqrt.")
    p.add_argument("--auto-lags", default="1", help="Target auto-lags for te_lagmax, e.g. '1' or '1,2'.")
    p.add_argument("--tefs-root", default=None, help="Folder containing tefs_local, folder containing tefs_local.zip, or direct tefs_local.zip path.")
    p.add_argument("--te-estimation-method", choices=["digamma", "log"], default="digamma")

    p.add_argument("--make", nargs="+", default=["support_rank", "bonus", "filter"], choices=["support_rank", "bonus", "filter"])
    p.add_argument("--support-threshold", type=float, default=0.0, help="TEFS val_matrix > threshold defines selected support.")
    p.add_argument("--support-multipliers", nargs="+", type=float, default=[0.0, 0.01, 0.05, 0.10], help="Non-TEFS multiplier for support-rank variants.")
    p.add_argument("--bonus-alphas", nargs="+", type=float, default=[0.25, 0.50, 1.0, 2.0], help="TEFS bonus alphas for score=base*(1+alpha*support).")
    p.add_argument("--filter-top-k", nargs="+", type=int, default=[2, 3, 4], help="Per-target top-k selected links kept by base score.")
    p.add_argument("--filter-quantiles", nargs="+", type=float, default=[], help="Per-target selected links kept if base score >= this quantile among selected links.")
    p.add_argument("--filter-score-modes", nargs="+", default=["base", "tefs", "product"], choices=["base", "tefs", "product"])

    p.add_argument("--n-jobs", type=int, default=1, help="Outer parallelism over experiment files.")
    p.add_argument("--standardize", type=_str2bool, default=True)
    p.add_argument("--interpolate", type=_str2bool, default=True)
    p.add_argument("--transpose", action="store_true")
    p.add_argument("--output-format", choices=["npy", "csv", "txt"], default="npy")
    p.add_argument("--write-dummy-p-matrix", action="store_true")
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
        raise SystemExit(f"No experiment files found under {root}. Try --include-glob '*.txt'.")

    tefs_vals_by_id, tefs_lags_by_id = read_matrix_package(args.tefs_zip.expanduser().resolve())
    experiment_ids = [_safe_stem(p, root) for p in files]
    missing = sorted(set(experiment_ids) - set(tefs_vals_by_id))
    extra = sorted(set(tefs_vals_by_id) - set(experiment_ids))
    if missing:
        raise SystemExit(
            f"TEFS zip is missing {len(missing)} experiment IDs from the data, e.g. {missing[:5]}. "
            f"Check --include-glob and that the experiments-root matches the TEFS run."
        )
    if extra:
        print(f"Warning: TEFS zip has {len(extra)} IDs not present in the data, e.g. {extra[:5]}", flush=True)

    print(f"Found {len(files)} experiment files under {root}")
    print(f"Found {len(tefs_vals_by_id)} TEFS matrices in {args.tefs_zip}")
    if args.dry_run:
        for pth, exp_id in list(zip(files, experiment_ids))[:20]:
            print(f" - {exp_id}: {pth}")
        return

    cfg = BaseScoreConfig(
        base_score=args.base_score,
        score_lags=_parse_lag_set(args.score_lags),
        abs_corr=bool(args.abs_corr),
        square_corr=bool(args.square_corr),
        k_spec=str(args.k),
        auto_lags=_parse_lag_set(args.auto_lags),
        tefs_root=args.tefs_root,
        te_estimation_method=args.te_estimation_method,
    )
    if cfg.base_score == "te_lagmax":
        _import_te_estimator(cfg.tefs_root)

    print(f"Computing base score: {cfg.name}", flush=True)
    cfg_dict = asdict(cfg)
    base_by_id: Dict[str, Dict[str, object]] = {}
    if args.n_jobs == 1:
        for idx, path in enumerate(files, 1):
            exp_id = _safe_stem(path, root)
            print(f"[{idx}/{len(files)}] {exp_id}", flush=True)
            rec = _process_one_base_score(str(path), str(root), cfg_dict, args.transpose, args.standardize, args.interpolate)
            base_by_id[str(rec["experiment_id"])] = rec
    else:
        with ProcessPoolExecutor(max_workers=args.n_jobs) as ex:
            futures = {
                ex.submit(
                    _process_one_base_score,
                    str(path), str(root), cfg_dict,
                    args.transpose, args.standardize, args.interpolate,
                ): path for path in files
            }
            done = 0
            for fut in as_completed(futures):
                done += 1
                rec = fut.result()
                base_by_id[str(rec["experiment_id"])] = rec
                print(f"[{done}/{len(files)}] {rec['experiment_id']}", flush=True)

    zips: List[Path] = []

    if "support_rank" in args.make:
        for mult in args.support_multipliers:
            name = f"{cfg.name}_inside_tefs_x{_num_tag(mult)}"
            matrices: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
            for exp_id in experiment_ids:
                matrices[exp_id] = make_support_ranked(
                    np.asarray(base_by_id[exp_id]["base_matrix"]),
                    np.asarray(base_by_id[exp_id]["base_lag_matrix"]),
                    tefs_vals_by_id[exp_id],
                    tefs_lags_by_id[exp_id],
                    args.support_threshold,
                    float(mult),
                )
            zips.append(write_setting(name, args.out, experiment_ids, matrices, args, {
                "variant": "base_score_ranked_inside_tefs_support",
                "formula": "base_score if TEFS selected else nontefs_multiplier * base_score",
                "base_score_config": asdict(cfg),
                "nontefs_multiplier": float(mult),
                "support_threshold": float(args.support_threshold),
            }))

    if "bonus" in args.make:
        for alpha in args.bonus_alphas:
            name = f"{cfg.name}_tefs_bonus_a{_num_tag(alpha)}"
            matrices = {}
            for exp_id in experiment_ids:
                matrices[exp_id] = make_bonus_mixture(
                    np.asarray(base_by_id[exp_id]["base_matrix"]),
                    np.asarray(base_by_id[exp_id]["base_lag_matrix"]),
                    tefs_vals_by_id[exp_id],
                    tefs_lags_by_id[exp_id],
                    args.support_threshold,
                    float(alpha),
                )
            zips.append(write_setting(name, args.out, experiment_ids, matrices, args, {
                "variant": "base_score_with_tefs_support_bonus",
                "formula": "base_score * (1 + alpha * I[TEFS selected])",
                "base_score_config": asdict(cfg),
                "alpha": float(alpha),
                "support_threshold": float(args.support_threshold),
            }))

    if "filter" in args.make:
        for top_k in args.filter_top_k:
            for mode in args.filter_score_modes:
                name = f"tefs_filtered_by_{cfg.name}_top{top_k}_score{mode}"
                matrices = {}
                for exp_id in experiment_ids:
                    matrices[exp_id] = make_tefs_filtered_topk(
                        np.asarray(base_by_id[exp_id]["base_matrix"]),
                        tefs_vals_by_id[exp_id],
                        tefs_lags_by_id[exp_id],
                        args.support_threshold,
                        int(top_k),
                        mode,
                    )
                zips.append(write_setting(name, args.out, experiment_ids, matrices, args, {
                    "variant": "tefs_support_filtered_per_target_topk_by_base_score",
                    "formula": f"keep top {top_k} selected sources per target ranked by base_score; output score mode={mode}",
                    "base_score_config": asdict(cfg),
                    "top_k": int(top_k),
                    "filter_score_mode": mode,
                    "support_threshold": float(args.support_threshold),
                }))
        for quantile in args.filter_quantiles:
            for mode in args.filter_score_modes:
                name = f"tefs_filtered_by_{cfg.name}_q{_num_tag(quantile)}_score{mode}"
                matrices = {}
                for exp_id in experiment_ids:
                    matrices[exp_id] = make_tefs_filtered_quantile(
                        np.asarray(base_by_id[exp_id]["base_matrix"]),
                        tefs_vals_by_id[exp_id],
                        tefs_lags_by_id[exp_id],
                        args.support_threshold,
                        float(quantile),
                        mode,
                    )
                zips.append(write_setting(name, args.out, experiment_ids, matrices, args, {
                    "variant": "tefs_support_filtered_per_target_quantile_by_base_score",
                    "formula": f"keep selected sources per target with base_score >= quantile {quantile}; output score mode={mode}",
                    "base_score_config": asdict(cfg),
                    "quantile": float(quantile),
                    "filter_score_mode": mode,
                    "support_threshold": float(args.support_threshold),
                }))

    pd.DataFrame({"submission_zip": [str(p) for p in zips]}).to_csv(args.out / "submission_zips.csv", index=False)
    print(f"\nDone. Wrote {len(zips)} zip files. Index: {args.out / 'submission_zips.csv'}")


if __name__ == "__main__":
    main()
