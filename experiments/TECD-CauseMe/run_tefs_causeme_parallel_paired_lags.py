#!/usr/bin/env python3
"""
Run TEFS-style methods on downloaded CauseMe experiments and create uploadable
matrix packages for the CauseMe portal.

Input:  a directory, or a .zip extracted/downloaded from a CauseMe model page.
        Data files are read recursively as numeric time-series matrices (T x N).
Output: one folder and one .zip per hyperparameter setting, containing:
        val_matrix/<experiment>.npy  scores, source rows -> target columns
        lag_matrix/<experiment>.npy  selected lag for each source -> target score
        optionally p_matrix/<experiment>.npy with dummy p-values of 1.0

Example:
  python run_tefs_causeme_parallel_paired_lags.py \
      --experiments-root FinalCLIM_experiments \
      --out results_finalclim_tefs \
      --tefs-root /path/to/project_containing_tefs_local \
      --n-jobs 8
"""
from __future__ import annotations

import argparse
import json
import math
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


PIPELINES: Dict[str, Tuple[str, str]] = {
    "group": ("group", "none"),
    "hier": ("hier", "none"),
    "mixed": ("mixed", "none"),
    "group_hier": ("hier", "group"),
    "group_mixed": ("mixed", "group"),
    "group_hier_mixed": ("mixed", "group_hier"),
}

DEFAULT_PIPELINES = [
    #"group",
    #"group_hier",
    "group_mixed",
    "group_hier_mixed",
    #"hier",
    "mixed",
]
DEFAULT_FEATURE_LAG_SETS = ["0", "0,1", "1", "0,1,2", "1,2"]
DEFAULT_AUTO_LAG_SETS = ["1", "1,2"]
DEFAULT_K = ["5", "10", "20", "sqrt"]


@dataclass(frozen=True)
class MethodConfig:
    pipeline_id: str
    selection_mode: str
    prescreen: str
    feature_lags: Tuple[int, ...]
    auto_lags: Tuple[int, ...]
    k_spec: str
    n_jobs: int
    direction: str
    estimation_type: str
    thresh: float
    full_fit: bool
    use_early_stop_summary: bool
    summary_threshold: Optional[float]
    summary_n_features: Optional[int]
    prescreen_group_threshold: Optional[float]
    prescreen_group_n_features: Optional[int]
    prescreen_hier_threshold: Optional[float]
    prescreen_hier_n_features: Optional[int]


def _str2bool(v: str | bool) -> bool:
    if isinstance(v, bool):
        return v
    x = str(v).strip().lower()
    if x in {"1", "true", "t", "yes", "y"}:
        return True
    if x in {"0", "false", "f", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError(f"Cannot parse boolean from {v!r}")


def _parse_lag_set(s: str) -> Tuple[int, ...]:
    vals = tuple(sorted({int(x) for x in re.split(r"[,;:\s]+", s.strip()) if x != ""}))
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


def _ensure_tefs_import(tefs_root: Optional[str]) -> None:
    if tefs_root:
        root = str(Path(tefs_root).expanduser().resolve())
        if root not in sys.path:
            sys.path.insert(0, root)


def _import_tefs_selection_modes():
    from tefs_local.selection_modes import TEFSSelectionModes

    return TEFSSelectionModes


def _import_tefs_estimators():
    from tefs_local.estimation import (
        estimate_conditional_transfer_entropy,
        estimate_conditional_mutual_information_for_TEFS,
    )

    return estimate_conditional_transfer_entropy, estimate_conditional_mutual_information_for_TEFS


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
    bad = {"truth", "target", "label", "causal", "graph", "readme", "meta", "manifest", "val_matrix", "p_matrix", "lag_matrix", "result", "score"}
    text = "/".join(p.lower() for p in path.parts)
    return not any(b in text for b in bad)


def find_experiment_files(root: Path, include_glob: Optional[str] = None) -> List[Path]:
    if include_glob:
        files = [p for p in root.rglob(include_glob) if p.is_file()]
    else:
        #for p in root.rglob("*"): print(p)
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
        # CauseMe text files are numeric matrices; this also survives headers by coercing to numeric.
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


def _make_lagged_column(x: np.ndarray, lag: int) -> np.ndarray:
    x = np.asarray(x).reshape(-1)
    out = np.full(x.shape[0], np.nan, dtype=float)
    if lag == 0:
        out[:] = x.astype(float)
    else:
        out[lag:] = x[:-lag].astype(float)
    return out.reshape(-1, 1)


def _build_variable_block(features_df: pd.DataFrame, selected_lags: Dict[str, List[int]], variables: Sequence[str]) -> np.ndarray:
    cols: List[np.ndarray] = []
    for var in variables:
        if var not in features_df.columns:
            continue
        for lag in sorted(selected_lags.get(var, [])):
            cols.append(_make_lagged_column(features_df[var].to_numpy(), int(lag)))
    return np.hstack(cols) if cols else np.empty((len(features_df), 0))


def _estimate_score(x_block: np.ndarray, target: np.ndarray, z_block: np.ndarray, cfg: MethodConfig, k: int) -> float:
    est_te, est_cmi = _import_tefs_estimators()
    if x_block.size == 0:
        return 0.0
    if z_block.size == 0:
        z_block = np.empty((x_block.shape[0], 0))
    if cfg.estimation_type == "TE_knn":
        score = est_te(
            X=x_block,
            Y=target,
            Z=z_block,
            k=k,
            cycle_len=None,
            lag_features=[0],
            lag_target=list(cfg.auto_lags),
            lag_conditioning=[0],
        )
    else:
        score = est_cmi(
            X=x_block,
            Y=target,
            Z=z_block,
            k=k,
            cycle_len=None,
            lag_features=[0],
            lag_target=list(cfg.auto_lags),
            lag_conditioning=[0],
        )
    return max(0.0, float(score))


def _get_summary(model, cfg: MethodConfig):
    if cfg.summary_n_features is not None:
        return model.get_selection_summary(n_features=cfg.summary_n_features)
    if cfg.summary_threshold is not None:
        return model.get_selection_summary(threshold=cfg.summary_threshold)
    return model.get_selection_summary(use_early_stop=cfg.use_early_stop_summary)


def _extract_atom_scores(model) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for iteration in getattr(model, "result_", []) or []:
        for atom_name, raw_val in iteration.get("feature_scores", {}).items():
            key = str(atom_name)
            out[key] = max(out.get(key, 0.0), max(0.0, float(raw_val)))
    return out


def _best_lag(var: str, lags: Sequence[int], atom_scores: Dict[str, float]) -> int:
    if not lags:
        return 0
    best = sorted(lags)[0]
    best_score = -math.inf
    for lag in sorted(lags):
        score = atom_scores.get(f"{var}@lag{lag}", atom_scores.get(f"{var}_lag{lag}", -math.inf))
        if score > best_score:
            best = int(lag)
            best_score = float(score)
    return int(best)


def tefs_causeme_matrices(sample: pd.DataFrame, cfg: MethodConfig) -> Tuple[np.ndarray, np.ndarray, Dict[str, object]]:
    TEFSSelectionModes = _import_tefs_selection_modes()
    cols = list(sample.columns)
    n_vars = len(cols)
    k = _resolve_k(cfg.k_spec, len(sample))

    # CauseMe convention: matrix[source, target] = confidence for source -> target.
    val_matrix = np.zeros((n_vars, n_vars), dtype="float32")
    lag_matrix = np.zeros((n_vars, n_vars), dtype="uint8")
    support_meta: Dict[str, object] = {"resolved_k": k, "targets": {}}

    for target_idx, target_name in enumerate(cols):
        source_cols = [c for c in cols if c != target_name]
        features_df = sample[source_cols].copy()
        target = sample[[target_name]].to_numpy()

        model = TEFSSelectionModes(
            features=features_df.to_numpy(),
            target=target,
            lag_features=list(cfg.feature_lags),
            lag_target=list(cfg.auto_lags),
            direction=cfg.direction,
            k=k,
            verbose=0,
            var_names=source_cols,
            n_jobs=cfg.n_jobs,
            cycle_len=None,
            full_fit=cfg.full_fit,
            known_conditioning=None,
            estimation_type=cfg.estimation_type,
            thresh=cfg.thresh,
            selection_mode=cfg.selection_mode,
            prescreen=cfg.prescreen,
            prescreen_group_threshold=cfg.prescreen_group_threshold,
            prescreen_group_n_features=cfg.prescreen_group_n_features,
            prescreen_hier_threshold=cfg.prescreen_hier_threshold,
            prescreen_hier_n_features=cfg.prescreen_hier_n_features,
        )
        model.fit()
        summary = _get_summary(model, cfg)
        atom_scores = _extract_atom_scores(model)

        selected_lags = {
            str(var): sorted(int(lag) for lag in lags)
            for var, lags in getattr(summary, "selected_lag_dict", {}).items()
        }
        selected_vars = list(getattr(summary, "selected_variables", []))

        for source_name in selected_vars:
            if source_name == target_name:
                continue
            # If group selection does not report lags, treat the whole requested lag set as the selected group.
            selected_lags.setdefault(source_name, list(cfg.feature_lags))
            x_block = _build_variable_block(features_df, selected_lags, [source_name])
            z_vars = [v for v in selected_vars if v != source_name]
            z_block = _build_variable_block(features_df, selected_lags, z_vars)
            source_idx = cols.index(source_name)
            val_matrix[source_idx, target_idx] = _estimate_score(x_block, target, z_block, cfg, k)
            lag_matrix[source_idx, target_idx] = _best_lag(source_name, selected_lags[source_name], atom_scores)

        support_meta["targets"][target_name] = {
            "selected_variables": selected_vars,
            "selected_atoms": list(getattr(summary, "selected_atoms", [])),
            "selected_lag_dict": selected_lags,
        }

    np.fill_diagonal(val_matrix, 0.0)
    np.fill_diagonal(lag_matrix, 0)
    val_matrix = np.nan_to_num(val_matrix, nan=0.0, posinf=0.0, neginf=0.0).astype("float32")
    return val_matrix, lag_matrix, support_meta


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


def _run_one_experiment_worker(payload: Tuple[int, Path, Path, MethodConfig, dict]) -> dict:
    """Load and process one CauseMe dataset. Kept top-level for multiprocessing."""
    idx, path, root, cfg, opts = payload
    _ensure_tefs_import(opts.get("tefs_root"))
    exp_id = _safe_stem(path, root)
    sample = load_timeseries(
        path,
        transpose=bool(opts["transpose"]),
        standardize=bool(opts["standardize"]),
        interpolate=bool(opts["interpolate"]),
    )
    vals, lags, support = tefs_causeme_matrices(sample, cfg)
    return {
        "idx": idx,
        "path": path,
        "exp_id": exp_id,
        "n_time": int(sample.shape[0]),
        "n_vars": int(sample.shape[1]),
        "resolved_k": int(support["resolved_k"]),
        "vals": vals,
        "lags": lags,
        "support": support,
    }


def _write_experiment_result(result: dict, setting_dir: Path, val_dir: Path, lag_dir: Path, p_dir: Path, support_dir: Path, args: argparse.Namespace) -> dict:
    exp_id = result["exp_id"]
    vals = result["vals"]
    lags = result["lags"]
    val_path = _save_matrix(val_dir / exp_id, vals, args.output_format)
    lag_path = _save_matrix(lag_dir / exp_id, lags, args.output_format)
    p_path = None
    if args.write_dummy_p_matrix:
        p_path = _save_matrix(p_dir / exp_id, np.ones_like(vals, dtype="float32"), args.output_format)
    if args.write_supports:
        support_path = support_dir / f"{exp_id}.json"
        support_path.parent.mkdir(parents=True, exist_ok=True)
        with open(support_path, "w") as f:
            json.dump(result["support"], f, indent=2)
    return {
        "experiment_id": exp_id,
        "input_file": str(result["path"]),
        "n_time": int(result["n_time"]),
        "n_vars": int(result["n_vars"]),
        "resolved_k": int(result["resolved_k"]),
        "val_matrix": str(val_path.relative_to(setting_dir)),
        "lag_matrix": str(lag_path.relative_to(setting_dir)),
        "p_matrix": str(p_path.relative_to(setting_dir)) if p_path else "",
    }


def run_setting(files: Sequence[Path], root: Path, out: Path, cfg: MethodConfig, args: argparse.Namespace) -> Path:
    name = f"tefs_{cfg.pipeline_id}_k{cfg.k_spec}_{_lag_tag(cfg.feature_lags)}_auto{_lag_tag(cfg.auto_lags)}"
    setting_dir = out / name
    val_dir = setting_dir / "val_matrix"
    lag_dir = setting_dir / "lag_matrix"
    p_dir = setting_dir / "p_matrix"
    support_dir = setting_dir / "supports"
    manifest = []

    print(f"\n=== {name} ===", flush=True)
    opts = {
        "transpose": args.transpose,
        "standardize": args.standardize,
        "interpolate": args.interpolate,
        "tefs_root": args.tefs_root,
    }
    payloads = [(i, path, root, cfg, opts) for i, path in enumerate(files)]
    results: List[Optional[dict]] = [None] * len(payloads)

    if args.sample_jobs <= 1:
        for n, payload in enumerate(payloads, 1):
            print(f"[{n}/{len(files)}] {_safe_stem(payload[1], root)}", flush=True)
            result = _run_one_experiment_worker(payload)
            results[result["idx"]] = result
    else:
        with ProcessPoolExecutor(max_workers=args.sample_jobs) as ex:
            futures = [ex.submit(_run_one_experiment_worker, payload) for payload in payloads]
            for n, fut in enumerate(as_completed(futures), 1):
                result = fut.result()
                results[result["idx"]] = result
                print(f"[{n}/{len(files)}] completed {result['exp_id']}", flush=True)

    for result in results:
        if result is None:
            raise RuntimeError("Internal error: missing worker result")
        manifest.append(_write_experiment_result(result, setting_dir, val_dir, lag_dir, p_dir, support_dir, args))

    pd.DataFrame(manifest).to_csv(setting_dir / "manifest.csv", index=False)
    with open(setting_dir / "method_meta.json", "w") as f:
        json.dump(asdict(cfg) | {"dummy_p_matrix": bool(args.write_dummy_p_matrix), "sample_jobs": int(args.sample_jobs)}, f, indent=2)
    return _zip_dir(setting_dir)


def _iter_lag_settings(args: argparse.Namespace):
    """Yield (feature_lags_raw, auto_lags_raw) according to the requested lag-grid mode.

    In paired mode:
      - if both lists have the same length, pair by position;
      - if there is exactly one auto-lag set, reuse it for every feature-lag set.

    In cartesian mode, keep the original behavior.
    """
    if args.lag_grid_mode == "cartesian":
        yield from product(args.feature_lag_sets, args.auto_lag_sets)
        return

    if len(args.auto_lag_sets) == 1:
        for feature_lags_raw in args.feature_lag_sets:
            yield feature_lags_raw, args.auto_lag_sets[0]
        return

    if len(args.feature_lag_sets) != len(args.auto_lag_sets):
        raise SystemExit(
            "With --lag-grid-mode paired, provide either one --auto-lag-sets value "
            "to reuse for all feature lag sets, or the same number of feature and auto lag sets.\n"
            f"Got {len(args.feature_lag_sets)} feature-lag sets and {len(args.auto_lag_sets)} auto-lag sets."
        )

    yield from zip(args.feature_lag_sets, args.auto_lag_sets)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run TEFS methods on CauseMe experiments and create matrix zip submissions.")
    p.add_argument("--experiments-root", type=Path, required=True, help="Directory or .zip from CauseMe 'Download experiments'.")
    p.add_argument("--out", type=Path, default=Path("causeme_tefs_outputs"))
    p.add_argument("--include-glob", default=None, help="Optional file glob under experiments-root, e.g. '*.txt'.")
    p.add_argument("--tefs-root", default=None, help="Folder containing tefs_local, if it is not already importable.")

    p.add_argument("--pipelines", nargs="+", default=DEFAULT_PIPELINES, choices=list(PIPELINES))
    p.add_argument("--k", nargs="+", default=DEFAULT_K, help="Use integers or 'sqrt' for int(sqrt(sample_size)).")
    p.add_argument("--feature-lag-sets", nargs="+", default=DEFAULT_FEATURE_LAG_SETS, help="Examples: 0 0,1 1 0,1,2 1,2")
    p.add_argument("--auto-lag-sets", nargs="+", default=DEFAULT_AUTO_LAG_SETS, help="Examples: 1 1,2")
    p.add_argument(
        "--lag-grid-mode",
        choices=["paired", "cartesian"],
        default="paired",
        help=(
            "paired: pair feature/auto lag sets by position, or reuse one auto-lag set for all feature sets; "
            "cartesian: run every feature-lag set with every auto-lag set, the old behavior."
        ),
    )

    p.add_argument("--n-jobs", type=int, default=1, help="Inner TEFS parallelism per target.")
    p.add_argument("--sample-jobs", type=int, default=1, help="Parallel workers across CauseMe datasets within each setting.")
    p.add_argument("--direction", choices=["forward", "backward"], default="backward")
    p.add_argument("--estimation-type", choices=["TE_knn", "CMI_knn"], default="TE_knn")
    p.add_argument("--thresh", type=float, default=0.0)
    p.add_argument("--full-fit", type=_str2bool, default=False)
    p.add_argument("--use-early-stop-summary", type=_str2bool, default=True)
    p.add_argument("--summary-threshold", type=float, default=None)
    p.add_argument("--summary-n-features", type=int, default=None)
    p.add_argument("--prescreen-group-threshold", type=float, default=None)
    p.add_argument("--prescreen-group-n-features", type=int, default=None)
    p.add_argument("--prescreen-hier-threshold", type=float, default=None)
    p.add_argument("--prescreen-hier-n-features", type=int, default=None)

    p.add_argument("--standardize", type=_str2bool, default=True)
    p.add_argument("--interpolate", type=_str2bool, default=True)
    p.add_argument("--transpose", action="store_true", help="Use if downloaded matrices are variables x time instead of time x variables.")
    p.add_argument("--output-format", choices=["npy", "csv", "txt"], default="npy")
    p.add_argument("--write-dummy-p-matrix", action="store_true", help="Write all-one p-value matrices. These are placeholders, not calibrated p-values.")
    p.add_argument("--write-supports", type=_str2bool, default=True)
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    root = _maybe_extract(args.experiments_root.expanduser().resolve(), args.out.resolve())
    _ensure_tefs_import(args.tefs_root)

    files = find_experiment_files(root, args.include_glob)
    if not files:
        raise SystemExit(f"No experiment files found under {root}. Try --include-glob '*.txt' or check the extracted data layout.")

    print(f"Found {len(files)} experiment files under {root}")
    if args.sample_jobs > 1 and args.n_jobs > 1:
        print(
            f"[warn] --sample-jobs={args.sample_jobs} and --n-jobs={args.n_jobs} are both > 1; "
            "this can oversubscribe CPU cores.",
            flush=True,
        )
    if args.dry_run:
        for f in files[:20]:
            print(" -", f)
        if len(files) > 20:
            print(f" ... {len(files) - 20} more")
        return

    lag_settings = list(_iter_lag_settings(args))
    print(
        f"Lag grid mode: {args.lag_grid_mode}; running {len(lag_settings)} feature/auto lag setting(s): "
        + ", ".join(f"features={f} auto={a}" for f, a in lag_settings),
        flush=True,
    )

    zips: List[Path] = []
    for pipeline_id, k_spec in product(args.pipelines, args.k):
        for feature_lags_raw, auto_lags_raw in lag_settings:
            selection_mode, prescreen = PIPELINES[pipeline_id]
            cfg = MethodConfig(
                pipeline_id=pipeline_id,
                selection_mode=selection_mode,
                prescreen=prescreen,
                feature_lags=_parse_lag_set(feature_lags_raw),
                auto_lags=_parse_lag_set(auto_lags_raw),
                k_spec=str(k_spec),
                n_jobs=args.n_jobs,
                direction=args.direction,
                estimation_type=args.estimation_type,
                thresh=args.thresh,
                full_fit=args.full_fit,
                use_early_stop_summary=args.use_early_stop_summary,
                summary_threshold=args.summary_threshold,
                summary_n_features=args.summary_n_features,
                prescreen_group_threshold=args.prescreen_group_threshold,
                prescreen_group_n_features=args.prescreen_group_n_features,
                prescreen_hier_threshold=args.prescreen_hier_threshold,
                prescreen_hier_n_features=args.prescreen_hier_n_features,
            )
            zips.append(run_setting(files, root, args.out, cfg, args))

    index = pd.DataFrame({"submission_zip": [str(p) for p in zips]})
    index.to_csv(args.out / "submission_zips.csv", index=False)
    print(f"\nDone. Wrote {len(zips)} submission zip files. Index: {args.out / 'submission_zips.csv'}")


if __name__ == "__main__":
    main()
