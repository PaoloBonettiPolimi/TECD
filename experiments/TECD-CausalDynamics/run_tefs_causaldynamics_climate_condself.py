#!/usr/bin/env python3
"""
Run TEFS with conditional autoregressive self-link scores on one CausalDynamics
experiment directory, including the Climate tier.

This runner supports:
  data/climate/coupled_atmos_ocean   (MAOOAM; typically one graph)
  data/climate/coupled_enso          (ENSO; typically multiple graphs)

Required files in the selected experiment directory:
  data/*.nc
  eval/<baseline>/*.nc

First run:
  audit_causaldynamics_experiment_baselines.py
to obtain baseline_metrics_per_system.csv. This runner then uses the
intersection of system IDs for which all ten supplied baselines have results.

Lag-1 headline protocol:
  source lags = [1]
  target-history lags = [1]

Cross-edge score:
  I(X(t-1); Y(t) | Y(t-1), Z(t-1))

Diagonal score:
  I(Y(t-1); Y(t) | Z_selected(t-1))

The CausalDynamics loader follows the repository eval.py:
- use adjacency_matrix_summary where present, otherwise adjacency_matrix;
- if time_series is 4D, retain component 0;
- transform time,trajectory,variable to trajectory,time,variable;
- z-standardize within each system file over trajectories and time.

Smoke test:
  python run_tefs_causaldynamics_climate_condself.py \
    --data-dir /path/to/data/climate/coupled_atmos_ocean \
    --baseline-metrics audit_maooam/baseline_metrics_per_system.csv \
    --tefs-root /path/to/project \
    --out results_tefs_maooam_smoke \
    --max-systems 1 --max-trajectories 1 \
    --pipelines mixed --k 5 --feature-lag-sets 1 --auto-lag-sets 1
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from dataclasses import asdict, dataclass
from itertools import product
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from cd_experiment_runner_common import (
    causal_dynamics_scores,
    load_causaldynamics_netcdf,
    save_json,
    select_experiment_matched_files,
    write_method_summary,
)


PIPELINES: Dict[str, Tuple[str, str]] = {
    "group": ("group", "none"),
    "hier": ("hier", "none"),
    "mixed": ("mixed", "none"),
    "group_hier": ("hier", "group"),
    "group_mixed": ("mixed", "group"),
    "group_hier_mixed": ("mixed", "group_hier"),
}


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


def str2bool(value: str | bool) -> bool:
    if isinstance(value, bool):
        return value
    value = str(value).strip().lower()
    if value in {"1", "true", "t", "yes", "y"}:
        return True
    if value in {"0", "false", "f", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError(f"Cannot parse boolean from {value!r}")


def parse_lag_set(text: str) -> Tuple[int, ...]:
    values = tuple(
        sorted(
            {
                int(value)
                for value in re.split(r"[,;:\s]+", text.strip())
                if value != ""
            }
        )
    )
    if not values:
        raise argparse.ArgumentTypeError(f"Empty lag set: {text!r}")
    if any(value < 0 for value in values):
        raise argparse.ArgumentTypeError(f"Lags must be non-negative: {text!r}")
    return values


def lag_tag(lags: Sequence[int]) -> str:
    return "l" + "-".join(str(value) for value in lags)


def resolve_k(k_spec: str, n_time: int) -> int:
    value = str(k_spec).strip().lower()
    if value in {"sqrt", "-1", "0"}:
        return max(1, int(math.sqrt(n_time)))
    return max(1, int(value))


def ensure_tefs_import(tefs_root: Optional[str]) -> None:
    if tefs_root:
        resolved = str(Path(tefs_root).expanduser().resolve())
        if resolved not in sys.path:
            sys.path.insert(0, resolved)


def import_tefs_selection_modes():
    from tefs_local.selection_modes import TEFSSelectionModes
    return TEFSSelectionModes


def import_tefs_estimators():
    from tefs_local.estimation import (
        estimate_conditional_mutual_information_for_TEFS,
        estimate_conditional_transfer_entropy,
    )
    return estimate_conditional_transfer_entropy, estimate_conditional_mutual_information_for_TEFS


def make_lagged_column(series: np.ndarray, lag: int) -> np.ndarray:
    series = np.asarray(series).reshape(-1)
    out = np.full(series.shape[0], np.nan, dtype=float)
    if lag == 0:
        out[:] = series.astype(float)
    else:
        out[lag:] = series[:-lag].astype(float)
    return out.reshape(-1, 1)


def build_variable_block(
    features_df: pd.DataFrame,
    selected_lags: Dict[str, List[int]],
    variables: Sequence[str],
) -> np.ndarray:
    columns: list[np.ndarray] = []
    for variable in variables:
        if variable not in features_df.columns:
            continue
        for lag in sorted(selected_lags.get(variable, [])):
            columns.append(make_lagged_column(features_df[variable].to_numpy(), int(lag)))
    return np.hstack(columns) if columns else np.empty((len(features_df), 0))


def estimate_cross_score(
    *,
    prelagged_x: np.ndarray,
    target: np.ndarray,
    prelagged_z: np.ndarray,
    cfg: MethodConfig,
    k: int,
) -> float:
    """
    Score already lagged source/conditioning blocks.

    `prelagged_x` and `prelagged_z` have been built from raw time series using
    cfg.feature_lags. Hence `lag_features=[0]` and `lag_conditioning=[0]`
    below refer to those pre-lagged blocks, not raw contemporaneous variables.
    """
    estimate_te, estimate_cmi = import_tefs_estimators()

    if prelagged_x.size == 0:
        return 0.0
    if prelagged_z.size == 0:
        prelagged_z = np.empty((prelagged_x.shape[0], 0))

    common_kwargs = dict(
        X=prelagged_x,
        Y=target,
        Z=prelagged_z,
        k=k,
        cycle_len=None,
        lag_features=[0],
        lag_target=list(cfg.auto_lags),
        lag_conditioning=[0],
    )

    score = (
        estimate_te(**common_kwargs)
        if cfg.estimation_type == "TE_knn"
        else estimate_cmi(**common_kwargs)
    )
    return max(0.0, float(score))


def estimate_self_score(
    series: np.ndarray,
    *,
    prelagged_z: np.ndarray,
    candidate_lags: Sequence[int],
    k: int,
) -> tuple[float, int]:
    """
    Score the autoregressive component with conditional self information:

        I(Y(t-L); Y(t) | Z_selected(t-1))

    `prelagged_z` is constructed from the TEFS-selected non-target candidates
    at their selected raw feature lags. For the headline lag-1 protocol, this
    is exactly Z_selected(t-1).

    This is a conditional mutual information score, not an additional
    directional TE computation. It uses the same kNN information-estimation
    family and conditioning style as the cross-edge TE score, removing the
    previous unconditional-versus-conditional diagonal mismatch.
    """
    _, estimate_cmi = import_tefs_estimators()
    positive_lags = sorted({int(lag) for lag in candidate_lags if int(lag) > 0})
    if not positive_lags:
        raise ValueError("Self-link scoring needs a positive source lag.")

    values = np.asarray(series, dtype=float).reshape(-1, 1)
    z = np.asarray(prelagged_z, dtype=float)
    if z.size == 0:
        z = np.empty((len(values), 0), dtype=float)
    elif z.ndim == 1:
        z = z.reshape(-1, 1)

    best_score, best_lag = -np.inf, positive_lags[0]
    for lag in positive_lags:
        value = estimate_cmi(
            X=values,
            Y=values,
            Z=z,
            k=k,
            cycle_len=None,
            lag_features=[lag],
            lag_target=[0],
            # Z has already been shifted to the selected raw feature lag(s).
            lag_conditioning=[0],
        )
        value = max(0.0, float(value))
        if value > best_score:
            best_score, best_lag = value, lag

    return float(best_score), int(best_lag)


def get_summary(model, cfg: MethodConfig):
    if cfg.summary_n_features is not None:
        return model.get_selection_summary(n_features=cfg.summary_n_features)
    if cfg.summary_threshold is not None:
        return model.get_selection_summary(threshold=cfg.summary_threshold)
    return model.get_selection_summary(use_early_stop=cfg.use_early_stop_summary)


def extract_atom_scores(model) -> Dict[str, float]:
    scores: Dict[str, float] = {}
    for iteration in getattr(model, "result_", []) or []:
        for atom_name, raw_score in iteration.get("feature_scores", {}).items():
            name = str(atom_name)
            scores[name] = max(scores.get(name, 0.0), max(0.0, float(raw_score)))
    return scores


def best_lag(
    variable: str,
    selected_lags: Sequence[int],
    atom_scores: Dict[str, float],
) -> int:
    if not selected_lags:
        return 0
    best = int(sorted(selected_lags)[0])
    best_score = -np.inf
    for lag in sorted(selected_lags):
        score = atom_scores.get(
            f"{variable}@lag{lag}",
            atom_scores.get(f"{variable}_lag{lag}", -np.inf),
        )
        if score > best_score:
            best, best_score = int(lag), float(score)
    return best


def tefs_source_target_scores(
    sample: pd.DataFrame,
    *,
    cfg: MethodConfig,
    include_self_links: bool,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Return source-row / target-column TEFS scores and selected lags."""
    TEFSSelectionModes = import_tefs_selection_modes()

    names = list(sample.columns)
    n_variables = len(names)
    k = resolve_k(cfg.k_spec, len(sample))

    scores = np.zeros((n_variables, n_variables), dtype=np.float32)
    lags = np.zeros((n_variables, n_variables), dtype=np.uint8)
    support: dict = {
        "resolved_k": k,
        "raw_source_feature_lags": list(cfg.feature_lags),
        "target_history_lags": list(cfg.auto_lags),
        "targets": {},
    }

    for target_index, target_name in enumerate(names):
        source_names = [name for name in names if name != target_name]
        features_df = sample[source_names].copy()
        target = sample[[target_name]].to_numpy()

        model = TEFSSelectionModes(
            features=features_df.to_numpy(),
            target=target,
            lag_features=list(cfg.feature_lags),
            lag_target=list(cfg.auto_lags),
            direction=cfg.direction,
            k=k,
            verbose=0,
            var_names=source_names,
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
        summary = get_summary(model, cfg)
        atom_scores = extract_atom_scores(model)

        selected_lags = {
            str(variable): sorted(int(lag) for lag in lag_list)
            for variable, lag_list in getattr(summary, "selected_lag_dict", {}).items()
        }
        selected_variables = list(getattr(summary, "selected_variables", []))

        for source_name in selected_variables:
            selected_lags.setdefault(source_name, list(cfg.feature_lags))

            prelagged_x = build_variable_block(
                features_df, selected_lags, [source_name]
            )
            conditioning_variables = [
                name for name in selected_variables if name != source_name
            ]
            prelagged_z = build_variable_block(
                features_df, selected_lags, conditioning_variables
            )

            source_index = names.index(source_name)
            scores[source_index, target_index] = estimate_cross_score(
                prelagged_x=prelagged_x,
                target=target,
                prelagged_z=prelagged_z,
                cfg=cfg,
                k=k,
            )
            lags[source_index, target_index] = best_lag(
                source_name,
                selected_lags[source_name],
                atom_scores,
            )

        self_conditioning_variables = list(selected_variables)
        self_prelagged_z = build_variable_block(
            features_df,
            selected_lags,
            self_conditioning_variables,
        )

        if include_self_links:
            score, lag = estimate_self_score(
                sample[target_name].to_numpy(),
                prelagged_z=self_prelagged_z,
                candidate_lags=cfg.feature_lags,
                k=k,
            )
            scores[target_index, target_index] = score
            lags[target_index, target_index] = lag

        support["targets"][target_name] = {
            "selected_variables": selected_variables,
            "selected_atoms": list(getattr(summary, "selected_atoms", [])),
            "selected_lag_dict": selected_lags,
            "self_link_conditioning_variables": self_conditioning_variables,
            "self_link_score": (
                "I(Y(t-L); Y(t) | Z_selected(prelagged))"
                if include_self_links
                else None
            ),
        }

    scores = np.nan_to_num(scores, nan=0.0, posinf=0.0, neginf=0.0)
    return scores.astype(np.float32), lags, support


def iter_lag_settings(args: argparse.Namespace):
    if args.lag_grid_mode == "cartesian":
        yield from product(args.feature_lag_sets, args.auto_lag_sets)
        return
    if len(args.auto_lag_sets) == 1:
        for feature in args.feature_lag_sets:
            yield feature, args.auto_lag_sets[0]
        return
    if len(args.feature_lag_sets) != len(args.auto_lag_sets):
        raise SystemExit(
            "For --lag-grid-mode paired, give one auto lag set or equal numbers "
            "of feature and auto lag sets."
        )
    yield from zip(args.feature_lag_sets, args.auto_lag_sets)


def run_setting(
    *,
    files_by_condition: dict[str, list[Path]],
    output_root: Path,
    cfg: MethodConfig,
    args: argparse.Namespace,
    cohort_manifest: pd.DataFrame,
    audited_methods: list[str],
) -> pd.DataFrame:
    setting_name = (
        f"tefs_{cfg.pipeline_id}_k{cfg.k_spec}_{lag_tag(cfg.feature_lags)}"
        f"_auto{lag_tag(cfg.auto_lags)}_selfcond"
    )
    setting_dir = output_root / setting_name
    prediction_dir = setting_dir / "predictions_target_source"
    lag_dir = setting_dir / "lags_target_source"
    support_dir = setting_dir / "supports"

    rows: list[dict] = []
    print(f"\n=== {setting_name} ===", flush=True)

    for condition, files in files_by_condition.items():
        for position, path in enumerate(files, start=1):
            print(f"[{condition} {position}/{len(files)}] {path.stem}", flush=True)
            timeseries, labels = load_causaldynamics_netcdf(path, standardize=args.standardize)
            if args.max_trajectories is not None:
                if args.max_trajectories < 1:
                    raise ValueError("--max-trajectories must be >= 1")
                timeseries = timeseries[:args.max_trajectories]

            predictions: list[np.ndarray] = []
            lag_matrices: list[np.ndarray] = []
            failed_trajectories = 0

            for trajectory_index, trajectory in enumerate(timeseries):
                sample = pd.DataFrame(
                    trajectory,
                    columns=[f"X{index}" for index in range(trajectory.shape[1])],
                )
                try:
                    source_target, source_target_lags, support = tefs_source_target_scores(
                        sample,
                        cfg=cfg,
                        include_self_links=args.include_self_links,
                    )
                except Exception as exc:
                    failed_trajectories += 1
                    source_target = np.zeros(
                        (trajectory.shape[1], trajectory.shape[1]), dtype=np.float32
                    )
                    source_target_lags = np.zeros(
                        (trajectory.shape[1], trajectory.shape[1]), dtype=np.uint8
                    )
                    support = {"error": repr(exc)}

                # CausalDynamics label convention: row=target, column=source.
                predictions.append(source_target.T)
                lag_matrices.append(source_target_lags.T)

                if args.write_supports:
                    save_json(
                        support_dir / condition / f"{path.stem}__trajectory_{trajectory_index:02d}.json",
                        support,
                    )

            prediction_array = np.asarray(predictions, dtype=np.float32)
            lag_array = np.asarray(lag_matrices, dtype=np.uint8)
            scores = causal_dynamics_scores(
                prediction_array,
                labels,
                add_offdiagonal_metrics=True,
            )

            (prediction_dir / condition).mkdir(parents=True, exist_ok=True)
            (lag_dir / condition).mkdir(parents=True, exist_ok=True)
            np.save(prediction_dir / condition / f"{path.stem}.npy", prediction_array)
            np.save(lag_dir / condition / f"{path.stem}.npy", lag_array)

            rows.append(
                {
                    "condition": condition,
                    "system_id": path.stem,
                    "input_file": str(path),
                    "n_trajectories": int(timeseries.shape[0]),
                    "n_time": int(timeseries.shape[1]),
                    "n_variables": int(timeseries.shape[2]),
                    "n_label_ones": int(labels.sum()),
                    "resolved_k": int(resolve_k(cfg.k_spec, timeseries.shape[1])),
                    "failed_trajectories": int(failed_trajectories),
                    **scores,
                }
            )

    metrics = pd.DataFrame(rows)
    metrics.to_csv(setting_dir / "metrics_per_system.csv", index=False)
    write_method_summary(metrics, setting_dir)

    selected_manifest = cohort_manifest.merge(
        metrics[["condition", "system_id"]],
        on=["condition", "system_id"],
        how="inner",
    )
    selected_manifest.to_csv(setting_dir / "cohort_manifest.csv", index=False)

    metadata = {
        **asdict(cfg),
        "method": "TEFS",
        "data_dir": str(args.data_dir),
        "baseline_metrics": str(args.baseline_metrics),
        "baseline_methods_defining_cohort": audited_methods,
        "cohort_rule": "intersection of system IDs across all ten audited baselines in this experiment",
        "standardize": bool(args.standardize),
        "include_self_links": bool(args.include_self_links),
        "self_link_score": (
            "conditional self CMI I(Y(t-L); Y(t) | Z_selected(prelagged)); "
            "maximum over raw positive source lags"
        ),
        "self_link_conditioning": (
            "all non-target TEFS-selected variables for the corresponding target, "
            "represented at their selected raw source lag(s)"
        ),
        "raw_lagged_estimand": (
            "TE_knn: I(X(t-Lx); Y(t) | Y(t-Ly), Z(t-Lz)); "
            "default Lx=Ly=Lz=1"
        ),
        "prelagged_estimator_note": (
            "Final estimator receives lag_features=[0] only after raw feature "
            "columns are shifted by selected raw feature lag(s)."
        ),
        "prediction_orientation": "target row, source column",
        "official_metrics": "CausalDynamics-style metrics including diagonal",
        "supplementary_metrics": "Offdiag_* exclude diagonal for diagnostic reporting",
    }
    save_json(setting_dir / "method_meta.json", metadata)
    return metrics.assign(setting_name=setting_name)



def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run conditional-self TEFS on one CausalDynamics climate experiment."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        required=True,
        help="Experiment folder, e.g. data/climate/coupled_atmos_ocean.",
    )
    parser.add_argument(
        "--baseline-metrics",
        type=Path,
        required=True,
        help="baseline_metrics_per_system.csv created by the generic experiment audit.",
    )
    parser.add_argument("--tefs-root", default=None, help="Parent directory of tefs_local.")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-systems", type=int, default=None)
    parser.add_argument(
        "--max-trajectories",
        type=int,
        default=None,
        help="Optional cap for smoke tests; omit for the full experiment.",
    )

    parser.add_argument("--pipelines", nargs="+", choices=list(PIPELINES), default=["mixed"])
    parser.add_argument("--k", nargs="+", default=["5"])
    parser.add_argument("--feature-lag-sets", nargs="+", default=["1"])
    parser.add_argument("--auto-lag-sets", nargs="+", default=["1"])
    parser.add_argument("--lag-grid-mode", choices=["paired", "cartesian"], default="paired")
    parser.add_argument("--n-jobs", type=int, default=1)
    parser.add_argument("--direction", choices=["forward", "backward"], default="backward")
    parser.add_argument("--estimation-type", choices=["TE_knn", "CMI_knn"], default="TE_knn")
    parser.add_argument("--thresh", type=float, default=0.0)
    parser.add_argument("--full-fit", type=str2bool, default=False)
    parser.add_argument("--use-early-stop-summary", type=str2bool, default=True)
    parser.add_argument("--summary-threshold", type=float, default=None)
    parser.add_argument("--summary-n-features", type=int, default=None)
    parser.add_argument("--prescreen-group-threshold", type=float, default=None)
    parser.add_argument("--prescreen-group-n-features", type=int, default=None)
    parser.add_argument("--prescreen-hier-threshold", type=float, default=None)
    parser.add_argument("--prescreen-hier-n-features", type=int, default=None)

    parser.add_argument(
        "--standardize",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use the official CausalDynamics z-standardization.",
    )
    parser.add_argument(
        "--include-self-links",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use conditional autoregressive CMI scores for the diagonal.",
    )
    parser.add_argument("--write-supports", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.data_dir = args.data_dir.expanduser().resolve()
    args.baseline_metrics = args.baseline_metrics.expanduser().resolve()
    args.out = args.out.expanduser().resolve()
    args.out.mkdir(parents=True, exist_ok=True)

    ensure_tefs_import(args.tefs_root)

    files, cohort_manifest, audited_methods = select_experiment_matched_files(
        data_dir=args.data_dir,
        baseline_metrics=args.baseline_metrics,
        max_systems=args.max_systems,
    )
    experiment_name = args.data_dir.name
    files_by_condition = {experiment_name: files}
    cohort_manifest.insert(0, "condition", experiment_name)

    print(f"Baseline-matched cohort for {experiment_name}: {len(files)} system file(s)")
    print(f"Baseline methods defining cohort: {', '.join(audited_methods)}")
    cohort_manifest.to_csv(args.out / "selected_cohort_manifest.csv", index=False)

    if args.dry_run:
        return

    lag_settings = list(iter_lag_settings(args))
    all_metrics: list[pd.DataFrame] = []

    for pipeline_id, k_spec in product(args.pipelines, args.k):
        selection_mode, prescreen = PIPELINES[pipeline_id]
        for raw_feature_lags, raw_auto_lags in lag_settings:
            feature_lags = parse_lag_set(raw_feature_lags)
            auto_lags = parse_lag_set(raw_auto_lags)

            if any(lag <= 0 for lag in feature_lags):
                raise SystemExit(
                    "Use strictly positive source lags for the lagged climate graph. "
                    "For the benchmark-aligned first run, use --feature-lag-sets 1."
                )
            if any(lag <= 0 for lag in auto_lags):
                raise SystemExit(
                    "Target-history lags must be strictly positive. "
                    "For the first run, use --auto-lag-sets 1."
                )

            cfg = MethodConfig(
                pipeline_id=pipeline_id,
                selection_mode=selection_mode,
                prescreen=prescreen,
                feature_lags=feature_lags,
                auto_lags=auto_lags,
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
            all_metrics.append(
                run_setting(
                    files_by_condition=files_by_condition,
                    output_root=args.out,
                    cfg=cfg,
                    args=args,
                    cohort_manifest=cohort_manifest,
                    audited_methods=audited_methods,
                )
            )

    combined = pd.concat(all_metrics, ignore_index=True)
    combined.to_csv(args.out / "all_metrics_per_system.csv", index=False)
    print(f"Done. Combined results: {args.out / 'all_metrics_per_system.csv'}")


if __name__ == "__main__":
    main()
