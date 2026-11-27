from __future__ import annotations

from dataclasses import dataclass
from multiprocessing import Pool
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np

from .core import TEFS
from .estimation import (
    estimate_conditional_mutual_information_for_TEFS,
    estimate_conditional_transfer_entropy,
)


@dataclass
class SelectionSummary:
    selection_mode: str
    prescreen: str
    selected_variables: List[str]
    selected_atoms: List[str]
    selected_lag_dict: Dict[str, List[int]]


def _make_lagged_column(x: np.ndarray, lag: int) -> np.ndarray:
    x = np.asarray(x).reshape(-1)
    out = np.full(x.shape[0], np.nan, dtype=float)
    if lag == 0:
        out[:] = x.astype(float)
    else:
        out[lag:] = x[:-lag].astype(float)
    return out.reshape(-1, 1)


def _build_lagged_feature_matrix(
    features: np.ndarray,
    var_names: Sequence[str],
    lags: Sequence[int],
    variables_to_keep: Optional[Sequence[int]] = None,
) -> Tuple[np.ndarray, List[str], List[Tuple[int, int]]]:
    features = np.asarray(features)
    if variables_to_keep is None:
        variables_to_keep = list(range(features.shape[1]))

    lagged_cols: List[np.ndarray] = []
    atom_names: List[str] = []
    atom_meta: List[Tuple[int, int]] = []

    for j in variables_to_keep:
        for lag in sorted(lags):
            lagged_cols.append(_make_lagged_column(features[:, j], lag))
            atom_names.append(f"{var_names[j]}@lag{lag}")
            atom_meta.append((j, lag))

    if not lagged_cols:
        return np.empty((features.shape[0], 0)), [], []

    return np.hstack(lagged_cols), atom_names, atom_meta


def _atoms_to_lag_dict(atom_names: Sequence[str]) -> Dict[str, List[int]]:
    out: Dict[str, List[int]] = {}
    for atom in atom_names:
        if "@lag" not in atom:
            out.setdefault(atom, [])
            continue
        var, lag = atom.rsplit("@lag", 1)
        out.setdefault(var, []).append(int(lag))
    for key in out:
        out[key] = sorted(set(out[key]))
    return dict(sorted(out.items(), key=lambda x: x[0]))


def _parallel_score_candidate(args: Tuple[np.ndarray, np.ndarray, np.ndarray, int, Optional[int], List[int], str]) -> float:
    x, y, z, k, cycle_len, lag_target, estimation_type = args
    if estimation_type == "TE_knn":
        return estimate_conditional_transfer_entropy(
            x,
            y,
            z,
            k=k,
            cycle_len=cycle_len,
            lag_features=[0],
            lag_target=list(lag_target),
        )
    return estimate_conditional_mutual_information_for_TEFS(
        x,
        y,
        z,
        k=k,
        cycle_len=cycle_len,
        lag_features=[0],
        lag_target=list(lag_target),
    )


def _score_candidate_subset(
    features_expanded: np.ndarray,
    target: np.ndarray,
    active_indices: Sequence[int],
    candidate_indices: Sequence[int],
    k: int,
    cycle_len: Optional[int],
    lag_target: List[int],
    estimation_type: str,
    n_jobs: int,
) -> Dict[int, float]:
    if len(candidate_indices) == 0:
        return {}

    args = []
    for atom_idx in candidate_indices:
        x = features_expanded[:, atom_idx]
        conditioning_idx = [idx for idx in active_indices if idx != atom_idx]
        z = features_expanded[:, conditioning_idx] if conditioning_idx else np.empty((features_expanded.shape[0], 0))
        args.append((x, target, z, k, cycle_len, list(lag_target), estimation_type))

    if n_jobs == 1:
        scores = [_parallel_score_candidate(arg) for arg in args]
    else:
        with Pool(n_jobs) as pool:
            scores = pool.map(_parallel_score_candidate, args)

    return dict(zip(candidate_indices, scores))


class TEFSSelectionModes:
    """
    Thin wrapper around the original TEFS implementation.

    Final selection_mode
    --------------------
    group: current TEFS behaviour, selecting variables jointly over lag_features.
    hier: explicit (variable, lag) atoms with prefix hierarchy over lags.
    mixed: explicit (variable, lag) atoms with free atom-wise selection.

    Prescreen options
    -----------------
    none: no prescreening
    group: variable-level group prescreening
    group_hier: group prescreening followed by hierarchical lag prescreening

    Supported pipelines
    -------------------
    1) group
    2) hier
    3) hier + group prescreen
    4) mixed
    5) mixed + group prescreen
    6) mixed + group_hier prescreen
    """

    def __init__(
        self,
        features: np.ndarray,
        target: np.ndarray,
        lag_features: List[int] = None,
        lag_target: List[int] = None,
        direction: str = "backward",
        k: int = -1,
        verbose: int = 1,
        var_names: Optional[List[str]] = None,
        n_jobs: int = 1,
        cycle_len: Optional[int] = None,
        full_fit: bool = True,
        known_conditioning: Optional[List[str]] = None,
        estimation_type: str = "TE_knn",
        thresh: float = 0.0,
        selection_mode: str = "group",
        prescreen: str = "none",
        prescreen_group_threshold: Optional[float] = None,
        prescreen_group_n_features: Optional[int] = None,
        prescreen_hier_threshold: Optional[float] = None,
        prescreen_hier_n_features: Optional[int] = None,
        mixed_group_threshold: Optional[float] = None,
        mixed_group_n_features: Optional[int] = None,
    ):
        self.features = np.asarray(features)
        self.target = np.asarray(target)
        self.lag_features = sorted(list(lag_features if lag_features is not None else [0]))
        self.lag_target = list(lag_target if lag_target is not None else ([1] if estimation_type == "TE_knn" else [0]))
        self.direction = direction
        self.k = k if k > 0 else int(np.sqrt(len(target)))
        self.verbose = verbose
        self.var_names = var_names if var_names is not None else [f"X{i+1}" for i in range(self.features.shape[1])]
        self.n_jobs = n_jobs
        self.cycle_len = cycle_len
        self.full_fit = full_fit
        self.known_conditioning = list(known_conditioning) if known_conditioning is not None else []
        self.estimation_type = estimation_type
        self.thresh = thresh
        self.selection_mode = selection_mode
        self.prescreen = prescreen

        if prescreen_group_threshold is None and mixed_group_threshold is not None:
            prescreen_group_threshold = mixed_group_threshold
        if prescreen_group_n_features is None and mixed_group_n_features is not None:
            prescreen_group_n_features = mixed_group_n_features

        self.prescreen_group_threshold = prescreen_group_threshold
        self.prescreen_group_n_features = prescreen_group_n_features
        self.prescreen_hier_threshold = prescreen_hier_threshold
        self.prescreen_hier_n_features = prescreen_hier_n_features

        self.score_name = "TE" if estimation_type == "TE_knn" else "CMI"

        if self.selection_mode not in {"group", "hier", "mixed"}:
            raise ValueError("selection_mode must be one of {'group', 'hier', 'mixed'}")
        if self.prescreen not in {"none", "group", "group_hier"}:
            raise ValueError("prescreen must be one of {'none', 'group', 'group_hier'}")
        if self.direction not in {"forward", "backward"}:
            raise ValueError("direction must be either 'forward' or 'backward'")

        if self.selection_mode == "group" and self.prescreen != "none":
            raise ValueError("group mode only supports prescreen='none'")
        if self.selection_mode == "hier" and self.prescreen == "group_hier":
            raise ValueError("hier mode supports prescreen='none' or 'group' only")

        self.group_model_: Optional[TEFS] = None
        self.group_selected_variables_: Optional[List[str]] = None
        self.prescreen_hier_selected_atoms_: Optional[List[str]] = None
        self.result_: Optional[List[dict]] = None
        self.atom_names_: Optional[List[str]] = None
        self.atom_meta_: Optional[List[Tuple[int, int]]] = None
        self.expanded_features_: Optional[np.ndarray] = None
        self._initial_active_atoms_: Optional[List[int]] = None
        self._fixed_atoms_: Optional[List[int]] = None
        self._inactive_atoms_: Optional[List[int]] = None

    def fit(self):
        if self.selection_mode == "group":
            self.group_model_ = self._build_group_model(verbose=self.verbose)
            self.group_model_.fit()
            return self

        selected_var_idx = None
        if self.prescreen in {"group", "group_hier"}:
            self._fit_group_stage_for_prescreen()
            selected_var_idx = [self.var_names.index(v) for v in self.group_selected_variables_]

        initial_atom_names = None
        if self.prescreen == "group_hier":
            initial_atom_names = self._fit_hier_prescreen_for_mixed(selected_var_idx)

        self._fit_atom_stage(
            selected_var_idx=selected_var_idx,
            initial_active_atom_names=initial_atom_names,
            stage_mode=self.selection_mode,
        )
        return self

    def _build_group_model(self, verbose: Optional[int] = None) -> TEFS:
        return TEFS(
            features=self.features,
            target=self.target,
            lag_features=self.lag_features,
            lag_target=self.lag_target,
            direction=self.direction,
            k=self.k,
            verbose=self.verbose if verbose is None else verbose,
            var_names=self.var_names,
            n_jobs=self.n_jobs,
            cycle_len=self.cycle_len,
            full_fit=self.full_fit,
            known_conditioning=self.known_conditioning,
            estimation_type=self.estimation_type,
            thresh=self.thresh,
        )

    def _fit_group_stage_for_prescreen(self):
        self.group_model_ = self._build_group_model(verbose=max(0, self.verbose - 1))
        self.group_model_.fit()

        if self.prescreen_group_n_features is not None:
            self.group_selected_variables_ = self.group_model_.select_n_features(self.prescreen_group_n_features)
        elif self.prescreen_group_threshold is not None:
            self.group_selected_variables_ = self.group_model_.select_features(self.prescreen_group_threshold)
        else:
            self.group_selected_variables_ = self.group_model_.select_features(self.thresh)
            if self.verbose >= 1:
                print(
                    f"Using early-stopped group prescreen with threshold={self.thresh}; retained variables: {self.group_selected_variables_}"
                )

        for known_var in self.known_conditioning:
            if known_var not in self.group_selected_variables_:
                self.group_selected_variables_.append(known_var)
        self.group_selected_variables_ = sorted(set(self.group_selected_variables_), key=self.var_names.index)

    def _fit_hier_prescreen_for_mixed(self, selected_var_idx: Optional[List[int]]) -> List[str]:
        if self.selection_mode != "mixed":
            raise ValueError("group_hier prescreen is only supported when selection_mode='mixed'")

        subset_idx = list(range(self.features.shape[1])) if selected_var_idx is None else list(selected_var_idx)
        subset_features = self.features[:, subset_idx]
        subset_var_names = [self.var_names[i] for i in subset_idx]
        subset_known_conditioning = [name for name in self.known_conditioning if name in subset_var_names]

        tmp = TEFSSelectionModes(
            features=subset_features,
            target=self.target,
            lag_features=self.lag_features,
            lag_target=self.lag_target,
            direction=self.direction,
            k=self.k,
            verbose=max(0, self.verbose - 1),
            var_names=subset_var_names,
            n_jobs=self.n_jobs,
            cycle_len=self.cycle_len,
            full_fit=self.full_fit,
            known_conditioning=subset_known_conditioning,
            estimation_type=self.estimation_type,
            thresh=self.thresh,
            selection_mode="hier",
            prescreen="none",
        )
        tmp.fit()

        if self.prescreen_hier_n_features is not None:
            selected_atoms = tmp.select_n_features(self.prescreen_hier_n_features)
        elif self.prescreen_hier_threshold is not None:
            selected_atoms = tmp.select_features(self.prescreen_hier_threshold)
        else:
            selected_atoms = tmp.select_early_stop_features()
            if self.verbose >= 1:
                print(
                    f"Using early-stopped hierarchical prescreen with threshold={self.thresh}; retained atoms: {selected_atoms}"
                )

        self.prescreen_hier_selected_atoms_ = list(selected_atoms)
        return self.prescreen_hier_selected_atoms_

    def _fit_atom_stage(
        self,
        selected_var_idx: Optional[List[int]],
        initial_active_atom_names: Optional[List[str]],
        stage_mode: str,
    ):
        self.expanded_features_, self.atom_names_, self.atom_meta_ = _build_lagged_feature_matrix(
            self.features,
            self.var_names,
            self.lag_features,
            variables_to_keep=selected_var_idx,
        )
        if self.expanded_features_.shape[1] == 0:
            self.result_ = []
            self._initial_active_atoms_ = []
            self._fixed_atoms_ = []
            self._inactive_atoms_ = []
            return

        fixed_base_names = set(self.known_conditioning)
        self._fixed_atoms_ = [
            i for i, atom in enumerate(self.atom_names_)
            if atom.split("@lag", 1)[0] in fixed_base_names
        ]

        if initial_active_atom_names is None:
            initial_active = None
        else:
            name_to_idx = {name: idx for idx, name in enumerate(self.atom_names_)}
            initial_active = {name_to_idx[name] for name in initial_active_atom_names if name in name_to_idx}
            initial_active |= set(self._fixed_atoms_)

        if self.direction == "backward":
            if stage_mode == "hier":
                self._run_hier_backward(initial_active=initial_active)
            else:
                self._run_free_backward(initial_active=initial_active)
        else:
            if stage_mode == "hier":
                self._run_hier_forward(initial_active=initial_active)
            else:
                self._run_free_forward(initial_active=initial_active)

    def _run_hier_backward(self, initial_active: Optional[set[int]] = None):
        active = set(range(len(self.atom_names_))) if initial_active is None else set(initial_active)
        fixed = set(self._fixed_atoms_)
        self._initial_active_atoms_ = sorted(active)
        self.result_ = []
        cumulative = 0.0

        while True:
            removable = self._hier_removable_candidates(active=active, fixed=fixed)
            if len(removable) == 0:
                break

            scores = _score_candidate_subset(
                features_expanded=self.expanded_features_,
                target=self.target,
                active_indices=sorted(active),
                candidate_indices=removable,
                k=self.k,
                cycle_len=self.cycle_len,
                lag_target=self.lag_target,
                estimation_type=self.estimation_type,
                n_jobs=self.n_jobs,
            )
            scores = dict(sorted(scores.items(), key=lambda kv: kv[1]))
            remove_idx, remove_score = next(iter(scores.items()))
            cumulative += max(remove_score, 0.0)
            active_before = sorted(active)
            active.remove(remove_idx)
            active_after = sorted(active)
            self.result_.append({
                "feature_scores": {self.atom_names_[k]: v for k, v in scores.items()},
                f"{self.score_name}": cumulative,
                "removed_atom": self.atom_names_[remove_idx],
                "active_before": [self.atom_names_[i] for i in active_before],
                "active_after": [self.atom_names_[i] for i in active_after],
            })
            if self.verbose >= 1:
                print(f"Removing atom {self.atom_names_[remove_idx]} with {self.score_name} score: {remove_score}")
            if (not self.full_fit) and (remove_score > self.thresh):
                break

    def _run_hier_forward(self, initial_active: Optional[set[int]] = None):
        active = set(self._fixed_atoms_) if initial_active is None else set(initial_active) | set(self._fixed_atoms_)
        inactive = set(range(len(self.atom_names_))) - active
        self._initial_active_atoms_ = sorted(active)
        self._inactive_atoms_ = sorted(inactive)
        self.result_ = []
        cumulative = 0.0

        while True:
            addable = self._hier_addable_candidates(active=active, inactive=inactive)
            if len(addable) == 0:
                break

            scores = self._score_addable_atoms(active=active, candidate_indices=addable)
            scores = dict(sorted(scores.items(), key=lambda kv: kv[1], reverse=True))
            add_idx, add_score = next(iter(scores.items()))
            cumulative += max(add_score, 0.0)
            active_before = sorted(active)
            active.add(add_idx)
            inactive.remove(add_idx)
            active_after = sorted(active)
            self.result_.append({
                "feature_scores": {self.atom_names_[k]: v for k, v in scores.items()},
                f"{self.score_name}": cumulative,
                "added_atom": self.atom_names_[add_idx],
                "active_before": [self.atom_names_[i] for i in active_before],
                "active_after": [self.atom_names_[i] for i in active_after],
            })
            if self.verbose >= 1:
                print(f"Adding atom {self.atom_names_[add_idx]} with {self.score_name} score: {add_score}")
            if (not self.full_fit) and (add_score < 0.0):
                break

    def _run_free_backward(self, initial_active: Optional[set[int]] = None):
        active = set(range(len(self.atom_names_))) if initial_active is None else set(initial_active)
        fixed = set(self._fixed_atoms_)
        self._initial_active_atoms_ = sorted(active)
        self.result_ = []
        cumulative = 0.0

        while True:
            removable = sorted(active - fixed)
            if len(removable) == 0:
                break

            scores = _score_candidate_subset(
                features_expanded=self.expanded_features_,
                target=self.target,
                active_indices=sorted(active),
                candidate_indices=removable,
                k=self.k,
                cycle_len=self.cycle_len,
                lag_target=self.lag_target,
                estimation_type=self.estimation_type,
                n_jobs=self.n_jobs,
            )
            scores = dict(sorted(scores.items(), key=lambda kv: kv[1]))
            remove_idx, remove_score = next(iter(scores.items()))
            cumulative += max(remove_score, 0.0)
            active_before = sorted(active)
            active.remove(remove_idx)
            active_after = sorted(active)
            self.result_.append({
                "feature_scores": {self.atom_names_[k]: v for k, v in scores.items()},
                f"{self.score_name}": cumulative,
                "removed_atom": self.atom_names_[remove_idx],
                "active_before": [self.atom_names_[i] for i in active_before],
                "active_after": [self.atom_names_[i] for i in active_after],
            })
            if self.verbose >= 1:
                print(f"Removing atom {self.atom_names_[remove_idx]} with {self.score_name} score: {remove_score}")
            if (not self.full_fit) and (remove_score > self.thresh):
                break

    def _run_free_forward(self, initial_active: Optional[set[int]] = None):
        active = set(self._fixed_atoms_) if initial_active is None else set(initial_active) | set(self._fixed_atoms_)
        inactive = set(range(len(self.atom_names_))) - active
        self._initial_active_atoms_ = sorted(active)
        self._inactive_atoms_ = sorted(inactive)
        self.result_ = []
        cumulative = 0.0

        while True:
            addable = sorted(inactive)
            if len(addable) == 0:
                break

            scores = self._score_addable_atoms(active=active, candidate_indices=addable)
            scores = dict(sorted(scores.items(), key=lambda kv: kv[1], reverse=True))
            add_idx, add_score = next(iter(scores.items()))
            cumulative += max(add_score, 0.0)
            active_before = sorted(active)
            active.add(add_idx)
            inactive.remove(add_idx)
            active_after = sorted(active)
            self.result_.append({
                "feature_scores": {self.atom_names_[k]: v for k, v in scores.items()},
                f"{self.score_name}": cumulative,
                "added_atom": self.atom_names_[add_idx],
                "active_before": [self.atom_names_[i] for i in active_before],
                "active_after": [self.atom_names_[i] for i in active_after],
            })
            if self.verbose >= 1:
                print(f"Adding atom {self.atom_names_[add_idx]} with {self.score_name} score: {add_score}")
            if (not self.full_fit) and (add_score < 0.0):
                break

    def _score_addable_atoms(self, active: set[int], candidate_indices: Sequence[int]) -> Dict[int, float]:
        if len(candidate_indices) == 0:
            return {}
        args = []
        for atom_idx in candidate_indices:
            x = self.expanded_features_[:, atom_idx]
            z = self.expanded_features_[:, sorted(active)] if active else np.empty((self.expanded_features_.shape[0], 0))
            args.append((x, self.target, z, self.k, self.cycle_len, list(self.lag_target), self.estimation_type))

        if self.n_jobs == 1:
            scores = [_parallel_score_candidate(arg) for arg in args]
        else:
            with Pool(self.n_jobs) as pool:
                scores = pool.map(_parallel_score_candidate, args)
        return dict(zip(candidate_indices, scores))

    def _hier_removable_candidates(self, active: set[int], fixed: set[int]) -> List[int]:
        by_var: Dict[int, List[Tuple[int, int]]] = {}
        for atom_idx in sorted(active - fixed):
            base_idx, lag = self.atom_meta_[atom_idx]
            by_var.setdefault(base_idx, []).append((lag, atom_idx))
        removable = []
        for _, lag_idx_pairs in by_var.items():
            lag_idx_pairs = sorted(lag_idx_pairs)
            removable.append(lag_idx_pairs[-1][1])
        return sorted(removable)

    def _hier_addable_candidates(self, active: set[int], inactive: set[int]) -> List[int]:
        by_var: Dict[int, List[Tuple[int, int]]] = {}
        for atom_idx in sorted(inactive):
            base_idx, lag = self.atom_meta_[atom_idx]
            by_var.setdefault(base_idx, []).append((lag, atom_idx))
        addable = []
        active_set = set(active)
        for _, lag_idx_pairs in by_var.items():
            lag_idx_pairs = sorted(lag_idx_pairs)
            for pos, (_, atom_idx) in enumerate(lag_idx_pairs):
                if pos == 0:
                    addable.append(atom_idx)
                    break
                prev_atom_idx = lag_idx_pairs[pos - 1][1]
                if prev_atom_idx in active_set:
                    addable.append(atom_idx)
                    break
        return sorted(set(addable))

    def get_result(self):
        if self.selection_mode == "group":
            if self.group_model_ is None:
                raise ValueError("Model has not been fit yet")
            return self.group_model_.get_result()
        if self.result_ is None:
            raise ValueError("Model has not been fit yet")
        return self.result_

    def select_early_stop_features(self) -> List[str]:
        if self.selection_mode == "group":
            if self.group_model_ is None:
                raise ValueError("Model has not been fit yet")
            return self.group_model_.select_features(self.thresh)
        return self._select_atom_by_threshold(self.thresh)

    def select_features(self, threshold: float) -> List[str]:
        if self.selection_mode == "group":
            return self.group_model_.select_features(threshold)
        return self._select_atom_by_threshold(threshold)

    def select_n_features(self, n: int) -> List[str]:
        if self.selection_mode == "group":
            return self.group_model_.select_n_features(n)
        return self._select_atom_by_n(n)

    def _select_atom_by_threshold(self, threshold: float) -> List[str]:
        if self.result_ is None:
            raise ValueError("Model has not been fit yet")
        if self.direction == "backward":
            initial = [self.atom_names_[i] for i in self._initial_active_atoms_]
            for iteration in self.result_:
                stop = False
                if iteration[self.score_name] > threshold:
                    stop = True
                if len(iteration["feature_scores"]) > 0 and min(iteration["feature_scores"].values()) > 0:
                    stop = True
                if stop:
                    return iteration["active_before"]
            return self.result_[-1]["active_after"] if self.result_ else initial

        initial = [self.atom_names_[i] for i in self._initial_active_atoms_]
        for iteration in self.result_:
            stop = False
            if iteration[self.score_name] > threshold:
                stop = True
            if len(iteration["feature_scores"]) > 0 and max(iteration["feature_scores"].values()) < 0:
                stop = True
            if stop:
                return iteration["active_before"]
        return self.result_[-1]["active_after"] if self.result_ else initial

    def _select_atom_by_n(self, n: int) -> List[str]:
        if self.result_ is None:
            raise ValueError("Model has not been fit yet")
        if n < 0:
            raise ValueError("n must be non-negative")
        if self.direction == "backward":
            initial = [self.atom_names_[i] for i in self._initial_active_atoms_]
            if n == len(initial):
                return initial
            for iteration in self.result_:
                if len(iteration["active_after"]) == n:
                    return iteration["active_after"]
            raise ValueError(f"Could not find an atom selection of size {n}")

        initial = [self.atom_names_[i] for i in self._initial_active_atoms_]
        if n == len(initial):
            return initial
        for iteration in self.result_:
            if len(iteration["active_after"]) == n:
                return iteration["active_after"]
        raise ValueError(f"Could not find an atom selection of size {n}")

    def get_selection_summary(
        self,
        threshold: Optional[float] = None,
        n_features: Optional[int] = None,
        use_early_stop: bool = False,
    ) -> SelectionSummary:
        num_options = sum([threshold is not None, n_features is not None, use_early_stop])
        if num_options != 1:
            raise ValueError("Provide exactly one of threshold, n_features, or use_early_stop=True")

        if self.selection_mode == "group":
            if use_early_stop:
                selected_variables = self.select_early_stop_features()
            else:
                selected_variables = self.select_features(threshold) if threshold is not None else self.select_n_features(n_features)
            return SelectionSummary(
                selection_mode="group",
                prescreen="none",
                selected_variables=list(selected_variables),
                selected_atoms=[],
                selected_lag_dict={var: list(self.lag_features) for var in selected_variables},
            )

        if use_early_stop:
            selected_atoms = self.select_early_stop_features()
        else:
            selected_atoms = self.select_features(threshold) if threshold is not None else self.select_n_features(n_features)
        selected_lag_dict = _atoms_to_lag_dict(selected_atoms)
        selected_variables = list(selected_lag_dict.keys())
        return SelectionSummary(
            selection_mode=self.selection_mode,
            prescreen=self.prescreen,
            selected_variables=selected_variables,
            selected_atoms=selected_atoms,
            selected_lag_dict=selected_lag_dict,
        )
