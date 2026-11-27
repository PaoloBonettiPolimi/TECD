from __future__ import annotations

import argparse
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple, Any

import numpy as np
import pandas as pd

from tefs_local.selection_modes import TEFSSelectionModes


@dataclass(frozen=True)
class SyntheticCase:
    case_id: str
    description: str
    family: str
    focus: str
    features: np.ndarray
    target: np.ndarray
    var_names: List[str]
    lag_features: List[int]
    lag_target: List[int]
    true_parent_vars: Set[str]
    true_parent_atoms: Set[str]
    T_used: int
    p_used: int
    truth_is_nonprefix: bool


@dataclass(frozen=True)
class PipelineSpec:
    pipeline_id: str
    selection_mode: str
    prescreen: str
    # Additional benchmark methods use the same evaluation protocol.
    method_family: str = 'tefs'
    pcmci_test: Optional[str] = None


PIPELINES: Dict[str, PipelineSpec] = {
    'group': PipelineSpec('group', 'group', 'none'),
    'hier': PipelineSpec('hier', 'hier', 'none'),
    'hier_group': PipelineSpec('hier_group', 'hier', 'group'),
    'mixed': PipelineSpec('mixed', 'mixed', 'none'),
    'mixed_group': PipelineSpec('mixed_group', 'mixed', 'group'),
    'mixed_group_hier': PipelineSpec('mixed_group_hier', 'mixed', 'group_hier'),
    # PCMCI baselines with linear and nonparametric CI tests.
    'pcmci_parcorr': PipelineSpec('pcmci_parcorr', 'pcmci', 'none', method_family='pcmci', pcmci_test='parcorr'),
    'pcmci_cmiknn': PipelineSpec('pcmci_cmiknn', 'pcmci', 'none', method_family='pcmci', pcmci_test='cmiknn'),
}


def ar1_noise(rng: np.random.Generator, T: int, phi: float = 0.5, sigma: float = 1.0) -> np.ndarray:
    x = np.zeros(T)
    eps = rng.normal(scale=sigma, size=T)
    for t in range(1, T):
        x[t] = phi * x[t - 1] + eps[t]
    return x


def simulate_base_predictors(rng: np.random.Generator, T: int, p: int, phi: float = 0.45) -> np.ndarray:
    return np.column_stack([ar1_noise(rng, T, phi=phi) for _ in range(p)])


def atom(var: str, lag: int) -> str:
    return f"{var}@lag{lag}"


def _truth_is_nonprefix(true_parent_atoms: Set[str], lag_features: Sequence[int]) -> bool:
    lag_order = sorted(lag_features)
    by_var: Dict[str, List[int]] = {}
    for a in true_parent_atoms:
        var, lag = a.rsplit('@lag', 1)
        by_var.setdefault(var, []).append(int(lag))
    for lags in by_var.values():
        lags_sorted = sorted(lags)
        expected_prefix = lag_order[: len(lags_sorted)]
        if lags_sorted != expected_prefix:
            return True
    return False


def generate_case(case_id: str, seed: int, T: int = 800, p: int = 10, Lmax: int = 5) -> SyntheticCase:
    rng = np.random.default_rng(seed)
    burnin = 250
    lag_features = list(range(1, Lmax + 1))
    lag_target = [1]

    T_used = T
    p_used = p
    family = 'baseline'
    focus = 'general support recovery'

    if case_id == 'S7':
        T_used = max(250, T // 2)
    if case_id == 'S8':
        p_used = max(p, 25)
    if case_id == 'S11':
        p_used = max(p, 12)
    if case_id == 'S12':
        T_used = max(300, T // 2)
        p_used = max(p, 25)
    if case_id in {'S6', 'S11', 'S12'}:
        lag_features = list(range(1, max(Lmax, 8) + 1))

    TT = T_used + burnin
    max_lag = max(max(lag_features), max(lag_target), 6)
    var_names = [f"X{i+1}" for i in range(p_used)]
    X = simulate_base_predictors(rng, TT, p=p_used, phi=0.45)
    Y = np.zeros(TT)
    noise_y = rng.normal(scale=1.0, size=TT)
    season = np.sin(2 * np.pi * np.arange(TT) / 12.0)

    true_parent_vars: Set[str] = set()
    true_parent_atoms: Set[str] = set()
    description = ''

    for t in range(max_lag + 1, TT):
        base = 0.4 * Y[t - 1] + noise_y[t]

        if case_id == 'S1':
            description = 'clean sparse single-lag parents'
            family = 'baseline'
            focus = 'all pipelines should recover the same variables and lags'
            Y[t] = base + 0.9 * X[t - 1, 0] - 0.8 * X[t - 2, 1]
            true_parent_vars = {'X1', 'X2'}
            true_parent_atoms = {atom('X1', 1), atom('X2', 2)}

        elif case_id == 'S2':
            description = 'non-prefix lags on one variable'
            family = 'nonprefix'
            focus = 'mixed should recover sparse non-prefix lags whereas hier can only return a prefix'
            Y[t] = base + 0.9 * X[t - 2, 0] - 0.8 * X[t - 4, 0]
            true_parent_vars = {'X1'}
            true_parent_atoms = {atom('X1', 2), atom('X1', 4)}

        elif case_id == 'S3':
            description = 'prefix-friendly multi-lag parent'
            family = 'prefix'
            focus = 'hier should be competitive when the truth itself is prefix-like'
            Y[t] = base + 0.8 * X[t - 1, 0] + 0.6 * X[t - 2, 0] - 0.7 * X[t - 1, 1]
            true_parent_vars = {'X1', 'X2'}
            true_parent_atoms = {atom('X1', 1), atom('X1', 2), atom('X2', 1)}

        elif case_id == 'S4':
            description = 'redundant correlated non-parent'
            family = 'redundancy'
            focus = 'screening should reject correlated surrogates'
            X[t, 2] = 0.92 * X[t, 0] + 0.08 * rng.normal()
            Y[t] = base + 0.85 * X[t - 1, 0] - 0.75 * X[t - 2, 1]
            true_parent_vars = {'X1', 'X2'}
            true_parent_atoms = {atom('X1', 1), atom('X2', 2)}

        elif case_id == 'S5':
            description = 'indirect cause and mediator'
            family = 'mediation'
            focus = 'direct causes should survive while upstream causes should drop out'
            X[t, 1] = 0.75 * X[t - 1, 0] + rng.normal(scale=0.55)
            Y[t] = base + 0.95 * X[t - 1, 1]
            true_parent_vars = {'X2'}
            true_parent_atoms = {atom('X2', 1)}

        elif case_id == 'S6':
            description = 'overspecified lag horizon with sparse non-prefix truth'
            family = 'overspecified'
            focus = 'prescreening and mixed lag pruning should matter when the lag search space is too large'
            Y[t] = base + 0.9 * X[t - 2, 0] + 0.75 * X[t - 5, 1]
            true_parent_vars = {'X1', 'X2'}
            true_parent_atoms = {atom('X1', 2), atom('X2', 5)}

        elif case_id == 'S7':
            description = 'small-sample non-prefix truth'
            family = 'sample_size'
            focus = 'aggressive prescreening may help when data are limited'
            Y[t] = base + 0.85 * X[t - 2, 0] - 0.7 * X[t - 4, 1]
            true_parent_vars = {'X1', 'X2'}
            true_parent_atoms = {atom('X1', 2), atom('X2', 4)}

        elif case_id == 'S8':
            description = 'high-dimensional nuisance variables'
            family = 'dimensionality'
            focus = 'group prescreening should help in large p settings'
            Y[t] = base + 0.85 * X[t - 1, 0] - 0.8 * X[t - 3, 1]
            true_parent_vars = {'X1', 'X2'}
            true_parent_atoms = {atom('X1', 1), atom('X2', 3)}

        elif case_id == 'S9':
            description = 'nonlinear non-prefix effects'
            family = 'nonlinear'
            focus = 'nonparametric TE should recover nonlinear parents while mixed keeps lag flexibility'
            Y[t] = base + 0.9 * np.tanh(X[t - 1, 0]) + 0.65 * (X[t - 4, 1] ** 2)
            true_parent_vars = {'X1', 'X2'}
            true_parent_atoms = {atom('X1', 1), atom('X2', 4)}

        elif case_id == 'S10':
            description = 'seasonal contamination with one direct parent'
            family = 'seasonal'
            focus = 'cycle-aware TE should avoid seasonal distractors and retain the direct parent'
            for j in range(min(5, p_used)):
                X[t, j] = 0.55 * X[t - 1, j] + 0.95 * season[t] + rng.normal(scale=0.75)
            Y[t] = 0.4 * Y[t - 1] + 0.45 * season[t] + 0.9 * X[t - 1, 0] + noise_y[t]
            true_parent_vars = {'X1'}
            true_parent_atoms = {atom('X1', 1)}

        elif case_id == 'S11':
            description = 'composite realistic challenge: mediation, redundancy, nonlinearity, and far lags'
            family = 'composite'
            focus = 'staged pipelines should isolate direct causes under multiple simultaneous nuisances'
            X[t, 1] = 0.70 * X[t - 1, 0] + rng.normal(scale=0.55)
            X[t, 2] = 0.90 * X[t, 1] + 0.12 * rng.normal()
            Y[t] = (
                0.4 * Y[t - 1]
                + 0.85 * np.tanh(X[t - 2, 1])
                + 0.80 * X[t - 5, 3]
                + noise_y[t]
            )
            true_parent_vars = {'X2', 'X4'}
            true_parent_atoms = {atom('X2', 2), atom('X4', 5)}

        elif case_id == 'S12':
            description = 'composite stress test: small sample, high dimension, mediation, redundancy, prefix and non-prefix parents'
            family = 'composite'
            focus = 'mixed-stage pipelines should remain accurate when several hard mechanisms interact at once'
            X[t, 1] = 0.75 * X[t - 1, 0] + rng.normal(scale=0.55)
            X[t, 2] = 0.90 * X[t, 4] + 0.12 * rng.normal()
            Y[t] = (
                0.35 * Y[t - 1]
                + 0.80 * X[t - 1, 1]
                + 0.65 * X[t - 1, 3]
                + 0.45 * X[t - 2, 3]
                + 0.75 * (X[t - 6, 4] ** 2)
                + noise_y[t]
            )
            true_parent_vars = {'X2', 'X4', 'X5'}
            true_parent_atoms = {atom('X2', 1), atom('X4', 1), atom('X4', 2), atom('X5', 6)}

        else:
            raise ValueError(f'Unknown case_id: {case_id}')

    X = X[burnin: burnin + T_used]
    Y = Y[burnin: burnin + T_used].reshape(-1, 1)

    return SyntheticCase(
        case_id=case_id,
        description=description,
        family=family,
        focus=focus,
        features=X,
        target=Y,
        var_names=var_names,
        lag_features=lag_features,
        lag_target=lag_target,
        true_parent_vars=true_parent_vars,
        true_parent_atoms=true_parent_atoms,
        T_used=T_used,
        p_used=p_used,
        truth_is_nonprefix=_truth_is_nonprefix(true_parent_atoms, lag_features),
    )


def support_metrics(pred: Set[str], truth: Set[str]) -> Dict[str, float]:
    tp = len(pred & truth)
    fp = len(pred - truth)
    fn = len(truth - pred)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    exact = 1.0 if pred == truth else 0.0
    jaccard = tp / len(pred | truth) if (pred or truth) else 1.0
    return {
        'tp': float(tp),
        'fp': float(fp),
        'fn': float(fn),
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'exact': exact,
        'jaccard': jaccard,
        'size_error': float(len(pred) - len(truth)),
    }


def default_oracle_sizes(case: SyntheticCase, pipeline: PipelineSpec) -> Dict[str, Optional[int]]:
    params: Dict[str, Optional[int]] = {
        'final_n_features': None,
        'prescreen_group_n_features': None,
        'prescreen_hier_n_features': None,
    }
    n_var = len(case.true_parent_vars)
    n_atom = len(case.true_parent_atoms)

    # PCMCI is evaluated at lag-atom resolution for oracle_n.
    if pipeline.method_family == 'pcmci':
        params['final_n_features'] = n_atom
        return params

    if pipeline.selection_mode == 'group':
        params['final_n_features'] = n_var
        return params

    params['final_n_features'] = n_atom
    if pipeline.prescreen in {'group', 'group_hier'}:
        params['prescreen_group_n_features'] = n_var
    if pipeline.prescreen == 'group_hier':
        params['prescreen_hier_n_features'] = min(len(case.lag_features) * max(1, n_var), n_atom + 1)
    return params


def _serialize_support(items: Sequence[str]) -> str:
    return '|'.join(sorted(items)) if items else ''


# lazy tigramite import so the TEFS pipelines still run when tigramite is not installed.
def _import_tigramite() -> Dict[str, Any]:
    try:
        from tigramite.data_processing import DataFrame
        from tigramite.pcmci import PCMCI
        from tigramite.independence_tests.parcorr import ParCorr
        from tigramite.independence_tests.cmiknn import CMIknn
    except Exception as exc:
        raise ImportError(
            "PCMCI pipeline requested, but tigramite could not be imported. "
            "Install tigramite and its dependencies, or run only TEFS pipelines."
        ) from exc
    return {
        'DataFrame': DataFrame,
        'PCMCI': PCMCI,
        'ParCorr': ParCorr,
        'CMIknn': CMIknn,
    }


@dataclass(frozen=True)
class PCMCISelectionSummary:
    selected_variables: List[str]
    selected_atoms: List[str]
    pvalues_by_atom: Dict[str, float]
    values_by_atom: Dict[str, float]


# convert PCMCI's full graph / p-matrix output into target-parent supports.
def fit_pcmci_one_case(
    case: SyntheticCase,
    pipeline: PipelineSpec,
    selection_rule: str,
    pcmci_alpha: float,
    pcmci_pc_alpha: Optional[float],
    pcmci_fdr_method: str,
    pcmci_cmi_knn: float,
    pcmci_cmi_sig_samples: int,
) -> PCMCISelectionSummary:
    if pipeline.method_family != 'pcmci':
        raise ValueError('fit_pcmci_one_case only supports PCMCI pipelines')

    mods = _import_tigramite()
    DataFrame = mods['DataFrame']
    PCMCI = mods['PCMCI']
    ParCorr = mods['ParCorr']
    CMIknn = mods['CMIknn']

    data = np.column_stack([case.features, case.target.reshape(-1)])
    node_names = list(case.var_names) + ['Y']
    target_idx = len(node_names) - 1
    tau_min = min(case.lag_features)
    tau_max = max(case.lag_features)

    if pipeline.pcmci_test == 'parcorr':
        cond_ind_test = ParCorr(significance='analytic', verbosity=0)
    elif pipeline.pcmci_test == 'cmiknn':
        cond_ind_test = CMIknn(
            knn=pcmci_cmi_knn,
            significance='shuffle_test',
            sig_samples=pcmci_cmi_sig_samples,
            verbosity=0,
        )
    else:
        raise ValueError(f'Unknown PCMCI test: {pipeline.pcmci_test}')

    dataframe = DataFrame(data, var_names=node_names)
    pcmci = PCMCI(dataframe=dataframe, cond_ind_test=cond_ind_test, verbosity=0)
    results = pcmci.run_pcmci(
        tau_min=tau_min,
        tau_max=tau_max,
        pc_alpha=pcmci_pc_alpha,
        alpha_level=pcmci_alpha,
        fdr_method=pcmci_fdr_method,
    )
    p_matrix = results['p_matrix']
    val_matrix = results['val_matrix']

    candidate_rows: List[Tuple[str, str, float, float]] = []
    for i, var in enumerate(case.var_names):
        for lag in case.lag_features:
            atom_name = atom(var, lag)
            pval = float(p_matrix[i, target_idx, lag])
            val = float(val_matrix[i, target_idx, lag])
            candidate_rows.append((atom_name, var, pval, val))

    pvalues_by_atom = {a: p for a, _, p, _ in candidate_rows}
    values_by_atom = {a: v for a, _, _, v in candidate_rows}

    if selection_rule == 'oracle_n':
        n_atom = len(case.true_parent_atoms)
        ranked = sorted(candidate_rows, key=lambda row: (row[2], -abs(row[3]), row[0]))
        selected_atoms = [row[0] for row in ranked[:n_atom]]
    elif selection_rule in {'threshold', 'early_stop'}:
        # PCMCI has no path/early-stopping analogue. We interpret both
        # threshold and early_stop as extracting the target parents from the
        # alpha-thresholded graph induced by the p-values.
        selected_atoms = [a for a, _, p, _ in candidate_rows if p <= pcmci_alpha]
    else:
        raise ValueError("PCMCI selection_rule must be 'oracle_n', 'threshold', or 'early_stop'")

    selected_lag_dict = {}
    for a in selected_atoms:
        var, lag = a.rsplit('@lag', 1)
        selected_lag_dict.setdefault(var, []).append(int(lag))
    selected_variables = sorted(selected_lag_dict.keys(), key=lambda v: case.var_names.index(v))

    return PCMCISelectionSummary(
        selected_variables=selected_variables,
        selected_atoms=sorted(selected_atoms),
        pvalues_by_atom=pvalues_by_atom,
        values_by_atom=values_by_atom,
    )


def fit_one_case(
    case: SyntheticCase,
    pipeline: PipelineSpec,
    selection_rule: str = 'oracle_n',
    final_threshold: float = 0.0,
    n_jobs: int = 1,
    prescreen_group_n_features: Optional[int] = None,
    prescreen_hier_n_features: Optional[int] = None,
    prescreen_group_threshold: Optional[float] = None,
    prescreen_hier_threshold: Optional[float] = None,
    # PCMCI-specific parameters.
    pcmci_alpha: float = 0.05,
    pcmci_pc_alpha: Optional[float] = 0.2,
    pcmci_fdr_method: str = 'none',
    pcmci_cmi_knn: float = 0.2,
    pcmci_cmi_sig_samples: int = 200,
) -> Dict[str, float]:
    start = time.perf_counter()

    if selection_rule not in {'oracle_n', 'threshold', 'early_stop'}:
        raise ValueError("selection_rule must be 'oracle_n', 'threshold', or 'early_stop'")

    oracle = default_oracle_sizes(case, pipeline)
    final_n_features = oracle['final_n_features'] if selection_rule == 'oracle_n' else None
    if selection_rule == 'oracle_n' and prescreen_group_n_features is None:
        prescreen_group_n_features = oracle['prescreen_group_n_features']
    if selection_rule == 'oracle_n' and prescreen_hier_n_features is None:
        prescreen_hier_n_features = oracle['prescreen_hier_n_features']

    if pipeline.method_family == 'pcmci':
        summary = fit_pcmci_one_case(
            case=case,
            pipeline=pipeline,
            selection_rule=selection_rule,
            pcmci_alpha=pcmci_alpha,
            pcmci_pc_alpha=pcmci_pc_alpha,
            pcmci_fdr_method=pcmci_fdr_method,
            pcmci_cmi_knn=pcmci_cmi_knn,
            pcmci_cmi_sig_samples=pcmci_cmi_sig_samples,
        )
        elapsed = time.perf_counter() - start
        pred_vars = set(summary.selected_variables)
        var_metrics = support_metrics(pred_vars, case.true_parent_vars)
        pred_atoms = set(summary.selected_atoms)
        atom_metrics = support_metrics(pred_atoms, case.true_parent_atoms)

        row = {
            'case_id': case.case_id,
            'description': case.description,
            'family': case.family,
            'focus': case.focus,
            'T_used': float(case.T_used),
            'p_used': float(case.p_used),
            'truth_is_nonprefix': float(case.truth_is_nonprefix),
            'pipeline': pipeline.pipeline_id,
            'selection_mode': pipeline.selection_mode,
            'prescreen': pipeline.prescreen,
            'selection_rule': selection_rule,
            'runtime_sec': elapsed,
            'n_selected_vars': float(len(pred_vars)),
            'selected_variables_str': _serialize_support(summary.selected_variables),
            'true_variables_str': _serialize_support(case.true_parent_vars),
            'oracle_final_n_features': float(final_n_features) if final_n_features is not None else math.nan,
            'oracle_prescreen_group_n_features': math.nan,
            'oracle_prescreen_hier_n_features': math.nan,
            'benchmark_method_family': 'pcmci',
            'pcmci_test': pipeline.pcmci_test,
            'pcmci_alpha': float(pcmci_alpha),
            'pcmci_pc_alpha': float(pcmci_pc_alpha) if pcmci_pc_alpha is not None else math.nan,
            'pcmci_fdr_method': pcmci_fdr_method,
        }
        row.update({f'var_{k}': v for k, v in var_metrics.items()})
        row.update({
            'n_selected_atoms': float(len(pred_atoms)),
            'selected_atoms_str': _serialize_support(summary.selected_atoms),
            'true_atoms_str': _serialize_support(case.true_parent_atoms),
            'lag_tp': atom_metrics['tp'],
            'lag_fp': atom_metrics['fp'],
            'lag_fn': atom_metrics['fn'],
            'lag_precision': atom_metrics['precision'],
            'lag_recall': atom_metrics['recall'],
            'lag_f1': atom_metrics['f1'],
            'lag_exact': atom_metrics['exact'],
            'lag_jaccard': atom_metrics['jaccard'],
            'lag_size_error': atom_metrics['size_error'],
        })
        return row

    use_early_stop = selection_rule == 'early_stop'
    full_fit = not use_early_stop

    model = TEFSSelectionModes(
        features=case.features,
        target=case.target,
        lag_features=case.lag_features,
        lag_target=case.lag_target,
        direction='backward',
        k=-1,
        verbose=0,
        var_names=case.var_names,
        n_jobs=n_jobs,
        cycle_len=12 if case.case_id == 'S10' else None,
        full_fit=full_fit,
        known_conditioning=None,
        estimation_type='TE_knn',
        thresh=0.0,
        selection_mode=pipeline.selection_mode,
        prescreen=pipeline.prescreen,
        prescreen_group_threshold=prescreen_group_threshold,
        prescreen_group_n_features=prescreen_group_n_features,
        prescreen_hier_threshold=prescreen_hier_threshold,
        prescreen_hier_n_features=prescreen_hier_n_features,
    )
    model.fit()

    if selection_rule == 'oracle_n':
        summary = model.get_selection_summary(n_features=final_n_features)
    elif selection_rule == 'threshold':
        summary = model.get_selection_summary(threshold=final_threshold)
    else:
        summary = model.get_selection_summary(use_early_stop=True)

    elapsed = time.perf_counter() - start

    pred_vars = set(summary.selected_variables)
    var_metrics = support_metrics(pred_vars, case.true_parent_vars)

    row = {
        'case_id': case.case_id,
        'description': case.description,
        'family': case.family,
        'focus': case.focus,
        'T_used': float(case.T_used),
        'p_used': float(case.p_used),
        'truth_is_nonprefix': float(case.truth_is_nonprefix),
        'pipeline': pipeline.pipeline_id,
        'selection_mode': pipeline.selection_mode,
        'prescreen': pipeline.prescreen,
        'selection_rule': selection_rule,
        'runtime_sec': elapsed,
        'n_selected_vars': float(len(pred_vars)),
        'selected_variables_str': _serialize_support(summary.selected_variables),
        'true_variables_str': _serialize_support(case.true_parent_vars),
        'oracle_final_n_features': float(final_n_features) if final_n_features is not None else math.nan,
        'oracle_prescreen_group_n_features': float(prescreen_group_n_features) if prescreen_group_n_features is not None else math.nan,
        'oracle_prescreen_hier_n_features': float(prescreen_hier_n_features) if prescreen_hier_n_features is not None else math.nan,
        'benchmark_method_family': 'tefs',
        'pcmci_test': '',
        'pcmci_alpha': math.nan,
        'pcmci_pc_alpha': math.nan,
        'pcmci_fdr_method': '',
    }
    row.update({f'var_{k}': v for k, v in var_metrics.items()})

    if pipeline.selection_mode == 'group':
        row.update({
            'n_selected_atoms': math.nan,
            'selected_atoms_str': '',
            'true_atoms_str': _serialize_support(case.true_parent_atoms),
            'lag_tp': math.nan,
            'lag_fp': math.nan,
            'lag_fn': math.nan,
            'lag_precision': math.nan,
            'lag_recall': math.nan,
            'lag_f1': math.nan,
            'lag_exact': math.nan,
            'lag_jaccard': math.nan,
            'lag_size_error': math.nan,
        })
    else:
        pred_atoms = set(summary.selected_atoms)
        atom_metrics = support_metrics(pred_atoms, case.true_parent_atoms)
        row.update({
            'n_selected_atoms': float(len(pred_atoms)),
            'selected_atoms_str': _serialize_support(summary.selected_atoms),
            'true_atoms_str': _serialize_support(case.true_parent_atoms),
            'lag_tp': atom_metrics['tp'],
            'lag_fp': atom_metrics['fp'],
            'lag_fn': atom_metrics['fn'],
            'lag_precision': atom_metrics['precision'],
            'lag_recall': atom_metrics['recall'],
            'lag_f1': atom_metrics['f1'],
            'lag_exact': atom_metrics['exact'],
            'lag_jaccard': atom_metrics['jaccard'],
            'lag_size_error': atom_metrics['size_error'],
        })
    return row


def run_benchmark(
    pipelines: Sequence[str],
    seeds: Sequence[int],
    output_csv: Path,
    T: int,
    p: int,
    n_jobs: int,
    selection_rule: str,
    final_threshold: float,
    prescreen_group_n_features: Optional[int],
    prescreen_hier_n_features: Optional[int],
    prescreen_group_threshold: Optional[float],
    prescreen_hier_threshold: Optional[float],
    cases: Optional[Sequence[str]] = None,
    # propagate PCMCI parameters through the same benchmark loop.
    pcmci_alpha: float = 0.05,
    pcmci_pc_alpha: Optional[float] = 0.2,
    pcmci_fdr_method: str = 'none',
    pcmci_cmi_knn: float = 0.2,
    pcmci_cmi_sig_samples: int = 200,
):
    cases = list(cases) if cases is not None else [f'S{i}' for i in range(1, 13)]
    rules = ['oracle_n', 'early_stop'] if selection_rule == 'both' else [selection_rule]
    rows = []
    for seed in seeds:
        for case_id in cases:
            case = generate_case(case_id, seed=seed, T=T, p=p)
            for pipeline_id in pipelines:
                pipeline = PIPELINES[pipeline_id]
                for rule in rules:
                    rows.append(
                        fit_one_case(
                            case=case,
                            pipeline=pipeline,
                            selection_rule=rule,
                            final_threshold=final_threshold,
                            n_jobs=n_jobs,
                            prescreen_group_n_features=prescreen_group_n_features,
                            prescreen_hier_n_features=prescreen_hier_n_features,
                            prescreen_group_threshold=prescreen_group_threshold,
                            prescreen_hier_threshold=prescreen_hier_threshold,
                            pcmci_alpha=pcmci_alpha,
                            pcmci_pc_alpha=pcmci_pc_alpha,
                            pcmci_fdr_method=pcmci_fdr_method,
                            pcmci_cmi_knn=pcmci_cmi_knn,
                            pcmci_cmi_sig_samples=pcmci_cmi_sig_samples,
                        )
                    )
                    df = pd.DataFrame(rows)
                    output_csv.parent.mkdir(parents=True, exist_ok=True)
                    df.to_csv(output_csv, index=False)
    df = pd.DataFrame(rows)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_csv, index=False)

    case_summary = (
        df.groupby(['selection_rule', 'case_id', 'family', 'truth_is_nonprefix', 'pipeline', 'selection_mode', 'prescreen'])
          .agg(
              var_precision_mean=('var_precision', 'mean'),
              var_recall_mean=('var_recall', 'mean'),
              var_f1_mean=('var_f1', 'mean'),
              var_exact_mean=('var_exact', 'mean'),
              lag_f1_mean=('lag_f1', 'mean'),
              lag_exact_mean=('lag_exact', 'mean'),
              lag_jaccard_mean=('lag_jaccard', 'mean'),
              lag_size_error_mean=('lag_size_error', 'mean'),
              runtime_mean=('runtime_sec', 'mean'),
          )
          .reset_index()
    )
    case_summary_path = output_csv.with_name(output_csv.stem + '_case_summary.csv')
    case_summary.to_csv(case_summary_path, index=False)

    family_summary = (
        df.groupby(['selection_rule', 'family', 'truth_is_nonprefix', 'pipeline', 'selection_mode', 'prescreen'])
          .agg(
              var_f1_mean=('var_f1', 'mean'),
              var_exact_mean=('var_exact', 'mean'),
              lag_f1_mean=('lag_f1', 'mean'),
              lag_exact_mean=('lag_exact', 'mean'),
              lag_jaccard_mean=('lag_jaccard', 'mean'),
              lag_size_error_mean=('lag_size_error', 'mean'),
              runtime_mean=('runtime_sec', 'mean'),
          )
          .reset_index()
    )
    family_summary_path = output_csv.with_name(output_csv.stem + '_family_summary.csv')
    family_summary.to_csv(family_summary_path, index=False)

    overall_summary = (
        df.groupby(['selection_rule', 'pipeline', 'selection_mode', 'prescreen'])
          .agg(
              var_f1_mean=('var_f1', 'mean'),
              var_exact_mean=('var_exact', 'mean'),
              lag_f1_mean=('lag_f1', 'mean'),
              lag_exact_mean=('lag_exact', 'mean'),
              lag_jaccard_mean=('lag_jaccard', 'mean'),
              lag_size_error_mean=('lag_size_error', 'mean'),
              runtime_mean=('runtime_sec', 'mean'),
          )
          .reset_index()
    )
    overall_summary_path = output_csv.with_name(output_csv.stem + '_overall_summary.csv')
    overall_summary.to_csv(overall_summary_path, index=False)
    return df, case_summary, family_summary, overall_summary, case_summary_path, family_summary_path, overall_summary_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--pipelines',
        nargs='+',
        default=list(PIPELINES.keys()),
        choices=list(PIPELINES.keys()),
        help='Choose among TEFS pipelines and PCMCI baselines.',
    )
    parser.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2, 3, 4])
    parser.add_argument('--cases', nargs='+', default=[f'S{i}' for i in range(1, 13)], choices=[f'S{i}' for i in range(1, 13)])
    parser.add_argument('--output-csv', type=Path, default=Path('synthetic_results_with_pcmci.csv'))
    parser.add_argument('--T', type=int, default=800)
    parser.add_argument('--p', type=int, default=10)
    parser.add_argument('--n-jobs', type=int, default=1)
    parser.add_argument('--selection-rule', choices=['oracle_n', 'threshold', 'early_stop', 'both'], default='both')
    parser.add_argument('--final-threshold', type=float, default=0.0)
    parser.add_argument('--prescreen-group-n-features', type=int, default=None)
    parser.add_argument('--prescreen-hier-n-features', type=int, default=None)
    parser.add_argument('--prescreen-group-threshold', type=float, default=None)
    parser.add_argument('--prescreen-hier-threshold', type=float, default=None)
    # PCMCI-specific benchmark controls.
    parser.add_argument('--pcmci-alpha', type=float, default=0.05, help='Alpha level used to threshold PCMCI p-values.')
    parser.add_argument('--pcmci-pc-alpha', type=float, default=0.2, help='PCMCI PC-stage significance level.')
    parser.add_argument('--pcmci-fdr-method', choices=['none', 'fdr_bh'], default='none', help='Optional FDR correction passed to PCMCI.')
    parser.add_argument('--pcmci-cmi-knn', type=float, default=0.2, help='CMIknn knn parameter passed to Tigramite.')
    parser.add_argument('--pcmci-cmi-sig-samples', type=int, default=200, help='Number of shuffle samples for CMIknn significance.')

    args = parser.parse_args()

    _, case_summary, family_summary, overall_summary, case_summary_path, family_summary_path, overall_summary_path = run_benchmark(
        pipelines=args.pipelines,
        seeds=args.seeds,
        output_csv=args.output_csv,
        T=args.T,
        p=args.p,
        n_jobs=args.n_jobs,
        selection_rule=args.selection_rule,
        final_threshold=args.final_threshold,
        prescreen_group_n_features=args.prescreen_group_n_features,
        prescreen_hier_n_features=args.prescreen_hier_n_features,
        prescreen_group_threshold=args.prescreen_group_threshold,
        prescreen_hier_threshold=args.prescreen_hier_threshold,
        cases=args.cases,
        pcmci_alpha=args.pcmci_alpha,
        pcmci_pc_alpha=args.pcmci_pc_alpha,
        pcmci_fdr_method=args.pcmci_fdr_method,
        pcmci_cmi_knn=args.pcmci_cmi_knn,
        pcmci_cmi_sig_samples=args.pcmci_cmi_sig_samples,
    )
    print(f'Wrote detailed results to {args.output_csv}')
    print(f'Wrote case summary to {case_summary_path}')
    print(f'Wrote family summary to {family_summary_path}')
    print(f'Wrote overall summary to {overall_summary_path}')
    print('\nOverall summary:')
    print(overall_summary)
    print('\nFamily summary:')
    print(family_summary)


if __name__ == '__main__':
    main()
