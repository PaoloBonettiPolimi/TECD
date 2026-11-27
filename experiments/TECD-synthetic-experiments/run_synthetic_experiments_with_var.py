from __future__ import annotations

import argparse
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple, Any

import numpy as np
import pandas as pd

# VAR-only runs do not require the local TEFS package. Keep the TEFS import
# optional so `--pipelines var` remains usable as a standalone benchmark.
try:
    from tefs_local.selection_modes import TEFSSelectionModes
except Exception:
    TEFSSelectionModes = None  # type: ignore[assignment]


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
    # TEFS selectors and the VAR benchmark share the same benchmark loop.
    method_family: str = 'tefs'


PIPELINES: Dict[str, PipelineSpec] = {
    'group': PipelineSpec('group', 'group', 'none'),
    'hier': PipelineSpec('hier', 'hier', 'none'),
    'hier_group': PipelineSpec('hier_group', 'hier', 'group'),
    'mixed': PipelineSpec('mixed', 'mixed', 'none'),
    'mixed_group': PipelineSpec('mixed_group', 'mixed', 'group'),
    'mixed_group_hier': PipelineSpec('mixed_group_hier', 'mixed', 'group_hier'),
    # Linear multivariate VAR benchmark.
    'var': PipelineSpec('var', 'var', 'none', method_family='var'),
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

    # VAR is evaluated at lag-atom resolution for oracle_n.
    if pipeline.method_family == 'var':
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



# Lazy import so the TEFS pipelines still run when statsmodels is unavailable.
def _import_statsmodels_var() -> Dict[str, Any]:
    try:
        from statsmodels.stats.multitest import multipletests
        from statsmodels.tsa.api import VAR
    except Exception as exc:
        raise ImportError(
            "VAR pipeline requested, but statsmodels could not be imported. "
            "Install statsmodels, or run only TEFS pipelines."
        ) from exc
    return {
        'VAR': VAR,
        'multipletests': multipletests,
    }


@dataclass(frozen=True)
class VARSelectionSummary:
    selected_variables: List[str]
    selected_atoms: List[str]
    raw_pvalues_by_atom: Dict[str, float]
    adjusted_pvalues_by_atom: Dict[str, float]
    coefficients_by_atom: Dict[str, float]
    lag_order: int


def _adjust_var_pvalues(
    raw_pvalues_by_atom: Dict[str, float],
    var_fdr_method: str,
) -> Dict[str, float]:
    """Return p-values used for support extraction.

    ``none`` retains coefficient-wise target-equation p-values. ``fdr_bh``
    applies Benjamini--Hochberg across all candidate predictor-lag atoms for
    the target equation in a case.
    """
    if var_fdr_method not in {'none', 'fdr_bh'}:
        raise ValueError("var_fdr_method must be 'none' or 'fdr_bh'")

    adjusted = dict(raw_pvalues_by_atom)
    finite_atoms = [
        atom_name
        for atom_name, pvalue in raw_pvalues_by_atom.items()
        if np.isfinite(pvalue)
    ]
    if var_fdr_method == 'fdr_bh' and finite_atoms:
        mods = _import_statsmodels_var()
        _, corrected, _, _ = mods['multipletests'](
            [raw_pvalues_by_atom[atom_name] for atom_name in finite_atoms],
            alpha=0.05,
            method='fdr_bh',
        )
        adjusted.update(
            {atom_name: float(pvalue) for atom_name, pvalue in zip(finite_atoms, corrected)}
        )
    return adjusted


def fit_var_one_case(
    case: SyntheticCase,
    pipeline: PipelineSpec,
    selection_rule: str,
    var_alpha: float,
    var_fdr_method: str,
    var_trend: str,
) -> VARSelectionSummary:
    """Fit one unrestricted multivariate VAR and extract support for Y.

    Each predictor X_j and Y itself enter every equation through the complete
    lag horizon. Support is evaluated only for X_j -> Y coefficient atoms,
    matching the synthetic ground truth and avoiding self-lag Y terms.
    """
    if pipeline.method_family != 'var':
        raise ValueError('fit_var_one_case only supports the VAR pipeline')
    if selection_rule not in {'oracle_n', 'threshold', 'early_stop'}:
        raise ValueError("selection_rule must be 'oracle_n', 'threshold', or 'early_stop'")
    if not 0.0 < var_alpha < 1.0:
        raise ValueError('var_alpha must lie strictly between 0 and 1')
    if var_trend not in {'n', 'c', 'ct', 'ctt'}:
        raise ValueError("var_trend must be one of 'n', 'c', 'ct', or 'ctt'")

    mods = _import_statsmodels_var()
    VAR = mods['VAR']

    lag_order = max(case.lag_features)
    node_names = list(case.var_names) + ['Y']
    target_name = 'Y'
    data = pd.DataFrame(
        np.column_stack([case.features, case.target.reshape(-1)]),
        columns=node_names,
    )

    # With k endogenous series and p lags, each target equation has k*p lag
    # regressors plus deterministic terms. Fail with a direct message before
    # statsmodels produces an opaque singular-matrix error.
    n_deterministic = {'n': 0, 'c': 1, 'ct': 2, 'ctt': 3}[var_trend]
    n_effective_obs = len(data) - lag_order
    n_regressors = len(node_names) * lag_order + n_deterministic
    if n_effective_obs <= n_regressors:
        raise ValueError(
            f"VAR({lag_order}) is not estimable for {case.case_id}: "
            f"{n_effective_obs} effective observations for {n_regressors} regressors. "
            "Increase T, reduce p, or reduce Lmax."
        )

    try:
        fitted = VAR(data).fit(maxlags=lag_order, ic=None, trend=var_trend)
    except Exception as exc:
        raise RuntimeError(
            f"VAR({lag_order}) fit failed for {case.case_id}. "
            "This can happen when the lagged design is singular or nearly singular."
        ) from exc

    if fitted.k_ar != lag_order:
        raise RuntimeError(
            f"VAR selected {fitted.k_ar} lags for {case.case_id}, expected {lag_order}. "
            "The benchmark requires the specified lag horizon."
        )

    candidate_rows: List[Tuple[str, str, float, float]] = []
    for var in case.var_names:
        for lag in case.lag_features:
            term_name = f'L{lag}.{var}'
            atom_name = atom(var, lag)
            try:
                raw_pvalue = float(fitted.pvalues.loc[term_name, target_name])
                coefficient = float(fitted.params.loc[term_name, target_name])
            except KeyError as exc:
                raise RuntimeError(
                    f"Expected VAR term {term_name!r} was absent from the target equation."
                ) from exc
            candidate_rows.append((atom_name, var, raw_pvalue, coefficient))

    raw_pvalues_by_atom = {atom_name: pvalue for atom_name, _, pvalue, _ in candidate_rows}
    coefficients_by_atom = {atom_name: coefficient for atom_name, _, _, coefficient in candidate_rows}
    adjusted_pvalues_by_atom = _adjust_var_pvalues(raw_pvalues_by_atom, var_fdr_method)

    if selection_rule == 'oracle_n':
        n_atom = len(case.true_parent_atoms)
        ranked = sorted(
            candidate_rows,
            key=lambda row: (
                not np.isfinite(adjusted_pvalues_by_atom[row[0]]),
                adjusted_pvalues_by_atom[row[0]]
                if np.isfinite(adjusted_pvalues_by_atom[row[0]])
                else math.inf,
                -abs(row[3]),
                row[0],
            ),
        )
        selected_atoms = [row[0] for row in ranked[:n_atom]]
    else:
        # VAR has no path-based early-stop counterpart. For comparability with
        # the other benchmark baselines, early_stop is treated as alpha-threshold support.
        selected_atoms = [
            atom_name
            for atom_name, _, _, _ in candidate_rows
            if np.isfinite(adjusted_pvalues_by_atom[atom_name])
            and adjusted_pvalues_by_atom[atom_name] <= var_alpha
        ]

    selected_lag_dict: Dict[str, List[int]] = {}
    for atom_name in selected_atoms:
        var, lag = atom_name.rsplit('@lag', 1)
        selected_lag_dict.setdefault(var, []).append(int(lag))
    selected_variables = sorted(
        selected_lag_dict,
        key=lambda var: case.var_names.index(var),
    )

    return VARSelectionSummary(
        selected_variables=selected_variables,
        selected_atoms=sorted(selected_atoms),
        raw_pvalues_by_atom=raw_pvalues_by_atom,
        adjusted_pvalues_by_atom=adjusted_pvalues_by_atom,
        coefficients_by_atom=coefficients_by_atom,
        lag_order=lag_order,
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
    # VAR-specific parameters.
    var_alpha: float = 0.05,
    var_fdr_method: str = 'none',
    var_trend: str = 'c',
) -> Dict[str, Any]:
    start = time.perf_counter()

    if selection_rule not in {'oracle_n', 'threshold', 'early_stop'}:
        raise ValueError("selection_rule must be 'oracle_n', 'threshold', or 'early_stop'")

    oracle = default_oracle_sizes(case, pipeline)
    final_n_features = oracle['final_n_features'] if selection_rule == 'oracle_n' else None
    if selection_rule == 'oracle_n' and prescreen_group_n_features is None:
        prescreen_group_n_features = oracle['prescreen_group_n_features']
    if selection_rule == 'oracle_n' and prescreen_hier_n_features is None:
        prescreen_hier_n_features = oracle['prescreen_hier_n_features']

    if pipeline.method_family == 'var':
        summary = fit_var_one_case(
            case=case,
            pipeline=pipeline,
            selection_rule=selection_rule,
            var_alpha=var_alpha,
            var_fdr_method=var_fdr_method,
            var_trend=var_trend,
        )
        elapsed = time.perf_counter() - start
        pred_vars = set(summary.selected_variables)
        var_metrics = support_metrics(pred_vars, case.true_parent_vars)
        pred_atoms = set(summary.selected_atoms)
        atom_metrics = support_metrics(pred_atoms, case.true_parent_atoms)

        row: Dict[str, Any] = {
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
            'benchmark_method_family': 'var',
            'var_alpha': float(var_alpha),
            'var_fdr_method': var_fdr_method,
            'var_trend': var_trend,
            'var_lag_order': float(summary.lag_order),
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

    if TEFSSelectionModes is None:
        raise ImportError(
            "A TEFS pipeline was requested, but tefs_local could not be imported. "
            "Install/configure tefs_local, or run with --pipelines var."
        )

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
        'var_alpha': math.nan,
        'var_fdr_method': '',
        'var_trend': '',
        'var_lag_order': math.nan,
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
    # VAR-specific parameters.
    var_alpha: float = 0.05,
    var_fdr_method: str = 'none',
    var_trend: str = 'c',
):
    cases = list(cases) if cases is not None else [f'S{i}' for i in range(1, 13)]
    rules = ['oracle_n', 'early_stop'] if selection_rule == 'both' else [selection_rule]
    rows: List[Dict[str, Any]] = []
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
                            var_alpha=var_alpha,
                            var_fdr_method=var_fdr_method,
                            var_trend=var_trend,
                        )
                    )
                    # Persist incremental results so longer benchmark grids can
                    # be resumed from the completed output if interrupted.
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
    return (
        df,
        case_summary,
        family_summary,
        overall_summary,
        case_summary_path,
        family_summary_path,
        overall_summary_path,
    )



def main():
    parser = argparse.ArgumentParser(
        description=(
            'Run the 12 synthetic support-recovery experiments for TEFS pipelines '
            'and an unrestricted multivariate VAR baseline.'
        )
    )
    parser.add_argument(
        '--pipelines',
        nargs='+',
        default=list(PIPELINES.keys()),
        choices=list(PIPELINES.keys()),
        help='Choose among TEFS pipelines and the VAR baseline.',
    )
    parser.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2, 3, 4])
    parser.add_argument(
        '--cases',
        nargs='+',
        default=[f'S{i}' for i in range(1, 13)],
        choices=[f'S{i}' for i in range(1, 13)],
    )
    parser.add_argument('--output-csv', type=Path, default=Path('synthetic_results_with_var.csv'))
    parser.add_argument('--T', type=int, default=800)
    parser.add_argument('--p', type=int, default=10)
    parser.add_argument('--n-jobs', type=int, default=1)
    parser.add_argument(
        '--selection-rule',
        choices=['oracle_n', 'threshold', 'early_stop', 'both'],
        default='both',
    )
    parser.add_argument('--final-threshold', type=float, default=0.0)
    parser.add_argument('--prescreen-group-n-features', type=int, default=None)
    parser.add_argument('--prescreen-hier-n-features', type=int, default=None)
    parser.add_argument('--prescreen-group-threshold', type=float, default=None)
    parser.add_argument('--prescreen-hier-threshold', type=float, default=None)

    parser.add_argument(
        '--var-alpha',
        type=float,
        default=0.05,
        help='Coefficient p-value threshold for VAR support extraction.',
    )
    parser.add_argument(
        '--var-fdr-method',
        choices=['none', 'fdr_bh'],
        default='none',
        help='Optional correction across all X-to-Y predictor-lag atoms in each case.',
    )
    parser.add_argument(
        '--var-trend',
        choices=['n', 'c', 'ct', 'ctt'],
        default='c',
        help='Deterministic term supplied to statsmodels VAR.fit (default: constant).',
    )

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
        var_alpha=args.var_alpha,
        var_fdr_method=args.var_fdr_method,
        var_trend=args.var_trend,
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
