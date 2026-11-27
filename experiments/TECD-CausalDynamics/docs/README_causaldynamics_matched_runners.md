# CausalDynamics Simple — matched TEFS and dense-VAR runners

These runners evaluate new methods on the exact **per-condition system cohort** shared by the ten CausalDynamics baseline methods already present in the downloaded release.

## Files

- `cd_simple_runner_common.py`  
  Shared loader, matched-cohort selection, official-style scores, off-diagonal diagnostics.

- `run_tefs_causaldynamics_matched.py`  
  TEFS runner.

- `run_densevar_causaldynamics_matched.py`  
  Dense continuous-score VAR runner.

## Required audit first

Run the baseline audit you already created:

```bash
python audit_causaldynamics_simple_baselines.py \
  --simple-root /path/to/data/simple \
  --out audit_cd_simple_all_conditions
```

Both runners require:

```text
audit_cd_simple_all_conditions/baseline_metrics_per_system.csv
```

The runners use this file to select the intersection of system IDs evaluated by every supplied CausalDynamics baseline in each condition. Therefore the comparison is fair **within each condition**.

## Lag-1 protocol

For direct alignment with CausalDynamics PCMCI+ and VARLiNGAM, use:

```bash
--feature-lag-sets 1
--auto-lag-sets 1
```

This estimates a one-step temporal quantity of the form:

```text
I(X(t-1); Y(t) | Y(t-1), Z(t-1))
```

Do **not** use `--feature-lag-sets 0,1` for the headline lagged causal result. Raw lag 0 denotes the contemporaneous source `X(t)`, which leaks same-time association into the temporal graph.

The TEFS implementation uses an internal `lag_features=[0]` only after selected columns have already been shifted by their raw lag. It does not add raw contemporaneous features.

## Smoke tests

### TEFS

```bash
python run_tefs_causaldynamics_matched.py \
  --simple-root /path/to/data/simple \
  --baseline-metrics audit_cd_simple_all_conditions/baseline_metrics_per_system.csv \
  --tefs-root /path/to/project-containing-tefs_local \
  --out results_tefs_smoke \
  --conditions noise=0.00_confounder=False \
  --max-systems 1 \
  --pipelines mixed \
  --k 10 \
  --feature-lag-sets 1 \
  --auto-lag-sets 1 \
  --n-jobs 1 \
  --no-write-supports
```

### Dense VAR(1)

```bash
python run_densevar_causaldynamics_matched.py \
  --simple-root /path/to/data/simple \
  --baseline-metrics audit_cd_simple_all_conditions/baseline_metrics_per_system.csv \
  --out results_densevar_smoke \
  --conditions noise=0.00_confounder=False \
  --max-systems 1 \
  --maxlags 1 \
  --trend n
```

## Full matched evaluation

### TEFS

```bash
python run_tefs_causaldynamics_matched.py \
  --simple-root /path/to/data/simple \
  --baseline-metrics audit_cd_simple_all_conditions/baseline_metrics_per_system.csv \
  --tefs-root /path/to/project-containing-tefs_local \
  --out results_tefs_lag1 \
  --pipelines mixed \
  --k 10 \
  --feature-lag-sets 1 \
  --auto-lag-sets 1 \
  --n-jobs 1
```

### Dense VAR(1)

```bash
python run_densevar_causaldynamics_matched.py \
  --simple-root /path/to/data/simple \
  --baseline-metrics audit_cd_simple_all_conditions/baseline_metrics_per_system.csv \
  --out results_densevar_lag1 \
  --maxlags 1 \
  --trend n
```

## Output

Each method/settings folder writes:

```text
metrics_per_system.csv
metrics_summary_macro_over_systems.csv
cohort_manifest.csv
method_meta.json
predictions_target_source/<condition>/<system>.npy
lags_target_source/<condition>/<system>.npy
```

`metrics_summary_macro_over_systems.csv` is the main table to compare against the baseline audit's `baseline_summary_common_systems.csv`.

The standard `Joint_*` metrics include the diagonal, matching CausalDynamics. `Offdiag_*` are supplementary diagnostics that remove self-links and should be used to interpret cross-variable discovery separately.

## Dense VAR versus VARLiNGAM

The dense VAR runner is a new continuous-score comparator, not a reimplementation of the benchmark's binary VARLiNGAM baseline. Its score is `|A_1[target, source]|` at `--maxlags 1`, with no intercept by default after the benchmark's global z-standardization.
