# P-value VAR for CausalDynamics Simple

Use `run_var_significance_causaldynamics_matched.py` with
`cd_simple_runner_common.py` in the same directory.

The script fits a dense OLS VAR per trajectory and sends only a binary final
graph to the CausalDynamics scorer:

```text
edge[target, source] = 1[adjusted coefficient p-value < alpha]
```

At `--maxlags 1`, each directed edge uses the p-value of its unique lag-1
coefficient. The default `bonferroni_lags` setting is identical to no
correction at p=1, but becomes CauseMe-like when p>1 because it corrects the
minimum p-value selected across lags.

## Smoke test

```bash
python run_var_significance_causaldynamics_matched.py \
  --simple-root /path/to/data/simple \
  --baseline-metrics audit_cd_simple_all_conditions/baseline_metrics_per_system.csv \
  --out results_varsig_simple_smoke \
  --conditions noise=0.00_confounder=False \
  --max-systems 1 \
  --maxlags 1 \
  --trend n \
  --alpha 0.05 \
  --pvalue-correction bonferroni_lags
```

## Full three-condition matched run

```bash
python run_var_significance_causaldynamics_matched.py \
  --simple-root /path/to/data/simple \
  --baseline-metrics audit_cd_simple_all_conditions/baseline_metrics_per_system.csv \
  --out results_varsig_simple_p1 \
  --maxlags 1 \
  --trend n \
  --alpha 0.05 \
  --pvalue-correction bonferroni_lags
```

The expected matched cohorts are:
- Default (`noise=0.00_confounder=False`): 54 systems
- Noise (`noise=0.50_confounder=False`): 56 systems
- Confounder (`noise=0.00_confounder=True`): 46 systems

The runner produces:
```text
<out>/
  selected_cohort_manifest.csv
  all_metrics_per_system.csv
  varsig_p1_trendn_alpha0.05_bonferroni_lags/
    metrics_per_system.csv
    metrics_summary_macro_over_systems.csv
    cohort_manifest.csv
    method_meta.json
    predictions_binary_target_source/
    pvalues_raw_target_source/
    pvalues_adjusted_target_source/
    selected_lags_target_source/
    selected_abs_coefficients_target_source/
```

Read `Joint_AUROC`, `Joint_AUPRC`, and `Joint_SHD` as metrics of a binary
hard-decision graph. Because binary scores create many ties, do not compare
these AUROC/AUPRC results to continuous-score Dense VAR as if they answered
the same ranking question.
