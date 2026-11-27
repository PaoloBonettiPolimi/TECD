# P-value VAR climate runner

This runner creates a **binary OLS VAR significance graph** for CausalDynamics
MAOOAM and ENSO.

For each trajectory and target/source pair, it fits VAR(p), extracts
coefficient p-values, and outputs:

```text
edge[target, source] = 1[adjusted p-value < alpha]
```

At the intended lag-1 setting, `--maxlags 1`, each edge uses the p-value of
its single lag-1 coefficient. The final 0/1 adjacency is what enters the
CausalDynamics AUROC/AUPRC/SHD scorer.

## MAOOAM

```bash
python run_var_significance_causaldynamics_climate.py \
  --data-dir /path/to/data/climate/coupled_atmos_ocean \
  --baseline-metrics audit_maooam/baseline_metrics_per_system.csv \
  --out results_varsig_maooam_p1 \
  --maxlags 1 \
  --trend n \
  --alpha 0.05 \
  --pvalue-correction none
```

## ENSO, full 11-graph cohort

```bash
python run_var_significance_causaldynamics_climate.py \
  --data-dir /path/to/data/climate/<actual-enso-directory> \
  --baseline-metrics audit_enso/baseline_metrics_per_system.csv \
  --out results_varsig_enso_p1 \
  --maxlags 1 \
  --trend n \
  --alpha 0.05 \
  --pvalue-correction none
```

## Why `none`?

For a one-lag VAR, there is no selection across lags, so:
- `none` and `bonferroni_lags` give the same p-values;
- `none` keeps the edge rule analogous to CausalDynamics PCMCI+, which
  thresholds at p < .05.

For a later p>1 sensitivity:
- `bonferroni_lags` corrects each edge's minimum p-value for choosing among
  p lags, analogous to the optional CauseMe correction;
- `fdr_bh` controls false discovery rate across all D×D directed edges of
  one trajectory.

The runner saves binary predictions, raw and adjusted p-values, selected lags,
and official / off-diagonal metrics.
