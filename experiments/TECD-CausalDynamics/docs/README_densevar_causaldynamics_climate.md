# Dense VAR for CausalDynamics Climate

Use `run_densevar_causaldynamics_climate.py` with the companion
`cd_experiment_runner_common_exclude.py` in the same directory.

The runner is a continuous-score Dense VAR(p) comparator:

```text
Y(t) = A_1 Y(t-1) + ... + A_p Y(t-p) + epsilon(t)
score[target, source] = max_l |A_l[target, source]|
```

Use `--maxlags 1 --trend n` for the frozen lag-1 comparison against TEFS.

## MAOOAM

Smoke test:

```bash
python run_densevar_causaldynamics_climate.py \
  --data-dir /path/to/data/climate/coupled_atmos_ocean \
  --baseline-metrics audit_maooam/baseline_metrics_per_system.csv \
  --out results_densevar_maooam_smoke \
  --max-systems 1 \
  --max-trajectories 1 \
  --maxlags 1 \
  --trend n
```

Full run:

```bash
python run_densevar_causaldynamics_climate.py \
  --data-dir /path/to/data/climate/coupled_atmos_ocean \
  --baseline-metrics audit_maooam/baseline_metrics_per_system.csv \
  --out results_densevar_maooam_p1 \
  --maxlags 1 \
  --trend n
```

## ENSO

Full 11-graph run:

```bash
python run_densevar_causaldynamics_climate.py \
  --data-dir /path/to/data/climate/<actual-enso-directory> \
  --baseline-metrics audit_enso/baseline_metrics_per_system.csv \
  --out results_densevar_enso_p1 \
  --maxlags 1 \
  --trend n
```

Do not pass `--cohort-exclude-methods RCD` if your current ENSO audit confirms
all 11 RCD result files. Leave the option empty: that keeps the complete
11-graph common cohort.

Outputs:
```text
<out>/densevar_p1_trendn/
  metrics_per_system.csv
  metrics_summary_macro_over_systems.csv
  cohort_manifest.csv
  method_meta.json
  predictions_target_source/
  lags_target_source/
```

Compare `metrics_summary_macro_over_systems.csv` to the corresponding
`baseline_summary_common_systems.csv`. Read raw AUPRC relative to
`Null_AUPRC`. Use AUROC/AUPRC as primary metrics; SHD is supplementary only,
because 0.5 is not a calibrated coefficient threshold.
