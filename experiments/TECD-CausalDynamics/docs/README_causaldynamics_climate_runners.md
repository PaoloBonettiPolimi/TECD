# CausalDynamics Climate: matched baseline audit + TEFS runner

Use these scripts for one experiment directory at a time.

Typical MAOOAM command layout:

```text
/path/to/data/climate/coupled_atmos_ocean/
├── data/
│   └── *.nc
└── eval/
    ├── pcmciplus/
    ├── fpcmci/
    └── ...
```

The ENSO experiment may have a different final directory name in your download.
Pass that exact directory as `--data-dir`.

## 1. Audit precomputed baseline files

MAOOAM:

```bash
python audit_causaldynamics_experiment_baselines.py \
  --data-dir /path/to/data/climate/coupled_atmos_ocean \
  --out audit_maooam
```

ENSO:

```bash
python audit_causaldynamics_experiment_baselines.py \
  --data-dir /path/to/data/climate/<your-enso-directory> \
  --out audit_enso
```

This reads the supplied `eval/<baseline>/<system>.nc` metric files. It does
not rerun baselines. The output
`baseline_metrics_per_system.csv` defines the system-file intersection across
all ten benchmark baselines.

## 2. Dry-run TEFS

```bash
python run_tefs_causaldynamics_climate_condself.py \
  --data-dir /path/to/data/climate/coupled_atmos_ocean \
  --baseline-metrics audit_maooam/baseline_metrics_per_system.csv \
  --tefs-root /path/to/project-containing-tefs_local \
  --out results_tefs_maooam \
  --max-systems 1 \
  --max-trajectories 1 \
  --pipelines mixed \
  --k 5 \
  --feature-lag-sets 1 \
  --auto-lag-sets 1 \
  --dry-run
```

## 3. MAOOAM smoke test

```bash
python run_tefs_causaldynamics_climate_condself.py \
  --data-dir /path/to/data/climate/coupled_atmos_ocean \
  --baseline-metrics audit_maooam/baseline_metrics_per_system.csv \
  --tefs-root /path/to/project-containing-tefs_local \
  --out results_tefs_maooam_smoke \
  --max-systems 1 \
  --max-trajectories 1 \
  --pipelines mixed \
  --k 5 \
  --feature-lag-sets 1 \
  --auto-lag-sets 1 \
  --n-jobs 1
```

## 4. Full MAOOAM

```bash
python run_tefs_causaldynamics_climate_condself.py \
  --data-dir /path/to/data/climate/coupled_atmos_ocean \
  --baseline-metrics audit_maooam/baseline_metrics_per_system.csv \
  --tefs-root /path/to/project-containing-tefs_local \
  --out results_tefs_maooam_k5_lag1 \
  --pipelines mixed \
  --k 5 \
  --feature-lag-sets 1 \
  --auto-lag-sets 1 \
  --n-jobs 1 \
  --no-write-supports
```

## 5. Full ENSO

```bash
python run_tefs_causaldynamics_climate_condself.py \
  --data-dir /path/to/data/climate/<your-enso-directory> \
  --baseline-metrics audit_enso/baseline_metrics_per_system.csv \
  --tefs-root /path/to/project-containing-tefs_local \
  --out results_tefs_enso_k5_lag1 \
  --pipelines mixed \
  --k 5 \
  --feature-lag-sets 1 \
  --auto-lag-sets 1 \
  --n-jobs 1 \
  --no-write-supports
```

## Score convention

The runner follows the official evaluator:
- uses `adjacency_matrix_summary` when present, otherwise `adjacency_matrix`;
- selects component 0 when time_series is four-dimensional;
- z-standardizes over time and trajectories within each system file;
- reports official full-matrix `Joint_*` metrics and supplementary
  `Offdiag_*` metrics.

For TEFS:
- cross edges use `I(X(t-1); Y(t) | Y(t-1), Z(t-1))`;
- diagonal self-links use conditional autoregressive CMI
  `I(Y(t-1); Y(t) | Z_selected(t-1))`.

The k=5 setting is transferred from the Simple-tier sensitivity analysis; it
is not tuned separately on climate labels. Keep lag 1 for the headline
comparison, and treat multi-lag configurations as a clearly labelled
supplementary sensitivity study.
