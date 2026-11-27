# TECD — CausalDynamics experiments

Source code for the **CausalDynamics** evaluation accompanying *Transfer Entropy
Causal Discovery: Grouped, Hierarchical, and Mixed Discovery in Multivariate
Time Series*. This directory contains the local TECD implementation, experiment
runners, baseline comparisons, and benchmark-cohort audit utilities.

The publicly released benchmark observations and baseline evaluations are **not
bundled**. The original archive contained large, duplicated results trees and
multiple exported copies; those were excluded from this code-first release.
See [`data/README.md`](data/README.md) for the official data source and layout.

## Installation

Python 3.10+ is recommended. From this directory:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

To reproduce the optional PCMCI+ baseline or build a graph visualization with
`--run-pcmciplus`, also install `pip install -r requirements-optional.txt`.
The original benchmark's closest environment uses Python 3.10 and NumPy <2;
for exact comparisons, recreate the versions listed by the upstream benchmark.
Run offline smoke tests using `python -m unittest discover -s tests -v`.

## Experimental protocol

1. Download the official CausalDynamics data and its precomputed baseline evaluation
   files. Keep each system's `data/*.nc` alongside its `eval/<method>/*.nc` directory.
2. **Audit the baseline files** to identify system IDs available for all comparison
   methods; each experiment's cohort is matched *within its condition*.
3. Run TECD and VAR on the resulting matched system sets.
4. Report Joint AUROC/AUPRC for the benchmark comparisons. These metrics **include
   diagonal self-links**; supplementary off-diagonal scores isolate cross-process edges.

### Simple: Default, Noise, Confounder

```bash
python audit_causaldynamics_simple_baselines.py \
  --simple-root data/simple \
  --out results/audit_simple
```

The audit creates `results/audit_simple/baseline_metrics_per_system.csv`, which
all Simple runs below use. The observed common cohorts in the manuscript have
54 Default, 56 Noise, and 46 Confounder systems; counts can change with the
upstream benchmark version.

**One-lag mixed discovery, conditional self-link scoring:**

```bash
python run_tefs_causaldynamics_matched_condself.py \
  --simple-root data/simple \
  --baseline-metrics results/audit_simple/baseline_metrics_per_system.csv \
  --out results/tecd_simple_l1 \
  --pipelines mixed --k 5 \
  --feature-lag-sets 1 --auto-lag-sets 1 --n-jobs 1
```

**Three-lag grouped–hierarchical–mixed discovery:**

```bash
python run_tefs_causaldynamics_matched_condself.py \
  --simple-root data/simple \
  --baseline-metrics results/audit_simple/baseline_metrics_per_system.csv \
  --out results/tecd_simple_l3_ghm \
  --pipelines group_hier_mixed --k 5 \
  --feature-lag-sets 1,2,3 --auto-lag-sets 1 --n-jobs 1
```

The `group_hier_mixed` switch applies grouped source selection, nested horizon
refinement, then mixed lag selection. The source history is 1–3 lags but the
target history remains lag 1. These commands demonstrate supported settings;
**the L=3 result files and exact saved run metadata from the separate GHM study
are not included in the supplied archive**. Confirm all relevant flags before
using the generated outputs as an exact reproduction of a manuscript table.

For neighborhood sensitivity with **marginal** diagonal self scores, use
`run_tefs_causaldynamics_matched.py` (without `_condself`) and `--k 5 10 20`.

**Binary OLS VAR(1), coefficient p-value threshold 0.05:**

```bash
python run_var_significance_causaldynamics_matched.py \
  --simple-root data/simple \
  --baseline-metrics results/audit_simple/baseline_metrics_per_system.csv \
  --out results/varsig_simple \
  --maxlags 1 --trend n --alpha 0.05 \
  --pvalue-correction bonferroni_lags
```

To generate a dense continuous-score VAR reference instead, use
`run_densevar_causaldynamics_matched.py`; these are different scoring rules.

### Climate: MAOOAM and coupled-ENSO

Run the audit separately for each climate experiment directory:

```bash
python audit_causaldynamics_experiment_baselines.py \
  --data-dir data/climate/coupled_atmos_ocean --out results/audit_maooam
python audit_causaldynamics_experiment_baselines.py \
  --data-dir data/climate/coupled_enso --out results/audit_enso
```

Then run mixed TECD on MAOOAM (replace the paths with the upstream release's
actual names where needed):

```bash
python run_tefs_causaldynamics_climate_condself.py \
  --data-dir data/climate/coupled_atmos_ocean \
  --baseline-metrics results/audit_maooam/baseline_metrics_per_system.csv \
  --out results/tecd_maooam_l1 --pipelines mixed --k 5 \
  --feature-lag-sets 1 --auto-lag-sets 1 --n-jobs 1
```

For L=3 GHM on the same data, change the last line to
`--feature-lag-sets 1,2,3 --auto-lag-sets 1 --n-jobs 1` and change the pipeline
to `--pipelines group_hier_mixed`. The same runner supports ENSO after passing
`--data-dir data/climate/coupled_enso` and its corresponding audit CSV.

The VAR climate comparator is
`run_var_significance_causaldynamics_climate.py --maxlags 1 --trend n --alpha 0.05
--pvalue-correction none` with the same `--data-dir`, `--baseline-metrics`, and
`--out` flags.

## Files

- `tefs_local/`: the local nearest-neighbor transfer-entropy estimator and TECD
  grouped/hierarchical/mixed selection implementation.
- `run_tefs_causaldynamics_matched*.py`: Simple-tier TECD, either marginal or
  conditional self-link scoring.
- `run_tefs_causaldynamics_climate_condself.py`: climate-tier TECD with
  conditional diagonal scores.
- `audit_causaldynamics_*baselines.py`: read benchmark-provided baseline
  NetCDF results and construct matched cohorts; these do not rerun baselines.
- `run_var_significance_*.py`: binary p-value VAR, as used in the manuscript.
- `run_densevar_*.py`: additional continuous-score VAR experiments.
- `run_pcmciplus_causaldynamics_simple.py`: optional PCMCI+ baseline runner.
- `cd_*_runner_common*.py`: NetCDF, cohort selection, and scoring utilities.
- `plots/`: graph visualization scripts (standalone; optional dependencies).
- `docs/`: detailed original command references for each baseline and tier.
- `data/`, `results/`: only README placeholders; generated content is ignored.

## Reproduction notes

- CausalDynamics adjacency and prediction arrays use **row=target, column=source**.
- The estimator's practical backward stopping rule uses a zero threshold, unless
  overridden with `--thresh`.
- The default TECD scripts can catch trajectory-level exceptions and substitute
  zero predictions. Inspect `failed_trajectories` in each generated metrics file
  rather than treating an unsuccessful trajectory as an ordinary result.
- This repository includes all supplied Source/Simple and Climate runners, but
  **not** the underlying benchmark data, archived output arrays, or the separate
  saved L=3 GHM result bundle. It has not been numerically revalidated against
  every published table.
- No software license has been assigned here. Select one with the coauthors, and
  verify the provenance/licensing of copied components before publishing.
