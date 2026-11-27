# TECD — Synthetic Causal Discovery Experiments

Reproducibility package for the controlled synthetic experiments (S1–S12) described in **Transfer Entropy Causal Discovery: Grouped, Hierarchical, and Mixed Discovery in Multivariate Time Series**.

The repository contains the original simulation and evaluation logic, the local transfer-entropy feature-selection implementation used by the experiments, and the per-run CSV results. Synthetic data are generated deterministically from the specified random seeds; the raw simulated time series do not need to be distributed separately.

## Contents

- `run_ten_synthetic_experiments.py`: S1–S10, the six TECD discovery pipelines.
- `run_ten_synthetic_experiments_S11_S12.py`: S11 and S12 composite stress tests, the same six pipelines.
- `run_synthetic_experiments_with_var.py`: VAR baseline for S1–S12.
- `run_synthetic_experiments_with_pcmci.py`: PCMCI baseline for S1–S12.
- `tefs_local/`: local implementation of the transfer-entropy estimator and the grouped, hierarchical, and mixed backward selectors.
- `results/reported/`: reported detailed CSVs and case/family/overall summaries.
- `results/exploratory/`: incomplete PCMCI-KNN output and three legacy summary tables lacking a matching detailed input CSV (excluded from main comparisons).

The six pipeline IDs correspond to TECD-G (`group`), TECD-H (`hier`), TECD-GH (`hier_group`), TECD-M (`mixed`), TECD-GM (`mixed_group`), and TECD-GHM (`mixed_group_hier`).

## Installation

Python 3.10+ is recommended; the code uses NumPy, SciPy, pandas and the packages listed in `requirements.txt`.

```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
```

For VAR and PCMCI baselines, additionally install:

```bash
python -m pip install -r requirements-baselines.txt
```

The included outputs were produced separately from this prepared release. Exact historical dependency versions are not encoded in the source archive; runtime and small numerical differences can occur across platforms or versions.

## Regenerating results

All commands are run from the repository root. Output paths are intentionally different from the original published CSVs, keeping `results/reported/` intact. The seed list is `0 1 2 3 4`.

**Main experiments S1–S10, k=5**

```bash
python run_ten_synthetic_experiments.py \
  --cases S1 S2 S3 S4 S5 S6 S7 S8 S9 S10 \
  --seeds 0 1 2 3 4 --selection-rule both --k 5 \
  --output-csv results/reproduced/synthetic_results_k5.csv
```

Repeat with `--k 10` and the corresponding `synthetic_results_k10.csv` output. Use `--k -1` and `synthetic_results_k_sqrt.csv` for the adaptive neighborhood setting; internally `-1` resolves to `floor(sqrt(T_used))`.

**Composite scenarios S11–S12**

```bash
python run_ten_synthetic_experiments_S11_S12.py \
  --cases S11 S12 --seeds 0 1 2 3 4 \
  --selection-rule both --k 5 \
  --output-csv results/reproduced/synthetic_results_S11_S12_k5.csv
```

Repeat with `--k 10` and `--k -1` to reproduce the other composite settings. The `k=-1` source filename is `synthetic_results_S11_S12.csv`.

**VAR baseline**

```bash
python run_synthetic_experiments_with_var.py \
  --pipelines var --cases S1 S2 S3 S4 S5 S6 S7 S8 S9 S10 S11 S12 \
  --seeds 0 1 2 3 4 --selection-rule threshold \
  --var-alpha 0.05 --var-fdr-method none \
  --output-csv results/reproduced/synthetic_results_with_var.csv
```

**PCMCI baseline (linear conditional-independence test)**

```bash
python run_synthetic_experiments_with_pcmci.py \
  --pipelines pcmci_parcorr --cases S1 S2 S3 S4 S5 S6 S7 S8 S9 S10 S11 S12 \
  --seeds 0 1 2 3 4 --selection-rule early_stop \
  --pcmci-alpha 0.05 --pcmci-fdr-method none \
  --output-csv results/reproduced/synthetic_with_pcmci.csv
```

Each runner writes the detailed CSV and up to three aggregated summaries with the same filename stem and suffixes `_case_summary.csv`, `_family_summary.csv`, and `_overall_summary.csv`.

**Computational note:** the full runs can be expensive, particularly mixed or high-dimensional lag selection. Start with a single scenario, one seed and one pipeline to confirm your environment.

## Benchmark conventions

- Each scenario uses the known direct source and lag-specific parent sets defined in its generator. Targets are evaluated against **cross-process** parents; self-history is used for conditioning but is not counted as a true source parent.
- Both oracle-cardinality selection (`oracle_n`) and practical early stopping (`early_stop`) are reported for TECD. Oracle-cardinality selection uses the known synthetic parent cardinality and is an evaluation reference, not a deployable unsupervised rule.
- Candidate lags are case-dependent (typically 1–5, extending to 1–8 where specified); autoregressive target history uses lag one.
- Summary files compute arithmetic averages by scenario or method group. Per-run `runtime_sec` is environment dependent.
- Nearest-neighbor settings are indicated by filenames rather than stored as a separate column in the original detailed CSVs. Original detailed TECD CSVs also omit an explicit seed column; rows were emitted in nested seed/case/pipeline/selection-rule order. The associated filenames and run commands above are the reproducibility convention.
- Detailed CSVs include both process-level (`var_*`) and lag-atom (`lag_*`) recovery metrics; grouped selection does not produce a lag-specific support.

## Results inventory

The complete core results consist of six TECD result matrices (three k settings for S1–S10; three for S11–S12), a VAR baseline, and a PCMCI-ParCorr baseline. Case/family/overall summaries are included so the published aggregate results can be inspected without rerunning the methods. A partial PCMCI-CMIknn exploratory run and three older, unpaired summary tables are separated under `results/exploratory/`; neither should be used as a full-suite comparison.

## Code and data provenance

All synthetic datasets can be regenerated from the simulation procedures and random seeds in the runners. The experiments draw on the local `tefs_local` implementation, adapted from the previously developed TEFS methodology. When releasing the full paper repository, also provide citations and dataset acquisition information for the external CausalDynamics, CauseMe, and CausalRivers benchmarks in their corresponding folders.

**Before public release:** select a repository license with the coauthors and verify that it covers the included `tefs_local` code. No license has been added automatically.
