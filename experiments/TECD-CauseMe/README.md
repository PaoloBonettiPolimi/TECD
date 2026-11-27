# TECD — CauseMe experiments

Code for the CauseMe experiments accompanying *Transfer Entropy Causal Discovery: Grouped, Hierarchical, and Mixed Discovery in Multivariate Time Series*.

The repository includes the TECD grouped/hierarchical/mixed implementations, scripts to create CauseMe-compatible edge-score submissions, correlation and bivariate-transfer-entropy references, linear VAR and correlation baselines, and TECD–correlation hybrid ranking variants. Benchmark realizations and generated result matrices are intentionally **not** distributed in this repository.

## Layout

```text
.
├── README.md
├── requirements.txt
├── requirements-baselines.txt
├── tefs_local/                    # TECD/TEFS selection and estimation code
├── run_tefs_causeme.py            # TECD score generation, standard runner
├── run_tefs_causeme_parallel_paired_lags.py
├── make_tefs_corr_hybrids_causeme.py
├── run_simple_scores_causeme.py   # Correlation and bivariate TE scores
├── tefs_selection_modes_causeme_runner.py  # Additional selection-mode sweeps
├── baselines/
│   ├── run_var_causeme.py
│   └── run_correlation_causeme.py
├── data/README.md                 # How to obtain benchmark realizations
└── results/README.md              # Description of generated outputs
```

## Setup

Python 3.10+ recommended (some scripts use `str | None` and `argparse.BooleanOptionalAction`). In a fresh environment:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
# For the linear VAR baseline:
python -m pip install -r requirements-baselines.txt
```

The source archive did not include a locked environment; these files specify the libraries imported by the code, not exact versions used for the published experiments.

## Data

Download the experiment realizations for the relevant CauseMe benchmark family from the official CauseMe website: https://causeme.uv.es/ . Keep the original downloaded ZIP files in `data/` or unpack them there. The scripts accept a CauseMe experiment ZIP or a directory containing its realization files; they read the time-series matrices, not the withheld causal ground-truth graphs.

The manuscript evaluates **FinalCLIM** (4 settings), **FinalCLIM2** (9 settings), **FinalWEATH** (2 settings), and **FinalWEATHnoise** (2 settings). See `data/README.md` for the dataset grid.

## Run TECD

Example with the downloaded `FinalCLIM2_N-10_T-250.zip`:

```bash
python run_tefs_causeme.py \
  --experiments-root data/FinalCLIM2_N-10_T-250.zip \
  --out results/tecd_finalclim2_n10_t250 \
  --pipelines group mixed group_mixed group_hier_mixed \
  --k 5 \
  --feature-lag-sets 1,2,3 \
  --auto-lag-sets 1 \
  --n-jobs 1
```

The example selects a *demonstration* configuration, not a claim that these were the hyperparameters of every leaderboard submission. To reproduce an exact submitted entry, use the same pipeline, lag set, neighborhood size, preprocessing flags, and ranking variant used for that entry.

For parallel processing of realizations and explicitly paired source/target lag grids:

```bash
python run_tefs_causeme_parallel_paired_lags.py \
  --experiments-root data/FinalCLIM2_N-10_T-250.zip \
  --out results/tecd_paired \
  --pipelines group_mixed group_hier_mixed mixed \
  --k 5 \
  --feature-lag-sets 1,2 1,2,3 \
  --auto-lag-sets 1 \
  --lag-grid-mode paired \
  --sample-jobs 2 --n-jobs 1
```

For usage and supported options, run each script with `--help`. The scripts build a separate output folder and submission ZIP per configuration.

## Correlation / transfer-entropy references

```bash
python run_simple_scores_causeme.py \
  --experiments-root data/FinalCLIM2_N-10_T-250.zip \
  --out results/simple_finalclim2 \
  --methods corr_lagged te_lagmax \
  --corr-lags 1:6 \
  --te-feature-lag-sets 1:6 --te-auto-lag-sets 1 \
  --k 5
```

Other baselines can be generated with:

```bash
python baselines/run_var_causeme.py \
  --experiments-root data/FinalCLIM2_N-10_T-250.zip \
  --out results/var_finalclim2 --maxlags 1 2 3 6

python baselines/run_correlation_causeme.py \
  --experiments-root data/FinalCLIM2_N-10_T-250.zip \
  --out results/correlation_finalclim2 --tau-max 6
```

## TECD–correlation ranking variants

First generate a TECD submission ZIP. Then use that ZIP as an input to the hybrid scorer:

```bash
python make_tefs_corr_hybrids_causeme.py \
  --experiments-root data/FinalCLIM2_N-10_T-250.zip \
  --tefs-zip PATH_TO_TECD_SUBMISSION.zip \
  --out results/hybrid_finalclim2 \
  --base-score corr_lagged --score-lags 1:6 \
  --make support_rank \
  --support-multipliers 0.0 0.01
```

The implemented `support_rank` score multiplies the correlation score by 1 for TECD-selected links and by a specified factor for non-selected links. The implemented `bonus` score multiplies the base score by `(1 + alpha * selected)`. These are **multiplicative scoring variants**; the separate additive `CTE + lambda * (I + R)` formula is not implemented in the archived runner and should not be attributed to its results.

## Generated files and evaluation

All runner outputs go under `results/` and are excluded from version control. Output packages contain `val_matrix` (directed confidence scores, **source row -> target column**), `lag_matrix` (representative delays), run manifests and metadata, and optionally `p_matrix` and support files. If requested, scripts may write a dummy all-one `p_matrix`; this is *not* a calibrated significance test.

AUROC/AUPRC benchmark scores are obtained from the CauseMe evaluation system after submitting the corresponding score packages. The benchmark labels are not embedded in this repository.

This repository is intended to be included in a larger TECD project, for example as `experiments/causeme/`. The source code is published without the development notebooks, cached arrays, prior submissions, or local leaderboard screenshots.

## Citation and license

Please cite the accompanying TECD manuscript and the original papers describing the evaluated CauseMe benchmark families. Add a `LICENSE` file once the code's release terms have been approved by the authors/institutions.
