# TECD — CausalRivers experiments

Code used to evaluate **Transfer Entropy Causal Discovery (TECD)** on the [CausalRivers](https://github.com/CausalRivers/causalrivers) benchmark. This directory is meant to live at `experiments/causalrivers/` inside the main TECD repository.

This folder contains our TECD-specific experiment code; it is **not** a fork or re-release of the official CausalRivers repository. Benchmark data, graph samples, upstream scoring utilities and saved experiment outputs are not redistributed. The release uses the official benchmark's `tools.tools` and `tools.scoring_tools` at runtime.

## Contents

| Path | Purpose |
| --- | --- |
| `runners/run_tecd.py` | Six TECD variants; parameter-grid runs and benchmark scoring |
| `runners/run_tecd_pre.py` | Six variants with the admissible-source constraint applied **before** selection |
| `runners/score_tecd_post.py` | Applies the same admissibility rule **after** an unconstrained run and evaluates it |
| `tefs_local/` | Local conditional-information estimation, selection, and scoring implementation |
| `tests/` | Lightweight checks for the post-processing and runner interfaces |
| `data/` and `results/` | Instructions and ignored locations for external inputs and generated outputs |

**The seven original benchmark runner versions were narrowed to the two scripts used for the final-support-score comparison, with the post-processing rule made portable.** Older experimental runners, warm-start variants, notebooks, figures and all archived output CSV, JSON, pickle, and ZIP files are intentionally excluded.

## Prerequisites

1. Obtain the [official CausalRivers benchmark](https://github.com/CausalRivers/causalrivers) and prepare its environment and datasets according to its own README. In particular, generate or download the four benchmark graph-sample sets `close_3`, `close_5`, `random_3` and `random_5`, together with the raw discharge time series (commonly `product/rivers_ts_east_germany.csv`).
2. Install these TECD-specific Python dependencies in that environment:

   ```bash
   python -m pip install -r /path/to/TECD/experiments/causalrivers/requirements.txt
   ```

3. Make both the original benchmark checkout and this TECD experiment folder importable:

   ```bash
   export CAUSALRIVERS_ROOT=/absolute/path/to/causalrivers
   export TECD_RIVERS=/absolute/path/to/TECD/experiments/causalrivers
   export PYTHONPATH="$CAUSALRIVERS_ROOT:$TECD_RIVERS:${PYTHONPATH:-}"
   ```

   `CausalRivers` supplies `tools.tools` and `tools.scoring_tools`; this folder supplies `tefs_local`. Keep the upstream checkout unmodified.

## Example: standard TECD

From any working directory, run:

```bash
python "$TECD_RIVERS/runners/run_tecd.py" \
    --label-path "$CAUSALRIVERS_ROOT/datasets/close_3/east.p" \
    --data-path "$CAUSALRIVERS_ROOT/product/rivers_ts_east_germany.csv" \
    --save-path "$TECD_RIVERS/results/standard" \
    --dataset-name close_3 \
    --pipelines group hier mixed group_hier group_mixed group_hier_mixed \
    --max-lag 3 5 \
    --k 5 10 \
    --resolution 1h 3h 6h 12h \
    --direction backward --estimation-type TE_knn \
    --normalize false --n-jobs 1 --sample-jobs 1
```

The CLI grids over the supplied lags, neighbors, resolutions and pipeline names. Larger grids can require substantial CPU time. For quick verification, reduce the command to one pipeline, one lag, one resolution and one graph sample.

### TECD-pre: restrict candidate source directions

```bash
python "$TECD_RIVERS/runners/run_tecd_pre.py" \
    --label-path "$CAUSALRIVERS_ROOT/datasets/random_5/east.p" \
    --data-path "$CAUSALRIVERS_ROOT/product/rivers_ts_east_germany.csv" \
    --save-path "$TECD_RIVERS/results/pre" \
    --dataset-name random_5 --pipelines group \
    --max-lag 3 --k 5 --resolution 6h \
    --normalize false --sample-jobs 1 --n-jobs 1
```

For each target, TECD-pre allows only source processes with **mean observed discharge less than or equal to the target mean**, computed on the preprocessed time series. It is a hydrological heuristic derived from observations; it does not use the reference graph to filter candidate edges. Do not normalize discharge before computing the filter.

### TECD-post: filter after discovery

First run ordinary TECD, keeping its dated results folder with `run_meta.json` and `preds.p`. Then use:

```bash
python "$TECD_RIVERS/runners/score_tecd_post.py" \
    --benchmark-root "$CAUSALRIVERS_ROOT" \
    --run-dir "$TECD_RIVERS/results/standard/<run-folder>" \
    --output-dir "$TECD_RIVERS/results/post/<run-folder>"
```

TECD-post uses the **same mean-discharge rule**, but zeros disallowed source–target score entries only after discovery. It loads the benchmark time series using the configuration stored in the original `run_meta.json`, applies the mask in **rows = targets, columns = sources** convention, and recomputes the off-diagonal benchmark scores. Provide `--label-path` and `--data-path` if the stored run metadata points to old machine-specific paths.

## Experimental setup

The paper considers four graph-sampling settings: `close-3`, `close-5`, `random-3`, and `random-5`. The archived experiment metadata covers all six TECD discovery combinations. Core grid dimensions include $L\in\{1,3,5\}$ (where available), nearest-neighbor settings $k\in\{5,10,20,\lfloor\sqrt{T}floor\}$ and coarsened sampling resolutions of 1, 3, 6 and 12 hours. The code's `--k -1` option implements the square-root rule; inspect the original metadata for the precise selected parameters of each table entry.

The scripts set `remove_diagonal=True` when computing benchmark metrics, i.e., the evaluation focuses on **cross-process links**. The score from the final selected lag support is recomputed as a conditional-information contribution for each retained source and then aggregated to one directed source–target entry.

The reported paper tables use separately optimized metric values in some comparisons. Consequently, the best AUROC and best AUPRC for a method/setting may correspond to different runs. Saved results are not included here; the repository provides the machinery to regenerate them.

### Baselines

The original benchmark includes its own VAR, reverse-physical (RP), and PCMCI reference implementations/configurations. For baseline installation and comparison, use the upstream [CausalRivers experiments repository](https://github.com/CausalRivers/experiments). No third-party benchmark sources are copied into this TECD release.

## Validation and scope

`python -m compileall runners tefs_local` checks syntax. The supplied unit test checks that the post-processing mask implements the intended directed mean-flow rule. Reproducing full reported numerical results requires the original benchmark data and can be computationally expensive.

The original archive also contains older runner versions, the upstream CausalRivers package, bulk outputs, and exploratory notebooks. This release intentionally retains the final scripts rather than presenting the working archive as a clean research artifact. It does not introduce new numerical results or change the algorithms used to generate the existing evaluations.

## Attribution and licensing

This release depends on the external CausalRivers benchmark and cites its original authors; use and data licenses are governed by that upstream project. Choose and add a license for the TECD-authored files after confirming rights and third-party provenance of the local estimator implementation. No license is asserted by this automatically prepared package.
