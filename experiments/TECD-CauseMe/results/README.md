# Reproducing generated CauseMe outputs

Keep generated score matrices, manifests, experiment-specific submissions, and compressed archives here. Scripts create these directories automatically from the command-line `--out` argument. Git excludes everything in this folder except this explanation.

- `val_matrix/` : directed link scores, from source rows to target columns
- `lag_matrix/` : representative source-to-target delay indices
- `p_matrix/` : optional values; in some TECD variants these are explicitly dummy placeholders, **not** significance probabilities
- `manifest.csv`, `method_meta.json`: generation details for a given setting
- `<setting>.zip`: the corresponding submission package

Submit a generated package to CauseMe for AUROC and AUPRC metrics. This repository does not bundle previously generated score arrays, benchmark ground truth, or leaderboard screenshots.
