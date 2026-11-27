# Generated outputs

This directory is intentionally empty in Git. The runner commands in the top-level
README create scores, cohort manifests, method metadata, and `.npy` prediction
matrices. These outputs are reproducible artifacts and are excluded from the code
release. When citing exact numerical results from the paper, also record the
corresponding runner command, method metadata, code commit, and benchmark release.

A valid CausalDynamics method run writes `metrics_per_system.csv`,
`metrics_summary_macro_over_systems.csv`, and `method_meta.json`. For TECD,
**inspect `failed_trajectories` in the metrics**: the runners can assign zero
predictions if an estimator call fails for an individual trajectory.
