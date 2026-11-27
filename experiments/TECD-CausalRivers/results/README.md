# Generated evaluation outputs

The runner creates a dated subfolder for each method and parameter setting, containing `run_meta.json`, `preds.p`, `scoring.csv`, and optionally `supports.json`, plus an aggregate summary CSV. These files are intentionally not committed; regenerate them with the commands in the parent README.

For TECD-post, pass an unconstrained TECD run folder (not an aggregate summary) to `runners/score_tecd_post.py`.
