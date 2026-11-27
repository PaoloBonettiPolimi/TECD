#!/usr/bin/env python3
"""Apply the observed-mean-flow post-filter to a completed CausalRivers TECD run.

This wraps the same rule as the original exploratory metrics_TEFS_post.py:
mask[target, source] = (source_mean_flow <= target_mean_flow).
The code uses the benchmark's own data loader, preprocessing and scoring.
"""
from __future__ import annotations
import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf


def build_flow_mask(sample: pd.DataFrame) -> np.ndarray:
    """Return an admissibility mask with rows=targets and columns=sources."""
    cols = list(sample.columns)
    means = {c: float(np.nanmean(sample[c].values)) for c in cols}
    mask = np.zeros((len(cols), len(cols)), dtype=float)
    for target_idx, target_name in enumerate(cols):
        for source_idx, source_name in enumerate(cols):
            if source_idx != target_idx and means[source_name] <= means[target_name]:
                mask[target_idx, source_idx] = 1.0
    return mask


def mask_predictions(predictions: list, samples: list) -> list:
    if len(predictions) != len(samples):
        raise ValueError('Number of prediction matrices and samples differ')
    outputs = []
    for predicted, sample in zip(predictions, samples):
        masked = np.asarray(predicted, dtype=float) * build_flow_mask(sample)
        masked = np.nan_to_num(masked, nan=0.0, posinf=0.0, neginf=0.0)
        np.fill_diagonal(masked, 0.0)
        outputs.append(masked)
    return outputs


def resolve_input_path(path_string: str, benchmark_root: Path, override: str | None = None) -> Path:
    if override:
        return Path(override).expanduser().resolve()
    path = Path(path_string).expanduser()
    if path.is_file():
        return path.resolve()
    if not path.is_absolute():
        candidate = benchmark_root / path
        if candidate.is_file():
            return candidate.resolve()
    # Old run_meta.json may embed a machine-specific absolute path.
    for anchor in ('datasets', 'product'):
        if anchor in path.parts:
            candidate = benchmark_root / Path(*path.parts[path.parts.index(anchor):])
            if candidate.is_file():
                return candidate.resolve()
    raise FileNotFoundError(f'Cannot find {path_string!r}; supply an explicit --label-path or --data-path')


def main() -> None:
    parser = argparse.ArgumentParser(description='Score TECD-post for an existing CausalRivers run')
    parser.add_argument('--run-dir', required=True, help='Saved TECD run containing preds.p and run_meta.json')
    parser.add_argument('--benchmark-root', required=True, help='Local clone of the original CausalRivers repository')
    parser.add_argument('--label-path', help='Override benchmark labels (graph samples)')
    parser.add_argument('--data-path', help='Override river time-series CSV')
    parser.add_argument('--output-dir', help='Default: <run-dir>/posthoc')
    args = parser.parse_args()
    run_dir = Path(args.run_dir).expanduser().resolve()
    benchmark_root = Path(args.benchmark_root).expanduser().resolve()
    sys.path.insert(0, str(benchmark_root))
    from tools.tools import load_joint_samples, standard_preprocessing
    from tools.scoring_tools import score

    meta_file = run_dir / 'run_meta.json'
    pred_file = run_dir / 'preds.p'
    if not meta_file.is_file() or not pred_file.is_file():
        raise FileNotFoundError('Expected run_meta.json and preds.p in --run-dir')
    meta = json.loads(meta_file.read_text())
    loader = meta.get('loader', {})
    if loader.get('normalize', False):
        raise ValueError('Mean discharge constraint requires unnormalized flow data')
    label_path = resolve_input_path(meta['label_path'], benchmark_root, args.label_path)
    data_path = resolve_input_path(meta['data_path'], benchmark_root, args.data_path)
    cfg = OmegaConf.create({
        'label_path': str(label_path), 'data_path': str(data_path),
        'restrict_to': -1, 'dt_preprocess': True, 'remove_diagonal': True,
        'data_preprocess': {
            'resolution': str(loader.get('resolution', '6h')),
            'interpolate': loader.get('interpolate', True),
            'normalize': loader.get('normalize', False),
            'subsample': loader.get('subsample', 1),
            'subset_year': False, 'subset_month': False,
            'remove_trailing_nans_early': False,
        }
    })
    samples, labels = load_joint_samples(cfg, preprocessing=standard_preprocessing)
    with pred_file.open('rb') as stream:
        predictions = pickle.load(stream)
    if isinstance(predictions, dict) and 'preds' in predictions:
        predictions = predictions['preds']
    # The original scorer aligned the first n available predictions/labels/samples.
    n = min(len(predictions), len(samples), len(labels))
    if n != len(samples) or n != len(predictions) or n != len(labels):
        print(f'Warning: evaluating the first {n} matched samples only', file=sys.stderr)
    masked_predictions = mask_predictions(predictions[:n], samples[:n])
    metrics = score(masked_predictions, labels[:n], remove_autoregressive=True, name='TECD-post')
    output = Path(args.output_dir).expanduser().resolve() if args.output_dir else run_dir / 'posthoc'
    output.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(output/'scoring_post.csv')
    with (output/'preds_post.p').open('wb') as stream:
        pickle.dump(masked_predictions, stream)
    (output/'post_meta.json').write_text(json.dumps({
        'input_run': str(run_dir), 'label_path': str(label_path),
        'data_path': str(data_path), 'n_evaluated': n,
        'rule': 'mean(source)<=mean(target)', 'normalized': False,
    }, indent=2)+'\n')
    print(metrics)
    print('Saved:', output)


if __name__ == '__main__':
    main()
