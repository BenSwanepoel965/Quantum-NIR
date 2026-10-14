"""Four-qubit binary Iris exploration using shared preprocessing and pilot APIs.

Versicolor=0/-1, virginica=1/+1. StandardScaler is fitted on training only;
scaled features are clipped to [-3, 3] and mapped to [-pi, pi], as in HTRU2.
No download or HTRU2 data is required. Completed runs skip; partial runs resume.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
from sklearn.datasets import load_iris
import yaml

from src.data.preprocessing import preprocess_dataset
from src.utils.metadata import collect_environment_metadata

# Share circuit training, saved-score monitoring, paired evaluation and persistence.
pilot = importlib.import_module('experiments.06_pilot_noise_investigation')


def prepare_iris_data(cfg):
    """Extract and stratify the two selected species with training-fitted scaling."""
    if (cfg.get('dataset'), cfg.get('negative_class'), cfg.get('positive_class')) != (
            'iris', 'versicolor', 'virginica'):
        raise ValueError('Use iris with versicolor negative and virginica positive.')
    iris = load_iris()
    keep = np.isin(iris.target, [1, 2])
    x = np.asarray(iris.data[keep], dtype=float)
    y = (iris.target[keep] == 2).astype(int)
    original_indices = np.flatnonzero(keep)
    sizes = [cfg[key] for key in ('train_size', 'validation_size', 'test_size')]
    for key, size in zip(('train_size', 'validation_size', 'test_size'), sizes):
        pilot.positive_int(size, f'data.{key}', 2)
    if sum(sizes) != len(y):
        raise ValueError('Iris binary split sizes must sum to 100.')
    if any(size % 2 for size in sizes):
        raise ValueError('Use even split sizes to preserve exactly balanced classes.')
    processed = preprocess_dataset(x, y, {
        'split': {'train_size': sizes[0] / len(y), 'val_size': sizes[1] / len(y),
                  'test_size': sizes[2] / len(y), 'split_seed': cfg['split_seed'], 'stratify': True},
        'preprocessing': {'scaler': 'standard', 'angle_encoding': False},
    })
    clip = cfg['angle_clip']
    if isinstance(clip, bool) or not isinstance(clip, (int, float)) or not np.isfinite(clip) or clip <= 0:
        raise ValueError('angle_clip must be positive and finite.')
    data = {'scaler_mean': processed['scaler'].mean_, 'scaler_scale': processed['scaler'].scale_,
            'angle_clip': np.asarray(clip), 'binary_original_indices': original_indices,
            'raw_binary_features': x, 'raw_binary_targets': y}
    for name, short in (('train', 'train'), ('validation', 'val'), ('test', 'test')):
        data[f'x_{name}'] = np.clip(processed[f'X_{short}'], -clip, clip) * np.pi / clip
        data[f'y_{name}'] = processed[f'y_{short}']
        # Original sklearn Iris row indices (not reindexed binary-subset positions).
        data[f'{name}_indices'] = original_indices[processed[f'{short}_indices']]
        if len(data[f'y_{name}']) != cfg[f'{name}_size'] or len(np.unique(data[f'y_{name}'])) != 2:
            raise ValueError(f'Invalid stratified {name} split.')
    data_fingerprint = hashlib.sha256(x.tobytes() + y.tobytes() + original_indices.tobytes()).hexdigest()
    return data, data_fingerprint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/experiments/06_iris_exploration.yaml')
    parser.add_argument('--prepare-only', action='store_true', help='Save/validate the split without training.')
    args = parser.parse_args()
    with args.config.open(encoding='utf-8') as handle:
        cfg = pilot.validate_config(yaml.safe_load(handle))
    if cfg['model']['n_qubits'] != 4:
        raise ValueError('Binary Iris angle encoding uses exactly four qubits.')
    if not 0 <= cfg['model']['output_wire'] < 4:
        raise ValueError('output_wire must be between 0 and 3.')
    data, data_fingerprint = prepare_iris_data(cfg['data'])
    pilot.run_prepared_experiment(cfg, data, data_fingerprint, {
        'name': 'iris', 'source': 'sklearn.datasets.load_iris',
        'label_mapping': {'versicolor': 0, 'virginica': 1},
        'training_labels': {'versicolor': -1, 'virginica': 1},
        'feature_names': load_iris().feature_names,
        'preprocessing': 'Training-fitted StandardScaler; clip +/-angle_clip; multiply by pi/angle_clip',
    }, prepare_only=args.prepare_only)


if __name__ == '__main__':
    main()
