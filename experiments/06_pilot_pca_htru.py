"""Repeat the paired HTRU damping experiment with training-fitted four-component PCA.

Uses the original HTRU split and shared training/persistence APIs. No validation
or test features are used to fit preprocessing. Completed runs skip, interrupted
runs resume, and resume_source_directory supports a separate continuation.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import yaml

pilot = importlib.import_module('experiments.06_pilot_noise_investigation')


def prepare_pca_htru_data(cfg):
    """Reuse the original sample selection, then fit the new representation on train."""
    components = cfg['pca_components']
    pilot.positive_int(components, 'data.pca_components', 2)
    if components != 4:
        raise ValueError('This experiment uses exactly four PCA components/qubits.')
    # The existing function owns CSV validation and deterministic stratified indices.
    split = pilot.prepare_split(cfg)
    source = pilot.resolve(cfg['path'])
    frame = pilot.pd.read_csv(source, header=None)
    label_column = int(cfg['label_column']) % frame.shape[1]
    raw = frame.drop(columns=frame.columns[label_column]).to_numpy(dtype=float)
    if raw.shape[1] != 8:
        raise ValueError('Expected the eight original HTRU2 features.')
    train_indices = split['train_indices']
    scaler = StandardScaler().fit(raw[train_indices])
    pca = PCA(n_components=components, svd_solver='full', whiten=False)
    train_components = pca.fit_transform(scaler.transform(raw[train_indices]))
    # Component variances differ; standardise them before using the established
    # clipped z-score angle encoding. This fitted scaler is explicitly persisted.
    component_scaler = StandardScaler().fit(train_components)
    data = {
        'scaler_mean': scaler.mean_, 'scaler_scale': scaler.scale_,
        'pca_mean': pca.mean_, 'pca_components': pca.components_,
        'pca_explained_variance': pca.explained_variance_,
        'pca_explained_variance_ratio': pca.explained_variance_ratio_,
        'component_scaler_mean': component_scaler.mean_,
        'component_scaler_scale': component_scaler.scale_,
        'angle_clip': np.asarray(cfg['angle_clip']),
    }
    for name in ('train', 'validation', 'test'):
        indices = split[f'{name}_indices']
        projected = pca.transform(scaler.transform(raw[indices]))
        zscores = component_scaler.transform(projected)
        data[f'x_{name}'] = np.clip(zscores, -cfg['angle_clip'], cfg['angle_clip']) * np.pi / cfg['angle_clip']
        data[f'y_{name}'] = split[f'y_{name}']
        data[f'{name}_indices'] = indices
        data[f'raw_{name}'] = raw[indices]
        data[f'component_zscores_{name}'] = zscores
    return data, hashlib.sha256(source.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/experiments/06_pilot_pca_htru.yaml')
    parser.add_argument('--prepare-only', action='store_true', help='Validate/save preprocessing without training.')
    args = parser.parse_args()
    with args.config.open(encoding='utf-8') as handle:
        cfg = pilot.validate_config(yaml.safe_load(handle))
    if cfg['model']['n_qubits'] != 4 or not 0 <= cfg['model']['output_wire'] < 4:
        raise ValueError('Use four qubits and output_wire between 0 and 3.')
    data, fingerprint = prepare_pca_htru_data(cfg['data'])
    print(f"Four-component training variance retained: {data['pca_explained_variance_ratio'].sum():.2%}", flush=True)
    pilot.run_prepared_experiment(cfg, data, fingerprint, {
        'name': 'htru2_pca', 'source': cfg['data']['path'],
        'label_mapping': {'non_pulsar': 0, 'pulsar': 1},
        'training_labels': {'non_pulsar': -1, 'pulsar': 1},
        'preprocessing': 'Train-fit feature StandardScaler -> PCA(4, full, no whitening) -> train-fit component StandardScaler -> clip +/-angle_clip -> pi/angle_clip',
        'pca_components': 4,
    }, prepare_only=args.prepare_only)


if __name__ == '__main__':
    main()
