"""Repeat the paired HTRU damping experiment with training-fitted four-component PCA.

Uses the original HTRU split and shared training/persistence APIs. No validation
or test features are used to fit preprocessing. Completed runs skip, interrupted
runs resume, and resume_source_directory supports a separate continuation.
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
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import yaml

pilot = importlib.import_module('experiments.06_pilot_noise_investigation')
DEFAULT_CONFIGS = [ROOT / f'configs/experiments/06_pca_htru_subset_{i}.yaml' for i in range(1, 5)]


def print_remaining_time(configurations):
    """Estimate uncompleted work from persisted epoch timings, excluding sleep spikes.

    Estimates cover all configs on this invocation, not other devices. Channel/
    depth-specific costs are used when available; unknown costs stay explicit.
    """
    rates, overheads, remaining = {}, {}, []
    completed = 0
    for cfg in configurations:
        output = pilot.resolve(cfg['experiment']['output_directory'])
        for depth in cfg['model']['depths']:
            for seed in cfg['model']['seeds']:
                for condition in cfg['noise']['conditions']:
                    folder = output / f'depth_{depth}' / f'seed_{seed}' / pilot.condition_id(condition)
                    record = json.loads((folder / 'completed.json').read_text()) if (folder / 'completed.json').exists() else None
                    history = None
                    done = 0
                    if (folder / 'training_history.json').exists():
                        history = json.loads((folder / 'training_history.json').read_text())
                        done = max(history['train_epoch'])
                    elif (folder / 'checkpoint.pkl').exists():
                        checkpoint = pilot.load_checkpoint(folder / 'checkpoint.pkl')
                        history, done = checkpoint['history'], checkpoint['completed_epoch']
                    key = (depth, condition['type'])
                    if history:
                        seconds = np.asarray(history['epoch_time_seconds'], dtype=float)
                        seconds = seconds[np.isfinite(seconds) & (seconds > 0)]
                        if len(seconds):
                            typical = np.median(seconds)
                            normal = seconds[seconds <= max(60.0, 10 * typical)]
                            rates.setdefault(key, []).extend(normal.tolist())
                    if record:
                        overheads.setdefault(key, []).append(record['post_training_monitoring_seconds'] + record['final_evaluation_seconds'])
                    if record and record['epochs_completed'] == cfg['training']['epochs']:
                        completed += 1
                    else:
                        remaining.append((key, max(0, cfg['training']['epochs'] - done)))
    estimate, unknown = 0.0, 0
    for key, epochs in remaining:
        samples = rates.get(key, [])
        extras = overheads.get(key, [])
        if not samples:
            samples = [s for k, values in rates.items() if k[1] == key[1] for s in values]
            extras = [s for k, values in overheads.items() if k[1] == key[1] for s in values]
        if not samples:
            unknown += 1
            continue
        estimate += epochs * float(np.mean(samples)) + (float(np.mean(extras)) if extras else 0)
    if not remaining:
        print(f'Progress: {completed} models completed; no training remaining.', flush=True)
    elif unknown:
        print(f'Progress: {completed} complete, {len(remaining)} remaining. Known-cost estimate: {estimate / 3600:.1f} h + {unknown} models awaiting channel timing.', flush=True)
    else:
        print(f'Progress: {completed} complete, {len(remaining)} remaining. Rough time remaining on THIS device: {estimate / 3600:.1f} h (sleep spikes excluded; updates after each model).', flush=True)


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
    parser.add_argument('config_path', nargs='?', type=Path, help='Optional single config path.')
    parser.add_argument('--config', type=Path, help='Run only this config; omitted means all four partition configs.')
    parser.add_argument('--prepare-only', action='store_true', help='Validate/save preprocessing without training.')
    args = parser.parse_args()
    if args.config and args.config_path:
        parser.error('Use either a positional config path or --config, not both.')
    chosen = args.config or args.config_path
    paths = [pilot.resolve(chosen)] if chosen else DEFAULT_CONFIGS
    configurations = []
    for path in paths:
        with path.open(encoding='utf-8-sig') as handle:
            cfg = pilot.validate_config(yaml.safe_load(handle))
        if any(k in cfg['data'] for k in ('training_subset_seed', 'fixed_split_source_directory',
                                         'training_class_counts', 'exclude_reference_training')):
            raise ValueError('Remove obsolete fixed-holdout subset fields; these configs use complete split seeds.')
        configurations.append(cfg)
    outputs = [pilot.resolve(c['experiment']['output_directory']).resolve() for c in configurations]
    if len(set(outputs)) != len(outputs):
        raise ValueError('Each config must have a separate output directory.')
    for path, cfg in zip(paths, configurations):
        print(f'Config: {path}; split seed: {cfg["data"]["split_seed"]}', flush=True)
        run_configuration(cfg, args.prepare_only, configurations)
    if not args.prepare_only:
        print('\nALL REQUESTED SIMULATIONS COMPLETE. USB collection: copy each ENTIRE folder below.', flush=True)
        for output in outputs:
            print(f'\nSource folder: {output}\nLaptop destination: {output.relative_to(ROOT) if output.is_relative_to(ROOT) else output}\nKeep experiment_manifest.json, fixed_split.npz, ALL depth_* folders and CSV tables together.', flush=True)


def run_configuration(cfg, prepare_only, configurations):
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
    }, prepare_only=prepare_only,
       progress_callback=lambda: print_remaining_time(configurations))


if __name__ == '__main__':
    main()
