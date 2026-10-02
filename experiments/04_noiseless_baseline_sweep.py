"""Fixed-data noiseless sweep; execute from any working directory.

All paths in YAML are repository-relative. Existing processed arrays must have
been created with 01_data_validation.py. No raw-data splits are regenerated.
Loss is MSE on signed targets; epoch k is the state after k updates. Gradient
and update histories at index k describe the update from state k to k+1.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pennylane as qml
from pennylane import numpy as pnp
from sklearn.model_selection import train_test_split
import yaml

from src.data.preprocessing import map_features_to_angles
from src.evaluation.classification import evaluate_binary_classifier, prepare_targets
from src.evaluation.generalisation import calc_gap, calc_margins, summarise_margins
from src.evaluation.trainability import (
    calculate_gradient_metrics, calc_weight_update_metrics,
    calculate_loss_progress_metrics, detect_convergence,
)
from src.models.quantum.ansatze import initialise_parameters, count_parameters
from src.models.quantum.vqc import create_vqc
from src.training.optimisation import create_optimiser
from src.training.persistence import (
    save_checkpoint, load_checkpoint, save_history, save_snapshot,
)
from src.utils.io import load_yaml_config, load_processed_dataset


def write_json(path, values):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(values, indent=2, default=lambda x: x.item()), encoding='utf-8')
    temporary.replace(path)


def fingerprint(arrays):
    digest = hashlib.sha256()
    for key, value in sorted(arrays.items()):
        array = np.ascontiguousarray(value)
        digest.update(f'{key}:{array.shape}:{array.dtype}'.encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def prepare_data(dataset, cfg):
    data = load_processed_dataset(dataset, ROOT)
    source_hash = fingerprint(data)
    for split in ('train', 'val', 'test'):
        data[f'y_{split}'] = prepare_targets(data[f'y_{split}'])
        X, y = data[f'X_{split}'], data[f'y_{split}']
        if X.ndim != 2 or len(X) != len(y) or not np.isfinite(X).all():
            raise ValueError(f'Invalid {dataset}/{split} processed arrays.')
    indices = np.arange(len(data['y_train']))
    size = int(cfg['train_size'])
    if not 1 < size <= len(indices):
        raise ValueError('train_size must be between 2 and the processed training size.')
    if size < len(indices):
        indices, _ = train_test_split(indices, train_size=size,
            stratify=data['y_train'], random_state=int(cfg['sampling_seed']))
    indices = np.sort(indices)
    data['X_train'] = data['X_train'][indices]
    data['y_train'] = data['y_train'][indices]
    angles = map_features_to_angles(data['X_train'], data['X_val'], data['X_test'],
                                   clip=cfg['angle_clip'])
    for split, X in zip(('train', 'val', 'test'), angles):
        data[f'X_{split}'] = X
    data['train_indices'] = indices
    return data, source_hash, fingerprint(data)


def run_one(data, metadata, cfg, run_dir):
    model_cfg, training, evaluation = cfg['model'], cfg['training'], cfg['evaluation']
    depth, seed = metadata['depth'], metadata['seed']
    n_qubits = data['X_train'].shape[1]
    epochs = int(training['epochs'])
    circuit = create_vqc(n_qubits,
        device=qml.device(model_cfg['device'], wires=n_qubits, shots=model_cfg['shots']),
        output_wire=model_cfg['output_wire'], diff_method=model_cfg['diff_method'])
    weights = pnp.array(initialise_parameters(depth, n_qubits, seed,
        model_cfg['initialisation_variance']), requires_grad=True)
    optimiser = create_optimiser(training['optimiser'], float(training['learning_rate']))
    X = pnp.array(data['X_train'], requires_grad=False)
    y = pnp.array(2 * data['y_train'] - 1, requires_grad=False)

    def objective(parameters):
        return pnp.mean((pnp.stack([circuit(parameters, x) for x in X]) - y) ** 2)

    checkpoint_path = run_dir / 'checkpoint.pkl'
    resumed = bool(cfg['experiment']['resume'] and checkpoint_path.exists())
    if resumed:
        checkpoint = load_checkpoint(checkpoint_path)
        weights = pnp.array(checkpoint['parameters'], requires_grad=True)
        optimiser = checkpoint['optimiser']
        history = checkpoint['history']
        completed = checkpoint['completed_epoch']
    else:
        completed = 0
        history = {key: [] for key in (
            'gradient_norm', 'gradient_rms', 'gradient_mean_absolute',
            'gradient_variance', 'update_norm', 'epoch_time_seconds')}
        history['loss'] = [float(objective(weights))]
    selected = {0, 1, epochs} | set(range(training['snapshot_every'], epochs + 1,
                                         training['snapshot_every']))
    prior_runtime = sum(history['epoch_time_seconds'])
    start = perf_counter()
    for state_epoch in range(completed, epochs):
        epoch_start = perf_counter()
        gradient = qml.grad(objective)(weights)
        gm = calculate_gradient_metrics(gradient)
        if state_epoch in selected:
            save_snapshot(run_dir, SimpleNamespace(epoch=state_epoch,
                loss=history['loss'][-1], weights=weights, gradients=gradient))
        updated = optimiser.step(objective, weights, grad_fn=lambda _: gradient)
        update = calc_weight_update_metrics(weights, updated)
        weights = pnp.array(updated, requires_grad=True)
        loss = float(objective(weights))
        if not np.isfinite(loss) or not np.isfinite(np.asarray(gradient)).all():
            raise FloatingPointError('Non-finite training loss or gradient.')
        for key, value in {'gradient_norm': gm.norm, 'gradient_rms': gm.rms,
            'gradient_mean_absolute': gm.mean_absolute, 'gradient_variance': gm.variance,
            'update_norm': update.norm,
            'epoch_time_seconds': perf_counter() - epoch_start}.items():
            history[key].append(value)
        history['loss'].append(loss)
        epoch = state_epoch + 1
        if epoch % training['checkpoint_every'] == 0 or epoch == epochs:
            save_history(run_dir, history)
            save_checkpoint(run_dir, weights, optimiser, epoch, history)
        if epoch % training['log_every'] == 0 or epoch == epochs:
            print(f'{metadata["dataset"]} L={depth} seed={seed} epoch={epoch}: loss={loss:.6f}', flush=True)
    final_gradient = qml.grad(objective)(weights)
    save_snapshot(run_dir, SimpleNamespace(epoch=epochs, loss=history['loss'][-1],
                                          weights=weights, gradients=final_gradient))
    runtime = prior_runtime + perf_counter() - start
    save_history(run_dir, history)
    np.save(run_dir / 'final_weights.npy', np.asarray(weights))
    for key, values in history.items():
        expected = epochs + 1 if key == 'loss' else epochs
        if len(values) != expected or not np.isfinite(values).all():
            raise ValueError(f'Invalid history: {key}')
    summary = {**metadata, 'status': 'completed', 'resumed_from_checkpoint': resumed,
        'n_qubits': n_qubits, 'parameter_count': count_parameters(depth, n_qubits),
        'epochs_completed': epochs, 'runtime_seconds': runtime,
        # Resumed total: saved epoch durations plus current-session wall time.
        'runtime_basis': 'saved_epoch_time_plus_session_wall' if resumed else 'training_wall',
        'mean_epoch_seconds': float(np.mean(history['epoch_time_seconds'])),
        'min_epoch_seconds': float(np.min(history['epoch_time_seconds'])),
        'max_epoch_seconds': float(np.max(history['epoch_time_seconds'])),
        'initial_gradient_norm': history['gradient_norm'][0],
        'initial_gradient_rms': history['gradient_rms'][0],
        'mean_gradient_norm': float(np.mean(history['gradient_norm'])),
        'mean_gradient_rms': float(np.mean(history['gradient_rms'])),
        **asdict(calculate_loss_progress_metrics(history['loss'])),
        **asdict(detect_convergence(history['loss'],
            tolerance=evaluation['convergence_tolerance'],
            patience=evaluation['convergence_patience']))}
    if weights.size != 2 * n_qubits * depth:
        raise ValueError('Parameter count must equal 2nL.')
    predictions, targets = {}, {}
    for split in ('train', 'val', 'test'):
        z = np.asarray([circuit(weights, x) for x in data[f'X_{split}']], dtype=float)
        targets[split] = data[f'y_{split}']
        predictions[split] = z
        metrics = evaluate_binary_classifier(z, targets[split], evaluation['decision_threshold'])
        margins = summarise_margins(calc_margins(2 * targets[split] - 1, z),
                                   evaluation['boundary_tolerance'])
        summary.update({f'{split}_{key}': value for key, value in metrics.items()})
        summary.update({f'{split}_margin_{key}': value for key, value in margins.items()})
        summary[f'{split}_size'] = len(z)
    for metric in evaluation['gap_metrics']:
        summary[f'generalisation_gap_{metric}'] = calc_gap(summary[f'train_{metric}'],
                                                         summary[f'test_{metric}'])
    np.savez_compressed(run_dir / 'predictions.npz', **predictions)
    np.savez_compressed(run_dir / 'targets.npz', **targets)
    np.save(run_dir / 'train_indices.npy', data['train_indices'])
    # Reload artifacts before declaring completion.
    for filename in ('history.npz', 'predictions.npz', 'targets.npz'):
        with np.load(run_dir / filename) as saved:
            for key in saved.files:
                if not np.isfinite(saved[key]).all():
                    raise ValueError(f'Non-finite saved artifact: {filename}/{key}')
    write_json(run_dir / 'summary.json', summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path,
                        default=ROOT / 'configs/experiments/noiseless_baseline_sweep.yaml')
    args = parser.parse_args()
    cfg = load_yaml_config(args.config)
    model, training = cfg['model'], cfg['training']
    if (model['device'], model['diff_method'], model['shots'], model['noise']) != (
            'lightning.qubit', 'adjoint', None, 'none'):
        raise ValueError('This sweep requires noiseless lightning.qubit, adjoint, shots=None.')
    for key in ('epochs', 'snapshot_every', 'checkpoint_every', 'log_every'):
        if not isinstance(training[key], int) or training[key] <= 0:
            raise ValueError(f'{key} must be a positive integer.')
    for values in (cfg['data']['datasets'], model['depths'], model['seeds']):
        if not values or len(set(values)) != len(values):
            raise ValueError('Datasets, depths and seeds must be nonempty and unique.')
    root = ROOT / cfg['experiment']['output_dir']
    root.mkdir(parents=True, exist_ok=True)
    config_hash = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()
    frozen_config = root / 'configuration.yaml'
    if frozen_config.exists() and load_yaml_config(frozen_config) != cfg:
        raise ValueError('Configuration changed: choose new output_dir and summary_file paths.')
    frozen_config.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding='utf-8')
    summary_path = ROOT / cfg['experiment']['summary_file']
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for dataset in cfg['data']['datasets']:
        try:
            data, source_hash, split_hash = prepare_data(dataset, cfg['data'])
            data_error = None
        except Exception as exc:
            data_error = repr(exc)
        for depth in model['depths']:
            for seed in model['seeds']:
                run_dir = root / dataset / f'depth_{depth}' / f'seed_{seed}'
                run_dir.mkdir(parents=True, exist_ok=True)
                metadata = {'dataset': dataset, 'depth': depth, 'seed': seed,
                    'run_dir': run_dir.relative_to(ROOT).as_posix(), 'config_hash': config_hash,
                    'device': model['device'], 'diff_method': model['diff_method'],
                    'shots': model['shots'], 'noise': model['noise'],
                    'initialisation_variance': model['initialisation_variance'],
                    'optimiser': training['optimiser'], 'learning_rate': training['learning_rate'],
                    'epochs_requested': training['epochs'], 'sampling_seed': cfg['data']['sampling_seed']}
                try:
                    if data_error:
                        raise ValueError(data_error)
                    metadata.update(source_hash=source_hash, split_hash=split_hash)
                    metadata_path = run_dir / 'metadata.json'
                    if metadata_path.exists():
                        old = json.loads(metadata_path.read_text(encoding='utf-8'))
                        if any(old.get(k) != metadata[k] for k in ('config_hash', 'source_hash', 'split_hash')):
                            raise ValueError('Saved run has different data/configuration; use a new output directory.')
                    complete = run_dir / 'summary.json'
                    if complete.exists():
                        row = json.loads(complete.read_text(encoding='utf-8'))
                    else:
                        write_json(metadata_path, metadata)
                        write_json(run_dir / 'status.json', {**metadata, 'status': 'running'})
                        row = run_one(data, metadata, cfg, run_dir)
                except Exception as exc:
                    row = {**metadata, 'status': 'failed', 'error': repr(exc)}
                    print(f'FAILED {dataset} L={depth} seed={seed}: {exc}', flush=True)
                write_json(run_dir / 'status.json', row)
                rows.append(row)
                pd.DataFrame(rows).to_csv(summary_path, index=False)
    frame = pd.DataFrame(rows)
    print(frame.groupby(['dataset', 'status']).size().to_string())
    print(f'Summary: {summary_path}')
    if not frame['status'].eq('completed').all():
        raise SystemExit('Sweep contains failed runs; see status.json and the summary CSV.')


if __name__ == '__main__':
    main()
