"""Paired damping pilot using the project's VQC, trainer and evaluation APIs.

Place in experiments/ and run from any directory. Relative YAML paths are
resolved against the repository root (the parent of experiments/).
Requires the updated VQC noise_config keyword and ansatz insertion points.
No trainer changes required. Clean monitoring is reconstructed after training;
training-condition monitoring and checkpoints are saved by the trainer live.
Compatible checkpoints resume automatically; continuation copies source state into a new experiment.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import shutil
from uuid import uuid4
import sys
import time
from dataclasses import asdict, is_dataclass
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pennylane as qml
import yaml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.evaluation.classification import evaluate_binary_classifier
from src.evaluation.generalisation import calc_margins, summarise_margins
from src.evaluation.trainability import calculate_loss_progress_metrics, detect_convergence
from src.models.quantum.ansatze import initialise_parameters
from src.models.quantum.vqc import create_vqc
from src.noise.config import validate_noise_config
from src.training.trainer import convert_binary_labels, predict_batch, train, TrainingSnapshot, TrainingResult
from src.training.persistence import load_checkpoint
from src.training.optimisation import create_optimiser
from src.utils.metadata import collect_environment_metadata


def plain(value):
    """Produce strict JSON: undefined/non-finite metrics become null."""
    if is_dataclass(value):
        return plain(asdict(value))
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return plain(value.tolist())
    if isinstance(value, np.generic):
        return plain(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, Path):
        return str(value)
    return value


def atomic_json(path, value):
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(plain(value), indent=2, allow_nan=False), encoding='utf-8')
    temp.replace(path)


def atomic_npz(path, **arrays):
    temp = path.with_suffix(path.suffix + '.tmp')
    with temp.open('wb') as handle:
        np.savez_compressed(handle, **arrays)
    temp.replace(path)


def write_csv(path, rows):
    """Rebuild tables atomically instead of appending duplicate rows on rerun."""
    if not rows:
        return
    fields = sorted({key for row in rows for key in row})
    temp = path.with_suffix(path.suffix + '.tmp')
    with temp.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows([{k: plain(v) for k, v in row.items()} for row in rows])
    temp.replace(path)


def resolve(path):
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def positive_int(value, name, minimum=1):
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f'{name} must be an integer >= {minimum}.')


def validate_config(cfg):
    for section in ('experiment', 'data', 'model', 'noise', 'training', 'evaluation'):
        if not isinstance(cfg.get(section), dict):
            raise ValueError(f'Missing/invalid section: {section}')
    for key in ('train_size', 'validation_size', 'test_size'):
        positive_int(cfg['data'][key], f'data.{key}', 2)
    positive_int(cfg['data']['split_seed'], 'data.split_seed', 0)
    positive_int(cfg['model']['n_qubits'], 'model.n_qubits', 2)
    for key, minimum in (('depths', 1), ('seeds', 0)):
        values = cfg['model'][key]
        if not isinstance(values, list) or not values or len(values) != len(set(values)):
            raise ValueError(f'model.{key} must be a nonempty list without duplicates.')
        for value in values:
            positive_int(value, f'model.{key}', minimum)
    for key in ('epochs', 'evaluation_every', 'checkpoint_every', 'log_every'):
        positive_int(cfg['training'][key], f'training.{key}')
    for value, name in ((cfg['data']['angle_clip'], 'angle_clip'),
                        (cfg['model']['initialisation_variance'], 'initialisation_variance'),
                        (cfg['training']['learning_rate'], 'learning_rate')):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value) or value <= 0:
            raise ValueError(f'{name} must be positive and finite.')
    if cfg['training']['optimiser'].lower() not in ('adam', 'gradient_descent'):
        raise ValueError('training.optimiser must be adam or gradient_descent.')
    if cfg['evaluation']['classification_threshold'] != 0.0:
        raise ValueError('Use threshold 0.0 to match the supplied trainer monitoring.')
    if cfg['evaluation']['selection'] not in ('final', 'best_clean_validation_mse'):
        raise ValueError('Invalid evaluation.selection.')
    positive_int(cfg['evaluation']['convergence_patience'], 'convergence_patience')
    for key in ('boundary_tolerance', 'convergence_tolerance'):
        value = cfg['evaluation'][key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value) or value < 0:
            raise ValueError(f'{key} must be finite and nonnegative.')
    conditions = cfg['noise'].get('conditions')
    if not isinstance(conditions, list) or not conditions:
        raise ValueError('noise.conditions must be a nonempty list.')
    conditions = [validate_noise_config(c) for c in conditions]
    if len({condition_id(c) for c in conditions}) != len(conditions):
        raise ValueError('Duplicate noise conditions.')
    baseline = [c for c in conditions if c['type'] == 'none']
    if len(baseline) != 1:
        raise ValueError('Include exactly one type: none baseline condition.')
    if any(c['type'] != 'none' and c['strength'] == 0 for c in conditions):
        raise ValueError('Use the single none condition for zero-noise reference runs.')
    cfg['noise']['conditions'] = baseline + [c for c in conditions if c['type'] != 'none']
    source = cfg['experiment'].get('resume_source_directory')
    if source is not None and (not isinstance(source, str) or not source.strip()):
        raise ValueError('resume_source_directory must be a nonempty path string.')
    return cfg


def condition_id(condition):
    return f"{condition['type']}__g{condition['strength']!r}__{condition['location']}"


def prepare_split(cfg):
    """Same fixed stratified split/preprocessing as the earlier experiment."""
    frame = pd.read_csv(resolve(cfg['path']), header=None)
    label_col = int(cfg['label_column'])
    if not -frame.shape[1] <= label_col < frame.shape[1]:
        raise ValueError('label_column is outside the CSV columns.')
    label_col %= frame.shape[1]
    raw_y = frame.iloc[:, label_col].to_numpy(dtype=float)
    if not np.isin(raw_y, [0, 1]).all():
        raise ValueError('CSV labels must be 0 or 1.')
    y = raw_y.astype(int)
    x = frame.drop(columns=frame.columns[label_col]).to_numpy(dtype=float)
    if not np.isfinite(x).all():
        raise ValueError('Features contain missing/non-finite values.')
    sizes = sum(cfg[k] for k in ('train_size', 'validation_size', 'test_size'))
    if sizes > len(y):
        raise ValueError('Requested split sizes exceed available samples.')
    remaining, test_idx = train_test_split(
        np.arange(len(y)), test_size=cfg['test_size'],
        random_state=cfg['split_seed'], stratify=y)
    train_idx, val_idx = train_test_split(
        remaining, train_size=cfg['train_size'], test_size=cfg['validation_size'],
        random_state=cfg['split_seed'] + 1, stratify=y[remaining])
    scaler = StandardScaler().fit(x[train_idx])
    clip = cfg['angle_clip']
    data = {'scaler_mean': scaler.mean_, 'scaler_scale': scaler.scale_}
    for name, idx in (('train', train_idx), ('validation', val_idx), ('test', test_idx)):
        if len(np.unique(y[idx])) != 2:
            raise ValueError(f'{name} split must contain both classes.')
        data[f'x_{name}'] = np.clip(scaler.transform(x[idx]), -clip, clip) * np.pi / clip
        data[f'y_{name}'] = y[idx]
        data[f'{name}_indices'] = idx
    return data


def evaluate_scores(scores, targets, cfg):
    return {
        **evaluate_binary_classifier(scores=scores, targets=targets, threshold=0.0),
        'predicted_positive_fraction': float(np.mean(scores >= 0)),
        **{f'margin_{k}': v for k, v in summarise_margins(
            calc_margins(convert_binary_labels(targets), scores),
            boundary_tolerance=cfg['boundary_tolerance']).items()},
    }


def predict(model, weights, x):
    return np.asarray(predict_batch(model, weights, x), dtype=float)


def run_one(cfg, data, output, depth, seed, condition, fingerprint):
    run_dir = output / f'depth_{depth}' / f'seed_{seed}' / condition_id(condition)
    complete = run_dir / 'completed.json'
    target = cfg['training']['epochs']
    if complete.exists():
        previous = json.loads(complete.read_text(encoding='utf-8'))
        if previous['config_fingerprint'] != fingerprint:
            raise ValueError(f'Run fingerprint mismatch: {run_dir}')
        if previous.get('epochs_completed', target) != target:
            raise ValueError('Use a new continuation destination when increasing epochs.')
        if cfg['experiment']['skip_completed_runs']:
            print(f'Skipping {run_dir.name}', flush=True)
            return previous
        raise FileExistsError(f'Run already exists: {run_dir}. Choose a new output directory.')
    checkpoint_path = run_dir / 'checkpoint.pkl'
    checkpoint = load_checkpoint(checkpoint_path) if checkpoint_path.exists() else None
    if run_dir.exists():
        if checkpoint is None:
            raise ValueError(f'Incomplete run has no resumable checkpoint: {run_dir}')
        existing = json.loads((run_dir / 'metadata.json').read_text(encoding='utf-8'))
        if existing['config_fingerprint'] != fingerprint:
            raise ValueError(f'Incomplete run fingerprint mismatch: {run_dir}')
    else:
        run_dir.mkdir(parents=True)
    completed_epoch = int(checkpoint['completed_epoch']) if checkpoint else 0
    if completed_epoch > target:
        raise ValueError('Checkpoint exceeds requested epoch budget.')
    source_path = run_dir / 'source_completed.json'
    source_record = json.loads(source_path.read_text(encoding='utf-8')) if source_path.exists() else {}
    meta = {'depth': depth, 'seed': seed, 'noise': condition, 'config_fingerprint': fingerprint,
            'resumed_from_epoch': completed_epoch,
            'source_epoch': source_record.get('source_epoch', 0),
            'source_run_directory': source_record.get('run_directory'),
            'gradient_variance_note': 'Gradient norm/RMS is not across-initialisation variance.'}
    atomic_json(run_dir / 'metadata.json', {**meta, 'status': 'running'})
    start = time.perf_counter()
    try:
        model_cfg, t, e = cfg['model'], cfg['training'], cfg['evaluation']
        noisy = create_vqc(n_qubits=model_cfg['n_qubits'], output_wire=model_cfg['output_wire'], noise_config=condition)
        clean = create_vqc(n_qubits=model_cfg['n_qubits'], output_wire=model_cfg['output_wire'], noise_config=None)
        weights = initialise_parameters(depth=depth, n_qubits=model_cfg['n_qubits'], seed=seed,
                                        variance=model_cfg['initialisation_variance'])
        if not (run_dir / 'initial_weights.npz').exists():
            atomic_npz(run_dir / 'initial_weights.npz', weights=weights)
        optimiser = create_optimiser(t['optimiser'], float(t['learning_rate']))
        if checkpoint is not None and completed_epoch == target:
            # Recover finalisation without taking another optimiser step.
            result = TrainingResult(weights=checkpoint['parameters'], history=checkpoint['history'],
                                   runtime_seconds=0.0)
        else:
            result = train(
                model=noisy, weights=weights, x_train=data['x_train'],
                y_train=convert_binary_labels(data['y_train']), optimiser=optimiser,
                epochs=target, verbose=t['verbose'], log_every=t['log_every'],
                evaluation_every=t['evaluation_every'], checkpoint_every=t['checkpoint_every'],
                capture_final_gradient=t['capture_final_gradient'], run_directory=run_dir,
                resume_from=checkpoint_path if checkpoint is not None else None,
                x_val=data['x_validation'], y_val=convert_binary_labels(data['y_validation']))
        # train() returns only this session's snapshots. Load the complete saved trajectory.
        for path in sorted((run_dir / 'snapshots').glob('epoch_*.npz')):
            with np.load(path, allow_pickle=False) as stored:
                epoch = int(stored['epoch'])
                if epoch <= target:
                    result.snapshots[epoch] = TrainingSnapshot(
                        epoch=epoch, loss=float(stored['loss']), weights=stored['weights'].copy(),
                        train_scores=stored['train_scores'].copy(),
                        validation_scores=stored['validation_scores'].copy())
        if target not in result.snapshots or not np.array_equal(result.snapshots[target].weights, result.weights):
            raise ValueError('Final snapshot and checkpoint weights disagree or are missing.')
        sessions_path = run_dir / 'training_sessions.json'
        sessions = json.loads(sessions_path.read_text(encoding='utf-8')) if sessions_path.exists() else []
        if result.runtime_seconds:
            sessions.append({'start_epoch': completed_epoch, 'end_epoch': target,
                             'training_seconds': result.runtime_seconds})
            atomic_json(sessions_path, sessions)
        # Interrupted sessions may lack a ledger entry. Their persisted epoch times are recoverable.
        source_epoch = meta['source_epoch']
        covered = {epoch for session in sessions for epoch in range(session['start_epoch'] + 1, session['end_epoch'] + 1)}
        unrecorded_seconds = sum(seconds for epoch, seconds in enumerate(result.history['epoch_time_seconds'], 1)
                                 if epoch > source_epoch and epoch not in covered)
        continuation_seconds = sum(session['training_seconds'] for session in sessions) + unrecorded_seconds
        original_seconds = source_record.get('training_runtime_seconds', 0.0)
        # Save before extra evaluation, so learned weights survive an evaluation failure.
        atomic_npz(run_dir / 'final_weights.npz', weights=np.asarray(result.weights))
        atomic_json(run_dir / 'training_history.json', result.history)
        monitor_start = time.perf_counter()
        monitoring, snapshot_predictions, clean_val_losses = [], {}, {}
        cached_predictions = {}
        if (run_dir / 'monitoring_predictions.npz').exists():
            with np.load(run_dir / 'monitoring_predictions.npz', allow_pickle=False) as saved:
                cached_predictions = {key: saved[key].copy() for key in saved.files}
        for epoch, snapshot in sorted(result.snapshots.items()):
            for split, cached in (('train', snapshot.train_scores), ('validation', snapshot.validation_scores)):
                clean_key = f'epoch_{epoch}__clean__{split}'
                clean_scores = cached_predictions.get(clean_key)
                if clean_scores is None:
                    clean_scores = predict(clean, snapshot.weights, data[f'x_{split}'])
                noisy_scores = np.asarray(cached, dtype=float) if cached is not None else predict(noisy, snapshot.weights, data[f'x_{split}'])
                for name, scores in (('clean', clean_scores), ('training_noise', noisy_scores)):
                    metrics = evaluate_scores(scores, data[f'y_{split}'], e)
                    monitoring.append({'epoch': epoch, 'evaluation_condition': name, 'split': split, **metrics})
                    snapshot_predictions[f'epoch_{epoch}__{name}__{split}'] = scores
                    if name == 'clean' and split == 'validation':
                        clean_val_losses[epoch] = metrics['mse']
        write_csv(run_dir / 'monitoring.csv', monitoring)
        atomic_npz(run_dir / 'monitoring_predictions.npz', **snapshot_predictions)
        clean_monitoring_seconds = time.perf_counter() - monitor_start
        selected_epoch = t['epochs'] if e['selection'] == 'final' else min(clean_val_losses, key=clean_val_losses.get)
        selected_weights = result.snapshots[selected_epoch].weights
        atomic_npz(run_dir / 'selected_weights.npz', weights=selected_weights, epoch=selected_epoch)
        final_start = time.perf_counter()
        rows, prediction_arrays = [], {}
        for split in ('train', 'validation', 'test'):
            prediction_arrays[f'y_{split}'] = data[f'y_{split}']
        for name, model in (('clean', clean), ('training_noise', noisy)):
            metrics = {}
            for split in ('train', 'validation', 'test'):
                key = f'epoch_{selected_epoch}__{name}__{split}'
                scores = snapshot_predictions[key] if key in snapshot_predictions else predict(model, selected_weights, data[f'x_{split}'])
                prediction_arrays[f'{name}__{split}_scores'] = scores
                metrics[split] = evaluate_scores(scores, data[f'y_{split}'], e)
            for split in ('train', 'validation', 'test'):
                rows.append({'depth': depth, 'seed': seed, 'noise_type': condition['type'],
                             'noise_strength': condition['strength'], 'noise_location': condition['location'],
                             'evaluation_condition': name, 'split': split, 'selected_epoch': selected_epoch,
                             'train_minus_split_accuracy': metrics['train']['accuracy'] - metrics[split]['accuracy'],
                             'split_minus_train_mse': metrics[split]['mse'] - metrics['train']['mse'],
                             **metrics[split]})
        atomic_npz(run_dir / 'predictions.npz', **prediction_arrays)
        payload = {**meta, 'status': 'completed', 'selected_epoch': selected_epoch,
                   'selection': e['selection'], 'epochs_completed': target,
                   'training_runtime_seconds': original_seconds + continuation_seconds,
                   'original_training_runtime_seconds': original_seconds,
                   'continuation_training_runtime_seconds': continuation_seconds,
                   'session_training_runtime_seconds': result.runtime_seconds,
                   'recovered_epoch_training_seconds': unrecorded_seconds,
                   'timing_note': 'Cumulative training includes source and recorded sessions; recovered interrupted epochs exclude checkpoint-write overhead. Total/monitoring/final evaluation times cover this invocation.',
                   'post_training_monitoring_seconds': clean_monitoring_seconds,
                   'final_evaluation_seconds': time.perf_counter() - final_start,
                   'total_runtime_seconds': time.perf_counter() - start,
                   'training_device': noisy.device.name, 'training_diff_method': noisy.diff_method,
                   'clean_device': clean.device.name,
                   'loss_progress': calculate_loss_progress_metrics(result.history['train_loss']),
                   'convergence': detect_convergence(result.history['train_loss'],
                       tolerance=e['convergence_tolerance'], patience=e['convergence_patience']),
                   'rows': rows, 'run_directory': str(run_dir)}
        atomic_json(run_dir / 'metadata.json', {k: v for k, v in payload.items() if k != 'rows'})
        atomic_json(complete, payload)  # Completion marker is written last.
        return plain(payload)
    except Exception as error:
        atomic_json(run_dir / 'failure.json', {**meta, 'status': 'failed', 'error': repr(error)})
        raise


def rebuild_tables(output, completed):
    rows = [row for run in completed for row in run['rows']]
    write_csv(output / 'summary.csv', rows)
    baseline = {(r['depth'], r['seed'], r['split']): r for r in rows
                if r['noise_type'] == 'none' and r['evaluation_condition'] == 'clean'}
    paired = []
    for row in rows:
        if row['noise_type'] == 'none':
            continue
        reference = baseline.get((row['depth'], row['seed'], row['split']))
        if reference is None:
            continue
        delta = {k: row[k] for k in ('depth', 'seed', 'split', 'noise_type', 'noise_strength', 'noise_location', 'evaluation_condition')}
        for key in ('accuracy', 'balanced_accuracy', 'precision', 'recall', 'f1_score', 'roc_auc', 'average_precision', 'mse'):
            delta[f'{key}_noisy_minus_baseline'] = (row[key] - reference[key]
                if row[key] is not None and reference[key] is not None else None)
        paired.append(delta)
    write_csv(output / 'paired_differences.csv', paired)
    write_csv(output / 'timings.csv', [{k: run[k] for k in ('depth', 'seed', 'training_runtime_seconds',
        'post_training_monitoring_seconds', 'final_evaluation_seconds', 'total_runtime_seconds', 'training_device',
        'training_diff_method')} | {'noise_type': run['noise']['type'], 'noise_strength': run['noise']['strength'],
        'noise_location': run['noise']['location'],
        **{key: run.get(key) for key in ('source_epoch', 'epochs_completed', 'original_training_runtime_seconds',
            'continuation_training_runtime_seconds', 'session_training_runtime_seconds', 'recovered_epoch_training_seconds')},
        'baseline_reused': bool(run.get('baseline_reuse')),
        'baseline_source_training_seconds': run.get('baseline_reuse', {}).get('source_training_runtime_seconds')}
        for run in completed])


def comparison_config(configuration):
    """Settings that must remain identical when adding seeds."""
    result = json.loads(json.dumps(configuration))
    result["experiment"].pop("skip_completed_runs", None)
    result["model"].pop("seeds", None)
    return result


def prepare_continuation(cfg, output, fingerprint, data_path=None, *, expected_data=None,
                         data_fingerprint=None, dry_run=False):
    """Validate every requested source run, then publish a separate copied experiment."""
    source = resolve(cfg['experiment']['resume_source_directory']).resolve()
    destination = output.resolve()
    if source == destination or source in destination.parents or destination in source.parents:
        raise ValueError('Source and destination must be separate, non-nested directories.')
    manifest = json.loads((source / 'experiment_manifest.json').read_text(encoding='utf-8'))
    original = json.loads(json.dumps(manifest['configuration']))
    original['experiment'].pop('skip_completed_runs', None)
    dataset_identity = (data_fingerprint if data_fingerprint is not None
                        else hashlib.sha256(data_path.read_bytes()).hexdigest())
    source_fingerprint = hashlib.sha256((json.dumps(original, sort_keys=True)
        + dataset_identity).encode()).hexdigest()
    if source_fingerprint != manifest['fingerprint']:
        raise ValueError('Source manifest/data fingerprint mismatch.')
    if data_fingerprint is not None and manifest.get('data_fingerprint') != data_fingerprint:
        raise ValueError('Source dataset fingerprint mismatch.')
    left, right = comparison_config(manifest['configuration']), comparison_config(cfg)
    for settings in (left, right):
        for key in ('name', 'output_directory', 'resume_source_directory'):
            settings['experiment'].pop(key, None)
        settings['training'].pop('epochs', None)
    if any(condition not in left['noise']['conditions'] for condition in right['noise']['conditions']):
        raise ValueError('Continuation conditions must be an exact subset of the source conditions.')
    left['noise']['conditions'] = right['noise']['conditions']
    if left != right:
        raise ValueError('Continuation must preserve all scientific and monitoring settings.')
    source_epoch = manifest['configuration']['training']['epochs']
    if cfg['training']['epochs'] <= source_epoch:
        raise ValueError('Continuation target must exceed the source epoch budget.')
    with np.load(source / 'fixed_split.npz', allow_pickle=False) as stored:
        data = {key: stored[key].copy() for key in stored.files}
    expected = prepare_split(cfg['data']) if expected_data is None else expected_data
    if set(data) != set(expected) or any(not np.array_equal(data[key], expected[key]) for key in expected):
        raise ValueError('Saved source split/preprocessing does not match the configured data.')
    sources = []
    for depth in cfg['model']['depths']:
        for seed in cfg['model']['seeds']:
            for condition in cfg['noise']['conditions']:
                relative = Path(f'depth_{depth}') / f'seed_{seed}' / condition_id(condition)
                folder = source / relative
                record = json.loads((folder / 'completed.json').read_text(encoding='utf-8'))
                if (record['depth'], record['seed'], record['noise'], record['config_fingerprint']) != (
                        depth, seed, condition, manifest['fingerprint']):
                    raise ValueError(f'Source run identity mismatch: {folder}')
                if record.get('epochs_completed') != source_epoch:
                    raise ValueError(f'Source completion epoch mismatch: {folder}')
                checkpoint = load_checkpoint(folder / 'checkpoint.pkl')
                history = checkpoint['history']
                if checkpoint['completed_epoch'] != source_epoch or history['train_epoch'] != list(range(source_epoch + 1)):
                    raise ValueError(f'Invalid source checkpoint/history: {folder}')
                if len(history['epoch_time_seconds']) != source_epoch:
                    raise ValueError(f'Incomplete source timing history: {folder}')
                with np.load(folder / 'initial_weights.npz', allow_pickle=False) as stored:
                    initial = initialise_parameters(depth, cfg['model']['n_qubits'], seed,
                                                    cfg['model']['initialisation_variance'])
                    if not np.array_equal(stored['weights'], initial):
                        raise ValueError(f'Source initialisation mismatch: {folder}')
                with np.load(folder / 'final_weights.npz', allow_pickle=False) as stored:
                    if not np.array_equal(checkpoint['parameters'], stored['weights']):
                        raise ValueError(f'Source final weights disagree: {folder}')
                optimiser = checkpoint['optimiser']
                expected_optimiser = create_optimiser(cfg['training']['optimiser'], float(cfg['training']['learning_rate']))
                if type(optimiser) is not type(expected_optimiser) or optimiser.stepsize != expected_optimiser.stepsize:
                    raise ValueError(f'Source optimiser mismatch: {folder}')
                if cfg['training']['optimiser'].lower() == 'adam':
                    if optimiser.accumulation is None or optimiser.accumulation['t'] != source_epoch:
                        raise ValueError(f'Missing/inconsistent Adam state: {folder}')
                expected_epochs = {0, source_epoch, *range(cfg['training']['evaluation_every'], source_epoch + 1,
                                                         cfg['training']['evaluation_every'])}
                for epoch in expected_epochs:
                    with np.load(folder / 'snapshots' / f'epoch_{epoch:04d}.npz', allow_pickle=False) as snapshot:
                        if int(snapshot['epoch']) != epoch or not all(key in snapshot for key in
                                ('weights', 'train_scores', 'validation_scores')):
                            raise ValueError(f'Invalid source snapshot: {folder}, epoch {epoch}')
                        if epoch == source_epoch and not np.array_equal(snapshot['weights'], checkpoint['parameters']):
                            raise ValueError(f'Source snapshot/checkpoint disagree: {folder}')
                sources.append((relative, folder, record))
    if dry_run:
        return {'source_epoch': source_epoch, 'run_count': len(sources),
                'source_directory': str(source)}
    # Stage the complete copy before publishing it; the source is never modified.
    output.parent.mkdir(parents=True, exist_ok=True)
    # Ordinary mkdir inherits the project ACL; TemporaryDirectory restricts access on Windows.
    staging_root = output.parent / f'.continuation_{uuid4().hex}'
    staging_root.mkdir()
    try:
        staged = staging_root / 'experiment'
        staged.mkdir()
        atomic_npz(staged / 'fixed_split.npz', **data)
        for relative, folder, record in sources:
            target = staged / relative
            target.mkdir(parents=True)
            for name in ('checkpoint.pkl', 'initial_weights.npz', 'history.npz', 'training_history.json',
                         'monitoring.csv', 'monitoring_predictions.npz'):
                shutil.copy2(folder / name, target / name)
            shutil.copytree(folder / 'snapshots', target / 'snapshots')
            atomic_json(target / 'source_completed.json', {**record, 'source_epoch': source_epoch,
                        'run_directory': str(folder)})
            atomic_json(target / 'metadata.json', {'depth': record['depth'], 'seed': record['seed'],
                        'noise': record['noise'], 'config_fingerprint': fingerprint, 'status': 'prepared'})
        atomic_json(staged / 'experiment_manifest.json', {
            'fingerprint': fingerprint, 'configuration': cfg, 'registered_seeds': cfg['model']['seeds'],
            **{key: manifest[key] for key in ('data_fingerprint', 'dataset') if key in manifest},
            'environment': {'python': sys.version, 'platform': platform.platform(),
                            **{package: version(package) for package in ('pennylane', 'numpy', 'scikit-learn')}},
            'continuation': {'source_directory': str(source), 'source_fingerprint': manifest['fingerprint'],
                             'source_epoch': source_epoch, 'source_environment': manifest.get('environment', {})},
        })
        staged.rename(output)
    finally:
        shutil.rmtree(staging_root)
    print(f'Prepared {len(sources)} runs to continue from epoch {source_epoch}; source preserved.', flush=True)


def run_prepared_experiment(cfg, data, data_fingerprint, dataset_metadata, *, prepare_only=False,
                            progress_callback=None, baseline_provider=None):
    """Run an already preprocessed dataset with shared pairing, resume and persistence."""
    output = resolve(cfg['experiment']['output_directory'])
    manifest_path = output / 'experiment_manifest.json'
    identity = json.loads(json.dumps(cfg))
    identity['experiment'].pop('skip_completed_runs', None)
    fingerprint = hashlib.sha256((json.dumps(identity, sort_keys=True) + data_fingerprint).encode()).hexdigest()
    if cfg['experiment'].get('resume_source_directory') and not output.exists():
        prepare_continuation(cfg, output, fingerprint, expected_data=data,
                                   data_fingerprint=data_fingerprint)
    if output.exists():
        if not manifest_path.exists():
            raise ValueError('Existing directory has no manifest; choose a new output directory.')
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        original = json.loads(json.dumps(manifest['configuration']))
        original['experiment'].pop('skip_completed_runs', None)
        expected = hashlib.sha256((json.dumps(original, sort_keys=True) + data_fingerprint).encode()).hexdigest()
        if expected != manifest['fingerprint'] or manifest.get('data_fingerprint') != data_fingerprint:
            raise ValueError('Saved experiment or data fingerprint changed.')
        if comparison_config(cfg) != comparison_config(manifest['configuration']):
            raise ValueError('Settings other than seeds changed; choose a new output directory.')
        with np.load(output / 'fixed_split.npz', allow_pickle=False) as stored:
            if set(stored.files) != set(data) or any(not np.array_equal(stored[key], data[key]) for key in data):
                raise ValueError('Saved split/preprocessing does not match the configured experiment.')
        fingerprint = manifest['fingerprint']
        manifest['registered_seeds'] = sorted(set(manifest.get('registered_seeds', [])) | set(cfg['model']['seeds']))
        atomic_json(manifest_path, manifest)
    else:
        output.mkdir(parents=True)
        atomic_npz(output / 'fixed_split.npz', **data)
        atomic_json(manifest_path, {
            'fingerprint': fingerprint, 'data_fingerprint': data_fingerprint, 'configuration': cfg,
            'registered_seeds': cfg['model']['seeds'], 'environment': collect_environment_metadata(),
            'dataset': dataset_metadata,
        })
    for name in ('train', 'validation', 'test'):
        print(f"{name}: n={len(data[f'y_{name}'])}; class counts={np.bincount(data[f'y_{name}']).tolist()}", flush=True)
    if prepare_only:
        print(f'Prepared split; no training performed: {output}', flush=True)
        return
    completed = {str(path.parent): json.loads(path.read_text(encoding='utf-8'))
                 for path in output.glob('depth_*/seed_*/*/completed.json')}
    if progress_callback:
        progress_callback()
    for depth in cfg['model']['depths']:
        for seed in cfg['model']['seeds']:
            for condition in cfg['noise']['conditions']:
                print(f'Running {dataset_metadata["name"]} depth={depth}, seed={seed}, {condition_id(condition)}', flush=True)
                if condition['type'] == 'none' and baseline_provider:
                    baseline_provider(cfg, data, output, depth, seed, condition, fingerprint)
                result = run_one(cfg, data, output, depth, seed, condition, fingerprint)
                folder = output / f'depth_{depth}' / f'seed_{seed}' / condition_id(condition)
                completed[str(folder)] = result
                rebuild_tables(output, list(completed.values()))
                if progress_callback:
                    progress_callback()
    print(f'Completed experiment. Results: {output}', flush=True)



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/experiments/06_pilot_noise_investigation.yaml')
    parser.add_argument('--prepare-only', action='store_true', help='Validate/copy continuation state without training.')
    args = parser.parse_args()
    with args.config.open(encoding='utf-8') as handle:
        cfg = validate_config(yaml.safe_load(handle))
    data_path = resolve(cfg['data']['path'])
    # Guard paired outputs against accidental configuration/data changes.
    fingerprint_cfg = json.loads(json.dumps(cfg))
    fingerprint_cfg['experiment'].pop('skip_completed_runs', None)
    fingerprint = hashlib.sha256((json.dumps(fingerprint_cfg, sort_keys=True)
        + hashlib.sha256(data_path.read_bytes()).hexdigest()).encode()).hexdigest()
    output = resolve(cfg['experiment']['output_directory'])
    manifest_path = output / 'experiment_manifest.json'
    source_directory = cfg['experiment'].get('resume_source_directory')
    if source_directory and not output.exists():
        prepare_continuation(cfg, output, fingerprint, data_path)
    if output.exists():
        if not manifest_path.exists():
            raise ValueError('Existing output directory has no manifest. Choose a new directory.')
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))

        # Verify the original configuration against the current raw data.
        original_config = json.loads(json.dumps(previous["configuration"]))
        original_config["experiment"].pop("skip_completed_runs", None)

        original_fingerprint = hashlib.sha256((
            json.dumps(original_config, sort_keys=True)
            + hashlib.sha256(data_path.read_bytes()).hexdigest()
        ).encode()).hexdigest()

        if original_fingerprint != previous["fingerprint"]:
            raise ValueError(
                "Original configuration/data fingerprint no longer matches."
            )

        # Permit seed differences, but reject every other settings change.
        if comparison_config(previous["configuration"]) != comparison_config(cfg):
            raise ValueError(
                "Settings other than seeds changed. Choose a new output_directory."
            )

        # Keep new runs consistent with the existing experiment identity.
        fingerprint = previous["fingerprint"]

        previous["registered_seeds"] = sorted(
            set(previous.get(
                "registered_seeds",
                previous["configuration"]["model"]["seeds"],
            ))
            | set(cfg["model"]["seeds"])
        )
        atomic_json(manifest_path, previous)

        # Load the fixed split data.
        with np.load(output / 'fixed_split.npz', allow_pickle=False) as stored:
            data = {k: stored[k] for k in stored.files}
    else:
        data = prepare_split(cfg['data'])
        if data['x_train'].shape[1] != cfg['model']['n_qubits']:
            raise ValueError('Feature count must match n_qubits for the current angle encoding.')
        output.mkdir(parents=True)
        atomic_npz(output / 'fixed_split.npz', **data)
        environment = {'python': sys.version, 'platform': platform.platform()}
        for package in ('pennylane', 'pennylane-lightning', 'numpy', 'tensorflow', 'scikit-learn'):
            try:
                environment[package] = version(package)
            except PackageNotFoundError:
                environment[package] = None
        atomic_json(manifest_path, {'fingerprint': fingerprint, 'configuration': cfg, 'environment': environment})
    if args.prepare_only:
        print(f'Experiment prepared; no training performed: {output}', flush=True)
        return
    for split in ('train', 'validation', 'test'):
        print(f"{split}: n={len(data[f'y_{split}'])}; class counts={np.bincount(data[f'y_{split}'], minlength=2).tolist()}", flush=True)

    completed_by_path = {
        str(path.parent): json.loads(path.read_text(encoding="utf-8"))
        for path in output.glob("depth_*/seed_*/*/completed.json")
    }
    for depth in cfg['model']['depths']:
        for seed in cfg['model']['seeds']:
            for condition in cfg['noise']['conditions']:
                print(f'Running depth={depth}, seed={seed}, {condition_id(condition)}', flush=True)
                result = run_one(
                    cfg, data, output, depth, seed, condition, fingerprint
                )
                run_dir = (
                    output / f"depth_{depth}" / f"seed_{seed}"
                    / condition_id(condition)
                )
                completed_by_path[str(run_dir)] = result
                rebuild_tables(output, list(completed_by_path.values()))
    print(f'Completed. Results: {output}', flush=True)


if __name__ == '__main__':
    main()
