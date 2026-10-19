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
import re
import shutil
from decimal import Decimal, InvalidOperation
from uuid import uuid4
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
CONFIG_ROOT = ROOT / 'configs/experiments'
BASELINE_CONFIGURATIONS = []
BASELINE_REUSE_KEYS = set()
CONTINUATION_CONFIG_ROOT = CONFIG_ROOT / '06_pca_htru_noiseless_continuation'



def read_configuration(path):
    with Path(path).open(encoding='utf-8-sig') as handle:
        cfg = pilot.validate_config(yaml.safe_load(handle))
    if any(k in cfg['data'] for k in ('training_subset_seed', 'fixed_split_source_directory',
                                     'training_class_counts', 'exclude_reference_training')):
        raise ValueError('Remove obsolete fixed-holdout fields; use complete split_seed partitions.')
    if cfg['model']['n_qubits'] != 4 or not 0 <= cfg['model']['output_wire'] < 4:
        raise ValueError('Use four qubits and output_wire between 0 and 3.')
    return cfg


def strength_of(cfg):
    strengths = {Decimal(str(c['strength'])) for c in cfg['noise']['conditions'] if c['type'] != 'none'}
    if not strengths and len(cfg['noise']['conditions']) == 1:
        return Decimal('0')
    if len(strengths) != 1:
        raise ValueError('Each strength config must contain one common nonzero noise strength.')
    return strengths.pop()


def is_noiseless_continuation(cfg):
    return (len(cfg['noise']['conditions']) == 1
            and cfg['noise']['conditions'][0]['type'] == 'none'
            and bool(cfg['experiment'].get('resume_source_directory')))


def continuation_paths(subset=None):
    paths = sorted(CONTINUATION_CONFIG_ROOT.glob('06_pca_htru_subset_*.yaml'),
                   key=lambda p: int(p.stem.rsplit('_', 1)[1]))
    if subset is not None:
        paths = [p for p in paths if p.stem == f'06_pca_htru_subset_{subset}']
    if not paths:
        raise ValueError(f'No noiseless continuation configs found for subset {subset}.')
    return paths


def discover_configurations(root):
    discovered, seen = [], set()
    for folder in sorted(Path(root).glob('06_pca_htru_noise_*')):
        paths = sorted(folder.glob('*.yaml'))
        if not paths:
            continue
        token = folder.name.removeprefix('06_pca_htru_noise_')
        if not re.fullmatch(r'[0-9]+p[0-9]+', token):
            raise ValueError(f'Invalid strength folder: {folder}')
        expected_strength = Decimal(token.replace('p', '.'))
        for path in paths:
            match = re.fullmatch(r'06_pca_htru_subset_(\d+)\.yaml', path.name)
            if not match:
                raise ValueError(f'Unexpected config filename: {path}')
            subset = int(match.group(1))
            cfg = read_configuration(path)
            if strength_of(cfg) != expected_strength:
                raise ValueError(f'Folder/config strength mismatch: {path}')
            if {c['type'] for c in cfg['noise']['conditions']} != {'none', 'amplitude_damping', 'phase_damping'}:
                raise ValueError(f'Discovered sweeps require none, AD and PD: {path}')
            identity = (subset, expected_strength)
            if identity in seen:
                raise ValueError(f'Duplicate subset/strength: {path}')
            seen.add(identity)
            discovered.append((subset, expected_strength, path, cfg))
    return sorted(discovered, key=lambda entry: (entry[0], entry[1]))


def parse_strength(value):
    try:
        strength = Decimal(str(value))
    except InvalidOperation:
        raise argparse.ArgumentTypeError('Noise strengths must be numbers in (0, 1].') from None
    if not strength.is_finite() or not 0 < strength <= 1:
        raise argparse.ArgumentTypeError('Noise strengths must be finite numbers in (0, 1].')
    return strength


def select_configurations(discovered, subset=None, strengths=None):
    if not discovered:
        raise ValueError('No configured strength experiments found.')
    available_strengths = {e[1] for e in discovered}
    strengths = available_strengths if strengths is None else {parse_strength(g) for g in strengths}
    unknown = strengths - available_strengths
    if unknown:
        raise ValueError(f'Unconfigured noise strengths: {", ".join(map(str, sorted(unknown)))}. '
                         f'Available: {", ".join(map(str, sorted(available_strengths)))}')
    subsets = {e[0] for e in discovered} if subset is None else {subset}
    lookup = {(e[0], e[1]): e[2] for e in discovered}
    missing = [(n, str(g)) for n in sorted(subsets) for g in sorted(strengths) if (n, g) not in lookup]
    if missing:
        raise ValueError(f'Missing subset YAMLs in configured strength folders: {missing}')
    return [lookup[(n, g)] for n in sorted(subsets) for g in sorted(strengths)]


def scientific_configuration(cfg):
    result = json.loads(json.dumps(cfg))
    result.pop('experiment')
    result.pop('noise')  # Only used for equivalent noiseless reference validation.
    result['model'].pop('seeds')
    return result


def validate_queue(configurations):
    outputs, identities, scientific = set(), set(), {}
    for cfg in configurations:
        output = pilot.resolve(cfg['experiment']['output_directory']).resolve()
        if output in outputs:
            raise ValueError('Each config must have a separate output directory.')
        if any(output in previous.parents or previous in output.parents for previous in outputs):
            raise ValueError('Experiment output directories must not be nested.')
        outputs.add(output)
        split = cfg['data']['split_seed']
        identity = (split, strength_of(cfg))
        if identity in identities:
            raise ValueError('Duplicate partition/strength in queue.')
        identities.add(identity)
        expected = scientific_configuration(cfg)
        # Across strengths, preserve initialisation lists and channel locations too.
        expected['seeds'] = cfg['model']['seeds']
        expected['channels'] = sorted((c['type'], c['location']) for c in cfg['noise']['conditions'])
        if split in scientific and scientific[split] != expected:
            raise ValueError(f'Incompatible scientific settings across strengths for split {split}.')
        scientific[split] = expected


def run_folder(output, depth, seed, condition):
    return Path(output) / f'depth_{depth}' / f'seed_{seed}' / pilot.condition_id(condition)


def config_fingerprint(cfg, data_hash):
    identity = json.loads(json.dumps(cfg))
    identity['experiment'].pop('skip_completed_runs', None)
    return hashlib.sha256((json.dumps(identity, sort_keys=True) + data_hash).encode()).hexdigest()


def validate_saved_data(output, cfg, data, data_hash):
    manifest_path = Path(output) / 'experiment_manifest.json'
    if not manifest_path.exists():
        raise ValueError(f'Existing results have no manifest: {output}')
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    if manifest.get('data_fingerprint') != data_hash or config_fingerprint(manifest['configuration'], data_hash) != manifest['fingerprint']:
        raise ValueError(f'Saved experiment/data fingerprint mismatch: {output}')
    with np.load(Path(output) / 'fixed_split.npz', allow_pickle=False) as stored:
        if set(stored.files) != set(data) or any(not np.array_equal(stored[k], data[k]) for k in data):
            raise ValueError(f'Saved split/preprocessing mismatch: {output}')
    return manifest


def validate_completed(folder, record, fingerprint, cfg, depth, seed, condition):
    if (record.get('config_fingerprint'), record.get('depth'), record.get('seed'), record.get('noise'), record.get('epochs_completed')) != (
            fingerprint, depth, seed, condition, cfg['training']['epochs']):
        raise ValueError(f'Completed run identity/epoch mismatch: {folder}')
    required = ('checkpoint.pkl', 'training_history.json', 'history.npz', 'initial_weights.npz',
                'final_weights.npz', 'selected_weights.npz', 'monitoring.csv', 'monitoring_predictions.npz', 'predictions.npz')
    if any(not (folder / name).is_file() for name in required):
        raise ValueError(f'Completion record has missing artifacts: {folder}')
    for epoch in {0, record['epochs_completed'], *range(cfg['training']['evaluation_every'], record['epochs_completed']+1, cfg['training']['evaluation_every'])}:
        if not (folder / 'snapshots' / f'epoch_{epoch:04d}.npz').is_file():
            raise ValueError(f'Missing completed snapshot {epoch}: {folder}')


def inspect_experiment(cfg, data, data_hash):
    output = pilot.resolve(cfg['experiment']['output_directory'])
    fingerprint = config_fingerprint(cfg, data_hash)
    if output.exists():
        manifest = validate_saved_data(output, cfg, data, data_hash)
        if pilot.comparison_config(cfg) != pilot.comparison_config(manifest['configuration']):
            raise ValueError('Settings other than seeds changed; choose a new output directory.')
        fingerprint = manifest['fingerprint']
    states = []
    for depth in cfg['model']['depths']:
        for seed in cfg['model']['seeds']:
            for condition in cfg['noise']['conditions']:
                folder = run_folder(output, depth, seed, condition)
                marker = folder / 'completed.json'
                if marker.exists():
                    record = json.loads(marker.read_text(encoding='utf-8'))
                    validate_completed(folder, record, fingerprint, cfg, depth, seed, condition)
                    states.append('complete')
                elif folder.exists():
                    if not (folder / 'checkpoint.pkl').exists() or not (folder / 'metadata.json').exists():
                        raise ValueError(f'Incomplete run has no resumable checkpoint/metadata: {folder}')
                    meta = json.loads((folder / 'metadata.json').read_text(encoding='utf-8'))
                    checkpoint = pilot.load_checkpoint(folder / 'checkpoint.pkl')
                    if meta['config_fingerprint'] != fingerprint or not 0 <= checkpoint['completed_epoch'] <= cfg['training']['epochs']:
                        raise ValueError(f'Incompatible checkpoint: {folder}')
                    states.append('resume')
                else:
                    states.append('pending')
    return fingerprint, states


def find_baseline(cfg, data, depth, seed):
    destination = pilot.resolve(cfg['experiment']['output_directory']).resolve()
    condition = next(c for c in cfg['noise']['conditions'] if c['type'] == 'none')
    visited = set()
    for source_cfg in BASELINE_CONFIGURATIONS:
        source = pilot.resolve(source_cfg['experiment']['output_directory']).resolve()
        if source == destination or source in visited:
            continue
        visited.add(source)
        if scientific_configuration(source_cfg) != scientific_configuration(cfg):
            continue
        folder = run_folder(source, depth, seed, condition)
        if not (folder / 'completed.json').exists():
            continue
        data_hash = hashlib.sha256(pilot.resolve(cfg['data']['path']).read_bytes()).hexdigest()
        manifest = validate_saved_data(source, source_cfg, data, data_hash)
        if scientific_configuration(manifest['configuration']) != scientific_configuration(cfg):
            raise ValueError(f'Incompatible advertised baseline source: {source}')
        record = json.loads((folder / 'completed.json').read_text(encoding='utf-8'))
        validate_completed(folder, record, manifest['fingerprint'], cfg, depth, seed, condition)
        checkpoint = pilot.load_checkpoint(folder / 'checkpoint.pkl')
        initial = pilot.initialise_parameters(depth, cfg['model']['n_qubits'], seed, cfg['model']['initialisation_variance'])
        with np.load(folder / 'initial_weights.npz', allow_pickle=False) as stored:
            if not np.array_equal(stored['weights'], initial):
                raise ValueError(f'Baseline initialisation mismatch: {folder}')
        with np.load(folder / 'final_weights.npz', allow_pickle=False) as stored:
            if not np.array_equal(stored['weights'], checkpoint['parameters']):
                raise ValueError(f'Baseline final weights/checkpoint mismatch: {folder}')
        target = cfg['training']['epochs']
        if (checkpoint['completed_epoch'] != target or checkpoint['history']['train_epoch'] != list(range(target+1))
                or len(checkpoint['history']['epoch_time_seconds']) != target):
            raise ValueError(f'Incomplete baseline history: {folder}')
        with np.load(folder / 'selected_weights.npz', allow_pickle=False) as selected:
            if int(selected['epoch']) != record['selected_epoch']:
                raise ValueError(f'Baseline selected epoch mismatch: {folder}')
            with np.load(folder / 'snapshots' / f"epoch_{record['selected_epoch']:04d}.npz", allow_pickle=False) as snapshot:
                if not np.array_equal(selected['weights'], snapshot['weights']):
                    raise ValueError(f'Baseline selected weights/snapshot mismatch: {folder}')
        optimiser = pilot.create_optimiser(cfg['training']['optimiser'], float(cfg['training']['learning_rate']))
        if type(checkpoint['optimiser']) is not type(optimiser) or checkpoint['optimiser'].stepsize != optimiser.stepsize:
            raise ValueError(f'Baseline optimiser mismatch: {folder}')
        if cfg['training']['optimiser'].lower() == 'adam' and checkpoint['optimiser'].accumulation['t'] != target:
            raise ValueError(f'Baseline Adam state mismatch: {folder}')
        return folder
    return None


def reuse_baseline(cfg, data, output, depth, seed, condition, fingerprint):
    destination = run_folder(output, depth, seed, condition)
    if destination.exists():
        return
    source = find_baseline(cfg, data, depth, seed)
    if source is None:
        return  # Fresh baseline is trained normally; later strengths can reuse it.
    source_record = json.loads((source / 'completed.json').read_text(encoding='utf-8'))
    source_manifest = json.loads((source.parents[2] / 'experiment_manifest.json').read_text(encoding='utf-8'))
    provenance = {'source_output_directory': source_manifest['configuration']['experiment']['output_directory'],
        'source_run_relative_path': str(source.relative_to(source.parents[2])),
        'source_fingerprint': source_record['config_fingerprint'],
        'source_checkpoint_sha256': hashlib.sha256((source / 'checkpoint.pkl').read_bytes()).hexdigest(),
        'source_training_runtime_seconds': source_record.get('baseline_reuse', {}).get('source_training_runtime_seconds', source_record['training_runtime_seconds']),
        'note': 'Validated equivalent noiseless reference; artifacts copied without optimisation. Source left unchanged.'}
    destination.parent.mkdir(parents=True, exist_ok=True)
    staged = destination.parent / f'.baseline_reuse_{uuid4().hex}'
    try:
        shutil.copytree(source, staged, ignore=shutil.ignore_patterns('completed.json', 'metadata.json', 'failure.json'))
        record = {**source_record, 'config_fingerprint': fingerprint, 'run_directory': str(destination.resolve()),
                  'baseline_reuse': provenance, 'training_runtime_seconds': 0.0,
                  'original_training_runtime_seconds': 0.0, 'continuation_training_runtime_seconds': 0.0,
                  'session_training_runtime_seconds': 0.0, 'recovered_epoch_training_seconds': 0.0,
                  'post_training_monitoring_seconds': 0.0, 'final_evaluation_seconds': 0.0, 'total_runtime_seconds': 0.0,
                  'timing_note': 'No new simulation; recorded history/diagnostics are inherited source measurements. Historical runtime is in baseline_reuse.'}
        pilot.atomic_json(staged / 'baseline_reuse.json', provenance)
        pilot.atomic_json(staged / 'metadata.json', {k:v for k,v in record.items() if k != 'rows'})
        pilot.atomic_json(staged / 'completed.json', record)
        staged.rename(destination)
    finally:
        if staged.exists():
            shutil.rmtree(staged)
    print(f'Reused validated noiseless baseline: depth={depth}, seed={seed}; source={source}', flush=True)


def print_remaining_time(configurations):
    """Estimate uncompleted work from persisted epoch timings, excluding sleep spikes.

    Estimates cover all configs on this invocation, not other devices. Channel/
    depth-specific costs are used when available; unknown costs stay explicit.
    """
    rates, overheads, remaining = {}, {}, []
    completed, reusable = 0, 0
    seen_baselines = set()
    for cfg in configurations:
        output = pilot.resolve(cfg['experiment']['output_directory'])
        source_output = pilot.resolve(cfg['experiment']['resume_source_directory']) if is_noiseless_continuation(cfg) else None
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
                    elif source_output is not None:
                        source_folder = run_folder(source_output, depth, seed, condition)
                        if (source_folder / 'checkpoint.pkl').exists():
                            checkpoint = pilot.load_checkpoint(source_folder / 'checkpoint.pkl')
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
                        baseline_key = (json.dumps(scientific_configuration(cfg), sort_keys=True), depth, seed)
                        reuse_key = (str(output.resolve()), depth, seed)
                        if not is_noiseless_continuation(cfg) and condition['type'] == 'none' and not folder.exists() and (reuse_key in BASELINE_REUSE_KEYS or baseline_key in seen_baselines):
                            reusable += 1
                        else:
                            remaining.append((key, max(0, cfg['training']['epochs'] - done)))
                    if condition['type'] == 'none':
                        seen_baselines.add((json.dumps(scientific_configuration(cfg), sort_keys=True), depth, seed))
    if reusable:
        print(f'{reusable} pending reference copies excluded from training ETA (validated/planned baseline reuse).', flush=True)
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
    parser.add_argument('--config', type=Path, help='Run one config instead of discovering strengths.')
    parser.add_argument('--subset', type=int, help='Run this subset across every configured strength.')
    parser.add_argument('--strengths', '--strength', nargs='+', type=parse_strength,
                        help='Run only these configured noise strengths, e.g. --subset 1 --strengths 0.015 0.04. Default: all.')
    parser.add_argument('--noiseless-continuation', action='store_true', help='Run only the separate noiseless continuation configs; optionally select --subset.')
    parser.add_argument('--dry-run', action='store_true', help='Validate and display the queue without writing any results.')
    parser.add_argument('--prepare-only', action='store_true', help='Validate/save preprocessing without training or copying baselines.')
    args = parser.parse_args()
    if sum(x is not None for x in (args.config, args.config_path, args.subset)) > 1:
        parser.error('Choose only one of --subset, --config or a positional config path.')
    if args.subset is not None and args.subset < 0:
        parser.error('--subset must be nonnegative.')
    if args.dry_run and args.prepare_only:
        parser.error('--dry-run and --prepare-only are separate modes.')
    chosen = args.config or args.config_path
    if args.strengths and (chosen or args.noiseless_continuation):
        parser.error('--strengths selects noise-sweep configs; use it with --subset or alone, not --config or --noiseless-continuation.')
    discovered = [] if args.noiseless_continuation else discover_configurations(CONFIG_ROOT)
    if chosen:
        paths = [pilot.resolve(chosen)]
    elif args.noiseless_continuation:
        paths = continuation_paths(args.subset)
    else:
        try:
            paths = select_configurations(discovered, args.subset, args.strengths)
        except ValueError as exc:
            parser.error(str(exc))
    configurations = [read_configuration(path) for path in paths]
    if args.noiseless_continuation and not all(is_noiseless_continuation(c) for c in configurations):
        parser.error('--noiseless-continuation requires noiseless-only configs with resume_source_directory.')
    validate_queue(configurations)
    global BASELINE_CONFIGURATIONS, BASELINE_REUSE_KEYS
    BASELINE_REUSE_KEYS = set()
    BASELINE_CONFIGURATIONS = configurations + [c for _, _, _, c in discovered]
    prepared = []
    print('DISCOVERED EXECUTION QUEUE (numeric strength order within each subset)', flush=True)
    for path, cfg in zip(paths, configurations):
        data, data_hash = prepare_pca_htru_data(cfg['data'])
        fingerprint, states = inspect_experiment(cfg, data, data_hash)
        continuation = is_noiseless_continuation(cfg)
        source_info = None
        if continuation:
            output = pilot.resolve(cfg['experiment']['output_directory'])
            if not output.exists():
                source_info = pilot.prepare_continuation(cfg, output, fingerprint,
                    expected_data=data, data_fingerprint=data_hash, dry_run=True)
            else:
                manifest = json.loads((output / 'experiment_manifest.json').read_text(encoding='utf-8'))
                source_info = manifest['continuation']
        counts = {name: states.count(name) for name in ('complete', 'resume', 'pending')}
        reuse = 0
        for depth in cfg['model']['depths']:
            for seed in cfg['model']['seeds']:
                condition = next(c for c in cfg['noise']['conditions'] if c['type'] == 'none')
                folder = run_folder(pilot.resolve(cfg['experiment']['output_directory']), depth, seed, condition)
                if not continuation and not folder.exists() and find_baseline(cfg, data, depth, seed):
                    reuse += 1
                    BASELINE_REUSE_KEYS.add((str(pilot.resolve(cfg['experiment']['output_directory']).resolve()), depth, seed))
        strength = strength_of(cfg)
        label = 'COMPLETE - SKIP' if counts['complete'] == len(states) else ('PARTIAL' if counts['resume'] or counts['complete'] else 'PENDING')
        print(f"Split {cfg['data']['split_seed']}, strength {strength}: {label}; {counts['complete']}/{len(states)} complete, {counts['resume']} resumable, {reuse} baselines reusable now.\n  Config: {path}\n  Output: {cfg['experiment']['output_directory']}", flush=True)
        if source_info:
            source_epoch = source_info['source_epoch']
            print(f"  NOISELESS CONTINUATION: {len(states)} models; source epoch {source_epoch}; target epoch {cfg['training']['epochs']}; only epochs {source_epoch+1}-{cfg['training']['epochs']} remain for unstarted models. Existing destination checkpoints take precedence.", flush=True)
        if counts['complete'] and not cfg['experiment']['skip_completed_runs']:
            raise ValueError('Completed models exist but skip_completed_runs is false; choose a new output directory.')
        prepared.append((cfg, data, data_hash, counts['complete'] == len(states)))
    if args.dry_run:
        if any(is_noiseless_continuation(c) for c in configurations):
            print_remaining_time(configurations)
        print('DRY RUN COMPLETE: no files created, no baseline copies, no training.', flush=True)
        return
    for cfg, data, data_hash, complete in prepared:
        if complete and not args.prepare_only:
            print(f"Strength {strength_of(cfg)}, split {cfg['data']['split_seed']}: already complete; skipping entire experiment.", flush=True)
            continue
        run_configuration(cfg, args.prepare_only, configurations)
    if not args.prepare_only:
        print('\nALL REQUESTED SIMULATIONS COMPLETE. USB: copy each ENTIRE folder below.', flush=True)
        for cfg in configurations:
            output = pilot.resolve(cfg['experiment']['output_directory']).resolve()
            destination = output.relative_to(ROOT) if output.is_relative_to(ROOT) else output
            print(f'\nSource: {output}\nLaptop destination: {destination}\nInclude manifest, fixed_split.npz, all depth_* folders, baseline provenance and CSV tables. Reused baselines are self-contained copies.', flush=True)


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
       progress_callback=lambda: print_remaining_time(configurations),
       baseline_provider=None if is_noiseless_continuation(cfg) else reuse_baseline)


if __name__ == '__main__':
    main()
