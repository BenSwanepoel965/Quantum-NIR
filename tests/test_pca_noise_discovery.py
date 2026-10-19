"""Dynamic strength queues, read-only planning and provenance-preserving reuse."""
import copy
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pytest
import yaml

from test_pca_htru import cfg, runner


def test_strength_filter_numeric_order_and_selected_subset(cfg, tmp_path):
    from decimal import Decimal
    for tag, value in [('0p01', .01), ('0p015', .015), ('0p04', .04), ('0p08', .08), ('0p5', .5)]:
        write_config(tmp_path, cfg, tag, value)
    write_config(tmp_path, cfg, '0p04', .04, subset=1)
    discovered = runner.discover_configurations(tmp_path)
    paths = runner.select_configurations(discovered, 0, ['0.5', '0.040', '.015', '.04'])
    assert [runner.strength_of(runner.read_configuration(p)) for p in paths] == [Decimal('.015'), Decimal('.04'), Decimal('.5')]
    assert len(runner.select_configurations(discovered, 1, ['.04'])) == 1
    with pytest.raises(ValueError, match='Unconfigured noise strengths'):
        runner.select_configurations(discovered, 0, ['.03'])
    with pytest.raises(ValueError, match='Missing subset YAMLs'):
        runner.select_configurations(discovered, 1, ['.04', '.08'])


@pytest.mark.parametrize('value', ['NaN', 'Infinity', '-.01', '0', '1.1', 'abc'])
def test_invalid_strengths_rejected(value):
    with pytest.raises(argparse.ArgumentTypeError):
        runner.parse_strength(value)


def test_strength_cli_filters_without_writing(cfg, tmp_path, monkeypatch, capsys):
    root = tmp_path / 'configs'
    for tag, value in [('0p01', .01), ('0p015', .015), ('0p04', .04), ('0p08', .08), ('0p5', .5)]:
        write_config(root, cfg, tag, value)
    monkeypatch.setattr(runner, 'CONFIG_ROOT', root)
    before = {str(p) for p in tmp_path.rglob('*')}
    monkeypatch.setattr(sys, 'argv', ['pca', '--subset', '0', '--strengths', '.5', '.015', '.04', '--dry-run'])
    runner.main()
    output = capsys.readouterr().out
    assert 'strength 0.015:' in output and 'strength 0.04:' in output and 'strength 0.5:' in output
    assert 'strength 0.01:' not in output and 'strength 0.08:' not in output
    assert output.index('strength 0.015:') < output.index('strength 0.04:') < output.index('strength 0.5:')
    assert {str(p) for p in tmp_path.rglob('*')} == before
    monkeypatch.setattr(sys, 'argv', ['pca', '--strength', '.04', '--dry-run'])
    runner.main()
    assert 'strength 0.04:' in capsys.readouterr().out


@pytest.mark.parametrize('selector', [['--config', 'example.yaml'], ['--noiseless-continuation']])
def test_strength_cli_rejects_conflicting_selector(selector, monkeypatch):
    monkeypatch.setattr(sys, 'argv', ['pca', *selector, '--strengths', '.04'])
    with pytest.raises(SystemExit) as exc:
        runner.main()
    assert exc.value.code == 2


def write_config(root, cfg, tag, value, subset=0):
    folder = root / f'06_pca_htru_noise_{tag}'
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f'06_pca_htru_subset_{subset}.yaml'
    config = copy.deepcopy(cfg)
    config['experiment'].update(name=f'{tag}_{subset}', output_directory=str(root.parent / 'outputs' / tag / str(subset)))
    config['data']['split_seed'] = 42 + subset
    for condition in config['noise']['conditions']:
        if condition['type'] != 'none':
            condition['strength'] = value
    path.write_text(yaml.safe_dump(config))
    return path, config


def test_discovery_order_future_strengths_and_missing_subset(cfg, tmp_path):
    root = tmp_path / 'configs'
    for tag, value in [('0p04', .04), ('0p005', .005), ('0p01', .01), ('0p001', .001)]:
        write_config(root, cfg, tag, value)
    (root / '06_pca_htru_noise_0p99').mkdir()  # Empty staging folder is not a job.
    discovered = runner.discover_configurations(root)
    paths = runner.select_configurations(discovered, 0)
    assert [float(runner.strength_of(runner.read_configuration(p))) for p in paths] == [.001, .005, .01, .04]
    write_config(root, cfg, '0p01', .01, subset=1)
    with pytest.raises(ValueError, match='Missing subset YAMLs'):
        runner.select_configurations(runner.discover_configurations(root), 1)
    write_config(root, cfg, '0p010', .01)
    with pytest.raises(ValueError, match='Duplicate subset/strength'):
        runner.discover_configurations(root)


def test_mismatched_strength_and_science_fail(cfg, tmp_path):
    path, config = write_config(tmp_path, cfg, '0p005', .02)
    with pytest.raises(ValueError, match='strength mismatch'):
        runner.discover_configurations(tmp_path)
    config['noise']['conditions'][1]['strength'] = .005
    config['noise']['conditions'][2]['strength'] = .005
    other = copy.deepcopy(config)
    other['experiment']['output_directory'] += '_other'
    for c in other['noise']['conditions']:
        if c['type'] != 'none': c['strength'] = .02
    other['training']['learning_rate'] = .03
    with pytest.raises(ValueError, match='Incompatible scientific settings'):
        runner.validate_queue([config, other])


def test_dry_run_creates_no_results(cfg, tmp_path, monkeypatch, capsys):
    root = tmp_path / 'configs'
    write_config(root, cfg, '0p005', .005)
    write_config(root, cfg, '0p01', .01)
    monkeypatch.setattr(runner, 'CONFIG_ROOT', root)
    before = {str(p) for p in tmp_path.rglob('*')}
    monkeypatch.setattr(sys, 'argv', ['pca', '--subset', '0', '--dry-run'])
    runner.main()
    assert {str(p) for p in tmp_path.rglob('*')} == before
    assert 'DRY RUN COMPLETE' in capsys.readouterr().out


def test_interrupted_checkpoint_continues_without_restarting(cfg, tmp_path, monkeypatch):
    cfg['training']['epochs'] = 2
    root = tmp_path / 'configs'
    path, config = write_config(root, cfg, '0p01', .01)
    monkeypatch.setattr(runner, 'CONFIG_ROOT', root)
    monkeypatch.setattr(sys, 'argv', ['pca', '--config', str(path)])
    original_train = runner.pilot.train
    def interrupt_after_checkpoint(*args, **kwargs):
        kwargs['epochs'] = 1
        original_train(*args, **kwargs)
        raise RuntimeError('simulated interruption after epoch 1')
    monkeypatch.setattr(runner.pilot, 'train', interrupt_after_checkpoint)
    with pytest.raises(RuntimeError, match='simulated interruption'):
        runner.main()
    baseline = next(Path(config['experiment']['output_directory']).glob('depth_*/seed_*/none*'))
    assert runner.pilot.load_checkpoint(baseline / 'checkpoint.pkl')['completed_epoch'] == 1
    resumed = []
    def track_resume(*args, **kwargs):
        if kwargs.get('resume_from'):
            resumed.append(runner.pilot.load_checkpoint(kwargs['resume_from'])['completed_epoch'])
        return original_train(*args, **kwargs)
    monkeypatch.setattr(runner.pilot, 'train', track_resume)
    runner.main()
    assert resumed == [1]
    final = runner.pilot.load_checkpoint(baseline / 'checkpoint.pkl')
    assert final['history']['train_epoch'] == [0, 1, 2]
    assert final['optimiser'].accumulation['t'] == 2


def test_reuse_is_validated_self_contained_and_source_unchanged(cfg, tmp_path, monkeypatch):
    root = tmp_path / 'configs'
    source_path, source_cfg = write_config(root, cfg, '0p01', .01)
    destination_path, destination_cfg = write_config(root, cfg, '0p02', .02)
    monkeypatch.setattr(runner, 'CONFIG_ROOT', root)
    monkeypatch.setattr(sys, 'argv', ['pca', '--config', str(source_path)])
    runner.main()
    source = Path(source_cfg['experiment']['output_directory'])
    original_hashes = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in source.rglob('*') if p.is_file()}
    calls = []
    original_train = runner.pilot.train
    def tracking_train(*args, **kwargs):
        calls.append(kwargs['model'])
        return original_train(*args, **kwargs)
    monkeypatch.setattr(runner.pilot, 'train', tracking_train)
    monkeypatch.setattr(sys, 'argv', ['pca', '--config', str(destination_path)])
    runner.main()
    assert len(calls) == 2  # Only AD and PD trained; no optimiser call for baseline.
    destination = Path(destination_cfg['experiment']['output_directory'])
    marker = next(destination.glob('depth_*/seed_*/none*/completed.json'))
    record = json.loads(marker.read_text())
    assert record['training_runtime_seconds'] == 0
    assert record['baseline_reuse']['source_fingerprint'] != record['config_fingerprint']
    assert (marker.parent / 'baseline_reuse.json').exists()
    assert (marker.parent / 'snapshots/epoch_0001.npz').exists()
    assert original_hashes == {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in source.rglob('*') if p.is_file()}
    # Complete strengths skip without invoking training again.
    calls.clear()
    monkeypatch.setattr(sys, 'argv', ['pca', '--subset', '0'])
    runner.main()
    assert not calls
    # Partial destination with a valid checkpoint resumes using the shared trainer.
    ad = next(destination.glob('depth_*/seed_*/amplitude*/completed.json'))
    ad.unlink()
    monkeypatch.setattr(sys, 'argv', ['pca', '--config', str(destination_path)])
    runner.main()
    assert ad.exists()
    assert calls == []  # Re-finalisation at the target epoch needs no optimiser steps.
    # A damaged advertised baseline is refused, never silently reused.
    source_baseline = next(source.glob('depth_*/seed_*/none*/initial_weights.npz'))
    with np.load(source_baseline) as stored: weights = stored['weights'].copy()
    runner.pilot.atomic_npz(source_baseline, weights=weights + .1)
    new_path, new_cfg = write_config(root, cfg, '0p04', .04)
    data, _ = runner.prepare_pca_htru_data(new_cfg['data'])
    monkeypatch.setattr(runner, 'BASELINE_CONFIGURATIONS', [source_cfg])
    with pytest.raises(ValueError, match='initialisation mismatch'):
        runner.find_baseline(new_cfg, data, 1, 0)
