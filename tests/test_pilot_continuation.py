"""Continuation equivalence, source preservation and recovery on tiny circuits."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("pilot_runner", ROOT / "experiments/06_pilot_noise_investigation.py")
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


def fingerprint(cfg, raw):
    settings = copy.deepcopy(cfg)
    settings['experiment'].pop('skip_completed_runs', None)
    return hashlib.sha256((json.dumps(settings, sort_keys=True)
        + hashlib.sha256(raw.read_bytes()).hexdigest()).encode()).hexdigest()


@pytest.fixture
def source(tmp_path, monkeypatch):
    cfg = yaml.safe_load((ROOT / 'configs/experiments/06_extended_epoch_investigation.yaml').read_text())
    cfg['experiment'] = {'name': 'tiny', 'output_directory': str(tmp_path / 'source'), 'skip_completed_runs': True}
    cfg['model'].update(n_qubits=2, depths=[2], seeds=[0])
    cfg['training'].update(epochs=2, evaluation_every=1, checkpoint_every=1, verbose=False)
    cfg['data'].update(train_size=4, validation_size=4, test_size=4)
    raw = tmp_path / 'raw.csv'
    raw.write_text('test source data')
    cfg['data']['path'] = str(raw)
    data = {}
    for split in ['train', 'validation', 'test']:
        data[f'x_{split}'] = np.array([[.2, -.3], [.8, .1], [-.5, .9], [.4, .7]])
        data[f'y_{split}'] = np.array([0, 1, 0, 1])
    monkeypatch.setattr(runner, 'prepare_split', lambda _: data)
    output = Path(cfg['experiment']['output_directory'])
    output.mkdir()
    fp = fingerprint(cfg, raw)
    runner.atomic_npz(output / 'fixed_split.npz', **data)
    runner.atomic_json(output / 'experiment_manifest.json', {'configuration': cfg, 'fingerprint': fp})
    for condition in cfg['noise']['conditions']:
        runner.run_one(cfg, data, output, 2, 0, condition, fp)
    extended = copy.deepcopy(cfg)
    extended['experiment'].update(name='continued', output_directory=str(tmp_path / 'continued'),
                                  resume_source_directory=str(output))
    extended['training']['epochs'] = 4
    return cfg, extended, data, raw


def test_continuation_matches_uninterrupted_and_recovers(source, monkeypatch):
    cfg, extended, data, raw = source
    original = Path(cfg['experiment']['output_directory'])
    before = {str(p.relative_to(original)): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in original.rglob('*') if p.is_file()}
    output = Path(extended['experiment']['output_directory'])
    fp = fingerprint(extended, raw)
    runner.prepare_continuation(extended, output, fp, raw)
    uninterrupted = copy.deepcopy(cfg)
    uninterrupted['training']['epochs'] = 4
    full = output.parent / 'uninterrupted'
    for condition in extended['noise']['conditions']:
        actual = runner.run_one(extended, data, output, 2, 0, condition, fp)
        expected = runner.run_one(uninterrupted, data, full, 2, 0, condition, 'test')
        folder = output / 'depth_2/seed_0' / runner.condition_id(condition)
        ref_folder = full / 'depth_2/seed_0' / runner.condition_id(condition)
        with np.load(folder / 'final_weights.npz') as a, np.load(ref_folder / 'final_weights.npz') as b:
            np.testing.assert_allclose(a['weights'], b['weights'], atol=1e-12, rtol=0)
        history = json.loads((folder / 'training_history.json').read_text())
        assert history['train_epoch'] == list(range(5))
        assert history['validation_epoch'] == list(range(5))
        monitoring = runner.pd.read_csv(folder / 'monitoring.csv')
        assert sorted(monitoring.epoch.unique()) == list(range(5))
        assert not monitoring.duplicated(['epoch', 'split', 'evaluation_condition']).any()
        assert actual['source_epoch'] == 2 and actual['epochs_completed'] == 4
        assert actual['training_runtime_seconds'] > actual['original_training_runtime_seconds']
        assert actual['selected_epoch'] == expected['selected_epoch']
        # Simulate failure after training, before final completion marker.
        (folder / 'completed.json').unlink()
        with monkeypatch.context() as patch:
            patch.setattr(runner, 'train', lambda **kwargs: pytest.fail('Recovery repeated training'))
            recovered = runner.run_one(extended, data, output, 2, 0, condition, fp)
        assert recovered['session_training_runtime_seconds'] == 0
        assert recovered['training_runtime_seconds'] == actual['training_runtime_seconds']
        assert runner.run_one(extended, data, output, 2, 0, condition, fp)['epochs_completed'] == 4
    after = {str(p.relative_to(original)): hashlib.sha256(p.read_bytes()).hexdigest()
             for p in original.rglob('*') if p.is_file()}
    assert before == after


@pytest.mark.parametrize('change', ['learning_rate', 'data', 'checkpoint'])
def test_invalid_source_rejected_before_destination_creation(source, change):
    cfg, extended, data, raw = source
    if change == 'learning_rate':
        extended['training']['learning_rate'] = .03
    elif change == 'data':
        raw.write_text('changed raw data')
    else:
        folder = Path(cfg['experiment']['output_directory']) / 'depth_2/seed_0' / runner.condition_id(cfg['noise']['conditions'][0])
        with np.load(folder / 'final_weights.npz') as saved:
            weights = saved['weights'].copy()
        runner.atomic_npz(folder / 'final_weights.npz', weights=weights + .1)
    output = Path(extended['experiment']['output_directory'])
    with pytest.raises(ValueError):
        runner.prepare_continuation(extended, output, fingerprint(extended, raw), raw)
    assert not output.exists()


def test_mid_training_interruption_resumes_and_retains_old_selection(source, monkeypatch):
    cfg, extended, data, raw = source
    output = Path(extended['experiment']['output_directory'])
    fp = fingerprint(extended, raw)
    runner.prepare_continuation(extended, output, fp, raw)
    condition = extended['noise']['conditions'][0]
    folder = output / 'depth_2/seed_0' / runner.condition_id(condition)
    # Force an earlier cached clean checkpoint to be the validation optimum.
    cached_path = folder / 'monitoring_predictions.npz'
    with np.load(cached_path) as saved:
        cached = {key: saved[key].copy() for key in saved.files}
    cached['epoch_0__clean__validation'] = 2 * data['y_validation'] - 1
    runner.atomic_npz(cached_path, **cached)
    real_train = runner.train

    def interrupt_after_checkpoint(**kwargs):
        kwargs['epochs'] = 3
        real_train(**kwargs)
        raise RuntimeError('simulated interruption at epoch 3')

    with monkeypatch.context() as patch:
        patch.setattr(runner, 'train', interrupt_after_checkpoint)
        with pytest.raises(RuntimeError, match='simulated interruption'):
            runner.run_one(extended, data, output, 2, 0, condition, fp)
    result = runner.run_one(extended, data, output, 2, 0, condition, fp)
    assert result['resumed_from_epoch'] == 3
    assert result['selected_epoch'] == 0
    assert result['recovered_epoch_training_seconds'] > 0
    history = json.loads((folder / 'training_history.json').read_text())
    assert history['train_epoch'] == list(range(5))
    with np.load(folder / 'selected_weights.npz') as selected, np.load(folder / 'snapshots/epoch_0000.npz') as old:
        np.testing.assert_array_equal(selected['weights'], old['weights'])
    uninterrupted = copy.deepcopy(cfg)
    uninterrupted['training']['epochs'] = 4
    ref = output.parent / 'reference'
    runner.run_one(uninterrupted, data, ref, 2, 0, condition, 'test')
    with np.load(folder / 'final_weights.npz') as a, np.load(ref / 'depth_2/seed_0' / runner.condition_id(condition) / 'final_weights.npz') as b:
        np.testing.assert_allclose(a['weights'], b['weights'], atol=1e-12, rtol=0)
