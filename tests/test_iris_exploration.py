"""Binary Iris extraction, leakage-free preprocessing and runner integration."""
import copy
import hashlib
import importlib
import json
from pathlib import Path
import sys

import numpy as np
import pytest
from sklearn.datasets import load_iris
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
iris_runner = importlib.import_module('experiments.06_iris_exploration')


@pytest.fixture
def cfg():
    return yaml.safe_load((ROOT / 'configs/experiments/06_iris_exploration.yaml').read_text())


def test_binary_iris_preprocessing_and_reproducibility(cfg):
    data, fingerprint = iris_runner.prepare_iris_data(cfg['data'])
    repeat, repeat_fingerprint = iris_runner.prepare_iris_data(cfg['data'])
    assert fingerprint == repeat_fingerprint
    iris = load_iris()
    sets = []
    for split, size in [('train', 20), ('validation', 40), ('test', 40)]:
        indices = data[f'{split}_indices']
        assert len(indices) == size
        assert np.bincount(data[f'y_{split}']).tolist() == [size // 2, size // 2]
        assert np.isin(iris.target[indices], [1, 2]).all()
        np.testing.assert_array_equal(data[f'y_{split}'], (iris.target[indices] == 2).astype(int))
        np.testing.assert_array_equal(data[f'x_{split}'], repeat[f'x_{split}'])
        raw = iris.data[indices]
        angles = np.clip((raw - data['scaler_mean']) / data['scaler_scale'], -3, 3) * np.pi / 3
        np.testing.assert_allclose(data[f'x_{split}'], angles)
        assert np.abs(data[f'x_{split}']).max() <= np.pi
        sets.append(set(indices.tolist()))
    assert not (sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2])
    assert set.union(*sets) == set(range(50, 150))
    train = iris.data[data['train_indices']]
    np.testing.assert_allclose(data['scaler_mean'], train.mean(axis=0))
    np.testing.assert_allclose(data['scaler_scale'], train.std(axis=0))
    assert not np.allclose(data['scaler_mean'], iris.data[50:].mean(axis=0))


@pytest.mark.parametrize('change', ['species', 'total', 'odd'])
def test_invalid_iris_split_rejected(cfg, change):
    if change == 'species':cfg['data']['negative_class'] = 'setosa'
    elif change == 'total':cfg['data']['train_size'] = 10
    else:cfg['data'].update(train_size=21, validation_size=39)
    with pytest.raises(ValueError):iris_runner.prepare_iris_data(cfg['data'])


def test_runner_smoke_skip_seed_expansion_and_config_guard(cfg, tmp_path, monkeypatch):
    cfg['experiment']['output_directory'] = str(tmp_path / 'results')
    cfg['model'].update(depths=[1], seeds=[0])
    cfg['training'].update(epochs=1, evaluation_every=1, checkpoint_every=1, verbose=False)
    path = tmp_path / 'iris.yaml'

    def run(config, *extra):
        path.write_text(yaml.safe_dump(config))
        monkeypatch.setattr(sys, 'argv', ['iris', '--config', str(path), *extra])
        iris_runner.main()

    run(cfg, '--prepare-only')
    output = Path(cfg['experiment']['output_directory'])
    assert not list(output.rglob('completed.json'))
    run(cfg)
    markers = sorted(output.rglob('completed.json'))
    assert len(markers) == 3
    initial = []
    for marker in markers:
        payload = json.loads(marker.read_text())
        assert payload['epochs_completed'] == 1
        assert len(payload['rows']) == 6
        with np.load(marker.parent / 'initial_weights.npz') as saved:
            initial.append(saved['weights'].copy())
        assert (marker.parent / 'checkpoint.pkl').exists()
    assert all(np.array_equal(initial[0], weights) for weights in initial)
    before = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in markers}
    run(cfg)
    assert before == {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in markers}
    expanded = copy.deepcopy(cfg)
    expanded['model']['seeds'] = [0, 1]
    run(expanded)
    assert len(list(output.rglob('completed.json'))) == 6
    manifest = json.loads((output / 'experiment_manifest.json').read_text())
    assert manifest['registered_seeds'] == [0, 1]
    assert len(iris_runner.pilot.pd.read_csv(output / 'summary.csv')) == 36
    changed = copy.deepcopy(expanded)
    changed['training']['learning_rate'] = .03
    with pytest.raises(ValueError, match='Settings other than seeds changed'):
        run(changed)

    # Continue every condition with the complete Adam state, preserving the source.
    source_hashes = {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                     for p in output.rglob('*') if p.is_file()}
    continuation = copy.deepcopy(expanded)
    continuation['experiment'].update(output_directory=str(tmp_path / 'continued'),
                                      resume_source_directory=str(output))
    continuation['training']['epochs'] = 2
    run(continuation, '--prepare-only')
    destination = Path(continuation['experiment']['output_directory'])
    assert len(list(destination.rglob('source_completed.json'))) == 6
    assert not list(destination.rglob('completed.json'))
    run(continuation)
    for marker in destination.rglob('completed.json'):
        record = json.loads(marker.read_text())
        assert record['epochs_completed'] == 2
        assert record['resumed_from_epoch'] == 1
        checkpoint = iris_runner.pilot.load_checkpoint(marker.parent / 'checkpoint.pkl')
        assert checkpoint['history']['train_epoch'] == [0, 1, 2]
        assert checkpoint['optimiser'].accumulation['t'] == 2
    assert source_hashes == {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                             for p in output.rglob('*') if p.is_file()}
    uninterrupted = copy.deepcopy(expanded)
    uninterrupted['experiment']['output_directory'] = str(tmp_path / 'uninterrupted')
    uninterrupted['training']['epochs'] = 2
    run(uninterrupted)
    for marker in destination.rglob('completed.json'):
        relative = marker.parent.relative_to(destination)
        resumed = iris_runner.pilot.load_checkpoint(marker.parent / 'checkpoint.pkl')
        fresh = iris_runner.pilot.load_checkpoint(Path(uninterrupted['experiment']['output_directory'])
                                                  / relative / 'checkpoint.pkl')
        np.testing.assert_allclose(resumed['parameters'], fresh['parameters'], atol=1e-12, rtol=0)
