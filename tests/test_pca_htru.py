"""Training-only PCA, shared runner integration and executable analysis cells."""
import copy
import importlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
runner = importlib.import_module('experiments.06_pilot_pca_htru')


@pytest.fixture
def cfg(tmp_path):
    cfg = yaml.safe_load((ROOT / 'configs/experiments/06_pilot_pca_htru.yaml').read_text())
    rng = np.random.default_rng(123)
    x = rng.normal(size=(400, 8)) * np.arange(1, 9)
    y = np.tile([0] * 9 + [1], 40)
    source = tmp_path / 'htru.csv'
    pd.DataFrame(np.column_stack([x, y])).to_csv(source, index=False, header=False)
    cfg['data']['path'] = str(source)
    cfg['experiment']['output_directory'] = str(tmp_path / 'results')
    cfg['model'].update(depths=[1], seeds=[0])
    cfg['training'].update(epochs=1, evaluation_every=1, checkpoint_every=1, verbose=False)
    return cfg


def test_pca_fits_training_only_and_preserves_original_split(cfg):
    data, identity = runner.prepare_pca_htru_data(cfg['data'])
    original = runner.pilot.prepare_split(cfg['data'])
    scaler = StandardScaler().fit(data['raw_train'])
    pca = PCA(n_components=4, svd_solver='full').fit(scaler.transform(data['raw_train']))
    component_scaler = StandardScaler().fit(pca.transform(scaler.transform(data['raw_train'])))
    for name in ('train', 'validation', 'test'):
        np.testing.assert_array_equal(data[f'{name}_indices'], original[f'{name}_indices'])
        np.testing.assert_array_equal(data[f'y_{name}'], original[f'y_{name}'])
        z = component_scaler.transform(pca.transform(scaler.transform(data[f'raw_{name}'])))
        np.testing.assert_allclose(data[f'x_{name}'], np.clip(z, -3, 3) * np.pi / 3)
        assert data[f'x_{name}'].shape[1] == 4
    # Arbitrarily alter held-out features; training transforms must stay unchanged.
    frame = pd.read_csv(cfg['data']['path'], header=None)
    frame.iloc[np.r_[data['validation_indices'], data['test_indices']], :8] += 1000
    frame.to_csv(cfg['data']['path'], index=False, header=False)
    changed, changed_identity = runner.prepare_pca_htru_data(cfg['data'])
    assert changed_identity != identity
    for key in ('scaler_mean', 'scaler_scale', 'pca_components', 'pca_mean',
                'component_scaler_mean', 'component_scaler_scale', 'x_train'):
        np.testing.assert_allclose(data[key], changed[key], atol=1e-12)


def test_invalid_pca_dimension(cfg):
    cfg['data']['pca_components'] = 3
    with pytest.raises(ValueError, match='exactly four'):
        runner.prepare_pca_htru_data(cfg['data'])


def test_runner_resume_continuation_and_notebook(cfg, tmp_path, monkeypatch):
    path = tmp_path / 'config.yaml'
    def run(config, *extra):
        path.write_text(yaml.safe_dump(config))
        monkeypatch.setattr(sys, 'argv', ['pca', '--config', str(path), *extra])
        runner.main()
    run(cfg, '--prepare-only')
    output = Path(cfg['experiment']['output_directory'])
    assert not list(output.rglob('completed.json'))
    run(cfg)
    markers = list(output.rglob('completed.json'))
    assert len(markers) == 3
    before = {str(p): p.read_bytes() for p in markers}
    run(cfg)
    assert before == {str(p): p.read_bytes() for p in markers}
    changed = copy.deepcopy(cfg)
    changed['training']['epochs'] = 2
    with pytest.raises(ValueError, match='Settings other than seeds changed'):
        run(changed)
    changed['experiment'].update(output_directory=str(tmp_path / 'continued'),
                                 resume_source_directory=str(output))
    run(changed)
    destination = Path(changed['experiment']['output_directory'])
    for marker in destination.rglob('completed.json'):
        record = json.loads(marker.read_text())
        assert record['epochs_completed'] == 2
        assert record['source_epoch'] == 1
        checkpoint = runner.pilot.load_checkpoint(marker.parent / 'checkpoint.pkl')
        assert checkpoint['history']['train_epoch'] == [0, 1, 2]
        assert checkpoint['optimiser'].accumulation['t'] == 2
    assert before == {str(p): p.read_bytes() for p in markers}

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    monkeypatch.setattr(plt, 'show', lambda: plt.close('all'))
    nb = json.loads((ROOT / 'analysis/06_pilot_pca_htru.ipynb').read_text(encoding='utf-8'))
    namespace = {}
    for cell in nb['cells']:
        if cell['cell_type'] != 'code':
            continue
        source = ''.join(cell['source'])
        if 'ROOT_OVERRIDE = None' in source:
            source = source.replace('ROOT_OVERRIDE = None', f'ROOT_OVERRIDE = {str(ROOT)!r}')
            source = source.replace('Path("experiments/results/06_pilot_pca_htru")', f'Path({str(destination)!r})')
        exec(compile(source, '<PCA notebook cell>', 'exec'), namespace)
    trajectories = namespace['test_trajectories']
    assert len(trajectories) == 9  # Three conditions, epochs 0/1/2.
    assert set(trajectories.epoch) == {0, 1, 2}
    assert len(namespace['trainability_summary']) == 3
