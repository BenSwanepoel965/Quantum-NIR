"""Clean-only condition subsets, exact continuation, recovery and notebook checks."""
import copy
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pytest
import yaml

from test_pca_htru import cfg, runner, ROOT


def test_noiseless_continuation_end_to_end(cfg, tmp_path, monkeypatch, capsys):
    cfg['training']['epochs'] = 1
    path = tmp_path / 'config.yaml'
    def run(config, *extra):
        path.write_text(yaml.safe_dump(config))
        monkeypatch.setattr(sys, 'argv', ['pca', '--config', str(path), *extra])
        runner.main()
    run(cfg)
    source = Path(cfg['experiment']['output_directory'])
    before = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in source.rglob('*') if p.is_file()}
    extended = copy.deepcopy(cfg)
    extended['experiment'].update(output_directory=str(tmp_path / 'continued'), resume_source_directory=str(source))
    extended['noise']['conditions'] = [cfg['noise']['conditions'][0]]
    extended['training']['epochs'] = 3
    destination = Path(extended['experiment']['output_directory'])
    run(extended, '--dry-run')
    assert not destination.exists()
    assert 'only epochs 2-3 remain' in capsys.readouterr().out
    run(extended, '--prepare-only')
    assert len(list(destination.rglob('checkpoint.pkl'))) == 1
    assert not list(destination.rglob('completed.json'))
    baseline = next(destination.glob('depth_*/seed_*/*'))
    assert baseline.name.startswith('none')
    checkpoint = runner.pilot.load_checkpoint(baseline / 'checkpoint.pkl')
    assert checkpoint['completed_epoch'] == 1
    original_train = runner.pilot.train
    def interrupt(**kwargs):
        kwargs['epochs'] = 2
        original_train(**kwargs)
        raise RuntimeError('interrupted at 2')
    with monkeypatch.context() as patch:
        patch.setattr(runner.pilot, 'train', interrupt)
        with pytest.raises(RuntimeError, match='interrupted at 2'):
            run(extended)
    run(extended)
    final = runner.pilot.load_checkpoint(baseline / 'checkpoint.pkl')
    assert final['completed_epoch'] == 3
    assert final['history']['train_epoch'] == [0, 1, 2, 3]
    assert final['optimiser'].accumulation['t'] == 3
    record = json.loads((baseline / 'completed.json').read_text())
    assert record['source_epoch'] == 1
    assert record['resumed_from_epoch'] == 2
    # Compare with a genuinely uninterrupted three-epoch clean run.
    fresh = copy.deepcopy(extended)
    fresh['experiment'].pop('resume_source_directory')
    fresh['experiment']['output_directory'] = str(tmp_path / 'fresh')
    run(fresh)
    reference = next(Path(fresh['experiment']['output_directory']).rglob('checkpoint.pkl'))
    np.testing.assert_allclose(final['parameters'], runner.pilot.load_checkpoint(reference)['parameters'], rtol=0, atol=1e-12)
    run(extended)  # Completed continuation skips.
    assert before == {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in source.rglob('*') if p.is_file()}

    # Execute the analysis on the completed tiny continuation, including noisy references.
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    monkeypatch.setattr(plt, 'show', lambda: plt.close('all'))
    nb = json.loads((ROOT / 'analysis/06_pca_htru_noiseless_epochs_400.ipynb').read_text(encoding='utf-8'))
    namespace = {}
    for cell in nb['cells']:
        if cell['cell_type'] != 'code':
            continue
        code = ''.join(cell['source'])
        if 'ROOT_OVERRIDE=None' in code:
            code = code.replace('ROOT_OVERRIDE=None', f'ROOT_OVERRIDE={str(ROOT)!r}')
            code = code.replace('BUDGETS=[200,300,400]', 'BUDGETS=[1,2,3]')
        if code.startswith('noisy_rows='):
            # Simulate the normal strength directory layout via the source folder.
            code = code.replace('root=ROOT/"experiments/results"/f"06_pca_htru_noise_{tag}"/f"subset_{ss-42}_split_{ss}"', f'root=Path({str(source)!r})')
        exec(compile(code, '<continuation notebook>', 'exec'), namespace)
        if 'RESULT_DIRECTORIES=' in code:
            namespace['RESULT_DIRECTORIES'] = [destination]
            namespace['RESULTS'] = destination
            namespace['display'] = lambda *a, **k: None
    assert len(namespace['records']) == 1
    assert set(namespace['budget_summary'].budget) == {1, 2, 3}
    assert len(namespace['catchup']) == 12


def test_continuation_subset_rejects_science_and_new_conditions(cfg, tmp_path, monkeypatch):
    path = tmp_path / 'source.yaml'
    path.write_text(yaml.safe_dump(cfg))
    monkeypatch.setattr(sys, 'argv', ['pca', '--config', str(path)])
    runner.main()
    data, data_hash = runner.prepare_pca_htru_data(cfg['data'])
    extended = copy.deepcopy(cfg)
    extended['experiment'].update(output_directory=str(tmp_path / 'extended'), resume_source_directory=cfg['experiment']['output_directory'])
    extended['training']['epochs'] = 2
    extended['noise']['conditions'] = [cfg['noise']['conditions'][0]]
    extended['training']['learning_rate'] = .03
    with pytest.raises(ValueError, match='preserve all scientific'):
        runner.pilot.prepare_continuation(extended, Path(extended['experiment']['output_directory']), 'unused', expected_data=data, data_fingerprint=data_hash, dry_run=True)
    extended['training']['learning_rate'] = cfg['training']['learning_rate']
    extended['noise']['conditions'].append({'type':'amplitude_damping','strength':.04,'location':'after_gate'})
    with pytest.raises(ValueError, match='exact subset'):
        runner.pilot.prepare_continuation(extended, Path(extended['experiment']['output_directory']), 'unused', expected_data=data, data_fingerprint=data_hash, dry_run=True)
    assert not Path(extended['experiment']['output_directory']).exists()


def test_continuation_dispatch_is_separate(cfg, tmp_path, monkeypatch):
    root = tmp_path / 'continuation_configs'
    root.mkdir()
    for i in range(2):
        config = copy.deepcopy(cfg)
        config['data']['split_seed'] = 42 + i
        config['experiment']['resume_source_directory'] = str(tmp_path / f'source_{i}')
        config['noise']['conditions'] = [config['noise']['conditions'][0]]
        (root / f'06_pca_htru_subset_{i}.yaml').write_text(yaml.safe_dump(config))
    monkeypatch.setattr(runner, 'CONTINUATION_CONFIG_ROOT', root)
    assert len(runner.continuation_paths()) == 2
    assert len(runner.continuation_paths(1)) == 1
    assert runner.is_noiseless_continuation(runner.read_configuration(runner.continuation_paths(1)[0]))
    # The noise-strength discovery glob does not include noiseless continuation folders.
    assert not runner.discover_configurations(tmp_path)
