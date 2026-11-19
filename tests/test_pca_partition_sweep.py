"""Config dispatch, suspend-resistant ETA and portable combined analysis."""
import copy
import json
from pathlib import Path
import sys

import numpy as np
import yaml

from test_pca_htru import cfg, runner, ROOT


def test_default_dispatch_and_single_config(cfg, tmp_path, monkeypatch):
    paths = []
    catalog = tmp_path / 'configs'
    folder = catalog / '06_pca_htru_noise_0p01'
    folder.mkdir(parents=True)
    for i in range(4):
        config = copy.deepcopy(cfg)
        config['experiment']['output_directory'] = str(tmp_path / f'results_{i}')
        config['data']['split_seed'] = 43 + i
        path = folder / f'06_pca_htru_subset_{i}.yaml'
        path.write_text(yaml.safe_dump(config))
        paths.append(path)
    calls = []
    monkeypatch.setattr(runner, 'CONFIG_ROOT', catalog)
    monkeypatch.setattr(runner, 'run_configuration', lambda c, p, all_configs: calls.append(c['data']['split_seed']))
    monkeypatch.setattr(sys, 'argv', ['pca', '--prepare-only'])
    runner.main()
    assert calls == [43, 44, 45, 46]
    calls.clear()
    monkeypatch.setattr(sys, 'argv', ['pca', '--config', str(paths[2]), '--prepare-only'])
    runner.main()
    assert calls == [45]
    calls.clear()
    monkeypatch.setattr(sys, 'argv', ['pca', str(paths[1]), '--prepare-only'])
    runner.main()
    assert calls == [44]


def test_eta_excludes_suspension_and_accounts_remaining_epochs(cfg, capsys):
    cfg['training']['epochs'] = 400
    output = Path(cfg['experiment']['output_directory'])
    for condition in cfg['noise']['conditions']:
        folder = output / 'depth_1' / 'seed_0' / runner.pilot.condition_id(condition)
        folder.mkdir(parents=True)
        seconds = [2.0] * 200
        seconds[43] = 24000.0
        runner.pilot.atomic_json(folder / 'training_history.json', {
            'train_epoch': list(range(201)), 'epoch_time_seconds': seconds})
    runner.print_remaining_time([cfg])
    text = capsys.readouterr().out
    assert '3 remaining' in text
    assert '0.3 h' in text
    assert 'sleep spikes excluded' in text


def test_combined_notebook_two_partitions_and_both_test_circuits(cfg, tmp_path, monkeypatch):
    directories = []
    for split_seed in (43, 44):
        config = copy.deepcopy(cfg)
        config['data']['split_seed'] = split_seed
        directory = tmp_path / f'partition_{split_seed}'
        config['experiment']['output_directory'] = str(directory)
        path = tmp_path / f'{split_seed}.yaml'
        path.write_text(yaml.safe_dump(config))
        monkeypatch.setattr(sys, 'argv', ['pca', '--config', str(path)])
        runner.main()
        directories.append(directory)
    # Analysis must ignore obsolete absolute paths from a different device.
    for directory in directories:
        for marker in directory.rglob('completed.json'):
            payload = json.loads(marker.read_text())
            payload['run_directory'] = 'Z:/another-device/missing'
            runner.pilot.atomic_json(marker, payload)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    monkeypatch.setattr(plt, 'show', lambda: plt.close('all'))
    nb = json.loads((ROOT / 'analysis/strengths/06_pca_htru_noise_0p01.ipynb').read_text(encoding='utf-8'))
    namespace = {}
    for cell in nb['cells']:
        if cell['cell_type'] != 'code':
            continue
        source = ''.join(cell['source'])
        if 'ROOT_OVERRIDE = None' in source:
            source = source.replace('ROOT_OVERRIDE = None', f'ROOT_OVERRIDE = {str(ROOT)!r}')
            source = source.replace('SHOW_TEST = False', 'SHOW_TEST = True')
            source = source.replace('SHOW_NOISY_TEST = False', 'SHOW_NOISY_TEST = True')
            source = source.replace('PLOT_PER_SPLIT = True', 'PLOT_PER_SPLIT = False')
        exec(compile(source, '<partition notebook>', 'exec'), namespace)
        if 'RESULT_DIRECTORIES = ' in source:
            namespace['RESULT_DIRECTORIES'] = directories
            namespace['RESULTS'] = tmp_path / 'combined'
            namespace['display'] = lambda *a, **k: None
    assert namespace['runs'].split_seed.nunique() == 2
    assert len(namespace['runs']) == 6
    assert len(namespace['test_trajectories']) == 20
    assert set(namespace['three_case_test'].case) == set(namespace['CASE_ORDER'])
    assert set(namespace['across_partition_effects'].n_partitions) == {2}
    assert (namespace['improvement_counts'].n_pairs == 1).all()
    # Each cached test result must use its own partition's labels/features.
    for record in namespace['run_records']:
        for row in record['payload']['rows']:
            if row['split'] != 'test':
                continue
            matching = namespace['test_trajectories']
            matching = matching[(matching.split_seed == record['split_seed']) &
                (matching.depth == record['depth']) & (matching.seed == record['seed']) &
                (matching.condition == record['condition']) &
                (matching.epoch == record['payload']['selected_epoch']) &
                (matching.evaluation_condition == row['evaluation_condition'])]
            if len(matching):
                np.testing.assert_allclose(matching.mse.iloc[0], row['mse'], atol=1e-12)
