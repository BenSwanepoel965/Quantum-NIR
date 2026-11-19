"""Extreme-strength execution and analysis with absent future collections."""
import copy
import json
from pathlib import Path
import sys

import yaml

from test_pca_htru import cfg, runner, ROOT


def test_extreme_strength_and_analysis_notebooks(cfg, tmp_path, monkeypatch):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    monkeypatch.setattr(plt, 'show', lambda: plt.close('all'))
    config_root = tmp_path / 'configs'
    result_root = tmp_path / 'results'
    for value, tag in [(.01, '0p01'), (.5, '0p5')]:
        config = copy.deepcopy(cfg)
        config['experiment'].update(name=f'stress_{tag}', output_directory=str(
            result_root / f'06_pca_htru_noise_{tag}' / 'subset_0_split_42'))
        for condition in config['noise']['conditions']:
            if condition['type'] != 'none':
                condition['strength'] = value
        folder = config_root / f'06_pca_htru_noise_{tag}'
        folder.mkdir(parents=True)
        (folder / '06_pca_htru_subset_0.yaml').write_text(yaml.safe_dump(config))
    monkeypatch.setattr(runner, 'CONFIG_ROOT', config_root)
    monkeypatch.setattr(sys, 'argv', ['pca', '--subset', '0', '--strengths', '.01', '.5'])
    runner.main()
    assert len(list(result_root.rglob('completed.json'))) == 6
    extreme = result_root / '06_pca_htru_noise_0p5' / 'subset_0_split_42'
    for marker in extreme.rglob('completed.json'):
        record = json.loads(marker.read_text())
        assert record['epochs_completed'] == 1
        if record['noise']['type'] != 'none':
            assert record['noise']['strength'] == .5

    # Resolve the repository correctly when kernels start beside the moved notebooks.
    monkeypatch.chdir(ROOT / "analysis" / "strengths")
    # Execute every analysis cell, without writing scores/exports or running training.
    for name in ['06_pca_htru_noise_0p5', '06_pca_htru_noise_strength_comparison']:
        notebook = json.loads((ROOT / 'analysis' / 'strengths' / f'{name}.ipynb').read_text(encoding='utf-8'))
        namespace = {}
        for cell in notebook['cells']:
            if cell['cell_type'] != 'code':
                continue
            source = ''.join(cell['source'])
            exec(compile(source, f'<{name}>', 'exec'), namespace)
            if 'ROOT_OVERRIDE' in source:
                namespace['display'] = lambda *args, **kwargs: None
                namespace['PLOT_PER_PARTITION'] = False
                namespace['PLOT_PER_SPLIT'] = False
                if name.endswith('comparison'):
                    namespace['RESULT_ROOT'] = result_root
                else:
                    namespace['RESULTS'] = extreme.parent
                    namespace['RESULT_DIRECTORIES'] = [extreme]
        if name.endswith('comparison'):
            assert namespace['ACTIVE_STRENGTHS'] == {.01, .5}
            assert namespace['missing_strengths'] == sorted(set(namespace['STRENGTH_TAGS']) - {.01, .5})
            assert len(namespace['canonical_records']) == 5
            assert len(namespace['matched_keys']) == 1
        else:
            assert len(namespace['runs']) == 3
