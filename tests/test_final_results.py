"""Scientific presentation invariants without retraining or quantum simulation."""
from pathlib import Path
import importlib.util
import json
import numpy as np
import pandas as pd
import pytest

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('thesis_final_shared',ROOT/'analysis/final_results/_shared.py')
final=importlib.util.module_from_spec(spec)
spec.loader.exec_module(final)


def test_partition_summary_weights_partitions_not_model_count():
    rows=[]
    # Deliberately unequal seed counts: the partition mean, not pooled mean, is the estimand.
    for s in range(5):
        for seed in range(1 if s==0 else 3):
            rows.append({'split_seed':42+s,'depth':4,'noise_type':'amplitude_damping',
                'noise_strength':.01,'seed':seed,'metric':float(s)})
    stats,partition=final.partition_stats(pd.DataFrame(rows),'metric')
    assert stats['mean'].item()==2.0
    assert stats.sd.item()==pytest.approx(np.std(range(5),ddof=1))
    assert len(partition)==5


def test_missing_partition_cannot_be_presented_as_final():
    frame=pd.DataFrame([{'split_seed':s,'depth':4,'noise_type':'amplitude_damping',
        'noise_strength':.01,'metric':1.0} for s in range(42,46)])
    with pytest.raises(ValueError,match='five partitions'):
        final.partition_stats(frame,'metric')


def pair_frame():
    common={'split_seed':42,'depth':4,'seed':0}
    return pd.DataFrame([{**common,'noise_type':'none','noise_strength':0.,'metric':2.},
        {**common,'noise_type':'amplitude_damping','noise_strength':.01,'metric':.2}])


def test_pairing_direction_and_log_ratio_use_matched_values():
    frame=pair_frame()
    p=final.paired(frame,['metric'])
    assert p.delta_metric.item()==pytest.approx(-1.8)
    ratios=final.log_ratios(frame,['metric'])
    assert ratios.log_ratio_metric.item()==pytest.approx(-1.)
    assert ratios.valid_ratio_metric.item()


def test_missing_or_duplicated_reference_is_an_error():
    frame=pair_frame()
    with pytest.raises(ValueError,match='Missing paired reference'):
        final.paired(frame[frame.noise_type!='none'],['metric'])
    with pytest.raises(ValueError,match='not unique'):
        final.paired(pd.concat([frame,frame.iloc[[0]]]),['metric'])


def test_exact_zero_log_ratio_is_reported_without_pseudocount():
    frame=pair_frame();frame.loc[frame.noise_type!='none','metric']=0.
    ratio=final.log_ratios(frame,['metric'])
    assert np.isnan(ratio.log_ratio_metric.item())
    assert not ratio.valid_ratio_metric.item()


def test_repeated_load_rechecks_source_signature_in_same_kernel(tmp_path, monkeypatch):
    state={'signature':'first','reads':0}
    monkeypatch.setattr(final,'source_signature',lambda root:state['signature'])
    def read(root):
        state['reads']+=1
        return {'version':state['reads']}
    monkeypatch.setattr(final,'_read_source',read)
    assert final.load_collection(tmp_path)['version']==1
    assert final.load_collection(tmp_path)['version']==1
    state['signature']='changed'
    assert final.load_collection(tmp_path)['version']==2
    assert final.load_collection(tmp_path,use_cache=False)['version']==3


def test_final_notebook_result_cells_have_preceding_formula_and_interpretation():
    for name in ['generalisation','trainability','noise_baselines']:
        nb=json.loads((ROOT/f'analysis/final_results/{name}.ipynb').read_text(encoding='utf-8'))
        for index,cell in enumerate(nb['cells']):
            source=''.join(cell['source'])
            if cell['cell_type']=='code' and any(s in source for s in ['final.present(', 'final.save_figure(']):
                previous=nb['cells'][index-1]
                assert previous['cell_type']=='markdown'
                text=''.join(previous['source'])
                assert '$$' in text, f'Missing formula before {name} cell {index}'
                assert len(text.split())>35, f'Missing interpretation before {name} cell {index}'
