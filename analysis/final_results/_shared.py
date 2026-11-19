"""Validated saved-result loading and presentation for the final thesis notebooks.

No training, circuit reconstruction, or source-result writes occur here. Cached
analysis and exported figures/tables live under outputs/final_results/.
"""
from __future__ import annotations

from pathlib import Path
import hashlib
import json
import pickle

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

STRENGTHS = {
    .001: '0p001', .005: '0p005', .01: '0p01', .015: '0p015',
    .02: '0p02', .025: '0p025', .03: '0p03', .035: '0p035',
    .04: '0p04', .045: '0p045', .05: '0p05', .08: '0p08',
    .1: '0p1', .15: '0p15', .25: '0p25', .5: '0p5',
}
CHANNELS = ['amplitude_damping', 'phase_damping']
LABELS = {'none': 'Clean', 'amplitude_damping': 'AD', 'phase_damping': 'PD'}
COLORS = {'none': '#333333', 'amplitude_damping': '#0072B2', 'phase_damping': '#D55E00'}
MARKERS = {'amplitude_damping': 'o', 'phase_damping': '^'}
MODEL_KEYS = ['split_seed', 'depth', 'seed']
CONDITION = ['depth', 'noise_type', 'noise_strength']
PRIMARY = ['mse', 'balanced_accuracy', 'average_precision']
METRICS = PRIMARY + ['accuracy', 'recall', 'precision', 'specificity', 'f1_score',
    'roc_auc', 'matthews_correlation_coefficient', 'predicted_positive_fraction',
    'true_positive', 'true_negative', 'false_positive', 'false_negative',
    'margin_mean', 'margin_boundary_fraction']
MONITOR_METRICS = PRIMARY + ['recall', 'precision', 'specificity']
SUMMARY_STRENGTHS = [.001, .01, .02, .05, .1, .5]
TRACE_STRENGTHS = [.005, .02, .1, .5]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def load_npz(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k].copy() for k in z.files}


def set_style():
    mpl.rcParams.update({
        'font.family': 'DejaVu Serif', 'font.size': 9, 'mathtext.fontset': 'dejavuserif',
        'axes.labelsize': 9, 'axes.titlesize': 10, 'axes.titleweight': 'normal',
        'xtick.labelsize': 8, 'ytick.labelsize': 8, 'legend.fontsize': 8,
        'axes.spines.top': False, 'axes.spines.right': False,
        'axes.grid': True, 'grid.alpha': .22, 'grid.linewidth': .5,
        'axes.axisbelow': True, 'lines.linewidth': 1.35, 'lines.markersize': 3,
        'figure.dpi': 130, 'savefig.dpi': 400, 'pdf.fonttype': 42,
        'ps.fonttype': 42, 'svg.fonttype': 'none', 'figure.facecolor': 'white',
    })


def source_signature(root):
    """Invalidate the local cache when any consumed source artifact changes."""
    result_root = root / 'experiments/results'
    paths = [Path(__file__), root/'data/raw/htru2/HTRU_2.csv']
    for tag in STRENGTHS.values():
        group = result_root / f'06_pca_htru_noise_{tag}'
        for subset in range(5):
            directory = group / f'subset_{subset}_split_{42+subset}'
            require(directory.is_dir(), f'Missing final collection: {directory}')
            paths.extend(directory / n for n in ['experiment_manifest.json', 'fixed_split.npz'])
            folders = sorted(directory.glob('depth_*/seed_*/*'))
            require(len(folders) == 60, f'Expected exactly 60 run folders: {directory}')
            for folder in folders:
                paths.extend(folder / n for n in ['completed.json', 'initial_weights.npz',
                    'final_weights.npz', 'selected_weights.npz', 'training_history.json',
                    'monitoring.csv'])
    for subset in range(5):
        directory = result_root / '06_pca_htru_noiseless_fresh_400' / f'subset_{subset}_split_{42+subset}'
        paths.extend(directory / n for n in ['experiment_manifest.json', 'fixed_split.npz'])
        folders = sorted(directory.glob('depth_*/seed_*/*'))
        require(len(folders) == 20, f'Expected 20 fresh-400 runs: {directory}')
        for folder in folders:
            paths.extend(folder / n for n in ['completed.json', 'monitoring.csv', 'initial_weights.npz'])
    digest = hashlib.sha256()
    for path in paths:
        stat = path.stat()  # A removed or incomplete source fails instead of using a stale cache.
        digest.update(f'{path.relative_to(root)}:{stat.st_size}:{stat.st_mtime_ns}'.encode())
    return digest.hexdigest()


def _fingerprint(configuration, raw_hash):
    identity = json.loads(json.dumps(configuration))
    identity['experiment'].pop('skip_completed_runs', None)
    return hashlib.sha256((json.dumps(identity, sort_keys=True) + raw_hash).encode()).hexdigest()


def _scientific(configuration):
    cfg = json.loads(json.dumps(configuration))
    cfg.pop('experiment')
    cfg['data'].pop('split_seed')
    cfg['noise'] = sorted((n['type'], n['location']) for n in cfg['noise']['conditions'])
    return cfg


def _read_monitor(folder, cfg, expected_epoch):
    frame = pd.read_csv(folder / 'monitoring.csv')
    keys = ['epoch', 'evaluation_condition', 'split']
    require(not frame.duplicated(keys).any(), f'Duplicate monitoring rows: {folder}')
    epochs = set(range(0, expected_epoch+1, cfg['training']['evaluation_every'])) | {expected_epoch}
    for evaluation in ['clean', 'training_noise']:
        for split in ['train', 'validation']:
            found = frame[(frame.evaluation_condition == evaluation) & (frame.split == split)]
            require(set(found.epoch) == epochs, f'Incomplete monitored trajectory: {folder}')
    require(np.isfinite(frame[MONITOR_METRICS]).all().all(), f'Nonfinite monitoring: {folder}')
    return frame[keys + MONITOR_METRICS]


def _read_source(root):
    selected_rows, frames, diagnostics, run_rows, coverage = [], [], [], [], []
    baseline_records, datasets, raw_hash, scientific = {}, {}, None, None
    run_id = 0
    for strength, tag in STRENGTHS.items():
        for subset in range(5):
            split_seed = 42 + subset
            directory = root / 'experiments/results' / f'06_pca_htru_noise_{tag}' / f'subset_{subset}_split_{split_seed}'
            manifest = load_json(directory / 'experiment_manifest.json')
            cfg = manifest['configuration']
            require(_fingerprint(cfg, manifest['data_fingerprint']) == manifest['fingerprint'], f'Invalid manifest fingerprint: {directory}')
            require(cfg['data']['split_seed'] == split_seed, 'Partition identity mismatch')
            require(cfg['model']['depths'] == [4, 5] and cfg['model']['seeds'] == list(range(10)), 'Final grid changed')
            require(cfg['training']['epochs'] == 200 and cfg['evaluation']['selection'] == 'best_clean_validation_mse', 'Final epoch/selection policy changed')
            require({c['type'] for c in cfg['noise']['conditions']} == {'none', *CHANNELS}, 'Missing channel')
            require(all(c['strength'] == (0 if c['type']=='none' else strength) and c['location']=='after_gate' for c in cfg['noise']['conditions']), 'Strength/placement mismatch')
            if raw_hash is None:
                raw_hash, scientific = manifest['data_fingerprint'], _scientific(cfg)
            require(raw_hash == manifest['data_fingerprint'] and scientific == _scientific(cfg), 'Mixed raw data/scientific settings')
            data = load_npz(directory / 'fixed_split.npz')
            if split_seed in datasets:
                require(set(data) == set(datasets[split_seed]) and all(np.array_equal(data[k], datasets[split_seed][k]) for k in data), 'Cross-strength data/preprocessing differ')
            else:
                for a, b in [('train','validation'),('train','test'),('validation','test')]:
                    require(not set(data[f'{a}_indices']) & set(data[f'{b}_indices']), 'Within-partition data leakage')
                datasets[split_seed] = data
            found = set()
            for depth in [4, 5]:
                for seed in range(10):
                    initial = np.random.default_rng(seed).normal(0, .1, (depth, 4, 2))
                    for condition in cfg['noise']['conditions']:
                        noise = condition['type']
                        name = f"{noise}__g{condition['strength']!r}__{condition['location']}"
                        folder = directory / f'depth_{depth}' / f'seed_{seed}' / name
                        payload = load_json(folder / 'completed.json')
                        require((payload['depth'], payload['seed'], payload['noise'], payload['epochs_completed'], payload['config_fingerprint']) == (depth, seed, condition, 200, manifest['fingerprint']), f'Run identity mismatch: {folder}')
                        require(payload['status'] == 'completed', 'Run is not complete')
                        found.add((depth, seed, noise))
                        require(np.array_equal(load_npz(folder/'initial_weights.npz')['weights'], initial), f'Initialisation pairing mismatch: {folder}')
                        if noise == 'none':
                            key = (split_seed, depth, seed)
                            weights = [load_npz(folder/n)['weights'] for n in ['final_weights.npz','selected_weights.npz']]
                            values = np.array([[r[m] for m in METRICS] for r in payload['rows']], dtype=float)
                            if key in baseline_records:
                                old = baseline_records[key]
                                require(payload['selected_epoch'] == old[0] and all(np.allclose(a,b,atol=1e-12,rtol=0) for a,b in zip(weights,old[1])) and np.allclose(values,old[2],atol=1e-12,rtol=0), f'Clean references disagree: {key}')
                                continue
                            baseline_records[key] = (payload['selected_epoch'], weights, values)
                        monitor = _read_monitor(folder, cfg, 200)
                        if noise == 'none': monitor = monitor[monitor.evaluation_condition=='clean'].copy()
                        clean_val = monitor[(monitor.evaluation_condition=='clean') & (monitor.split=='validation')].sort_values('epoch')
                        chosen = int(clean_val.loc[clean_val.mse.idxmin(),'epoch'])
                        require(chosen == payload['selected_epoch'], f'Selection is not earliest validation-MSE minimum: {folder}')
                        monitor.insert(0, 'run_id', run_id)
                        frames.append(monitor)
                        attrs = {'run_id':run_id, 'split_seed':split_seed, 'depth':depth, 'seed':seed,
                            'noise_type':noise, 'noise_strength':0. if noise=='none' else strength}
                        for row in payload['rows']:
                            if noise=='none' and row['evaluation_condition']!='clean': continue
                            selected_rows.append({**attrs, **{k:row[k] for k in ['split','evaluation_condition','selected_epoch',*METRICS]}})
                        h = load_json(folder/'training_history.json')
                        require(h['train_epoch']==list(range(201)), 'Training history is incomplete')
                        require(np.isfinite(h['train_loss']).all(), 'Nonfinite training objective')
                        for name in ['gradient_rms','update_rms','gradient_norm','update_norm']:
                            require(len(h[name])==200 and np.isfinite(h[name]).all() and np.min(h[name])>=0, f'Invalid {name}')
                        diagnostics.append(pd.DataFrame({'run_id':run_id, 'update':np.arange(1,201),
                            'gradient_rms':h['gradient_rms'], 'update_rms':h['update_rms'],
                            'training_objective_mse':h['train_loss'][1:]}))
                        g, u, loss = (np.asarray(h[k],float) for k in ['gradient_rms','update_rms','train_loss'])
                        final = load_npz(folder/'final_weights.npz')['weights']
                        run_rows.append({**attrs, 'parameter_count':depth*8, 'selected_epoch':chosen,
                            'g_initial':g[0], 'g_early':g[:10].mean(), 'g_late':g[-10:].mean(),
                            'u_early':u[:10].mean(), 'u_late':u[-10:].mean(),
                            'objective_initial':loss[0], 'objective_final':loss[-1],
                            'objective_reduction':(loss[0]-loss[-1])/loss[0] if loss[0]>0 else np.nan,
                            'net_parameter_rms':float(np.sqrt(np.mean((final-initial)**2))),
                            'cumulative_update_rms':u.sum(),
                            'convergence_flag':bool(payload['convergence']['converged']),
                            'convergence_epoch':payload['convergence']['convergence_epoch']})
                        run_id += 1
            require(len(found)==60, f'Incomplete final run grid: {directory}')
            coverage.append({'strength':strength,'split_seed':split_seed,'records':len(found)})
        print(f'Validated strength {strength:g}: five partitions, 300 records.', flush=True)
    runs = pd.DataFrame(run_rows)
    require(len(runs)==3300 and len(baseline_records)==100, 'Canonical model count mismatch')
    monitoring = pd.concat(frames, ignore_index=True)
    diagnostics = pd.concat(diagnostics, ignore_index=True)
    long_frames = []
    for subset in range(5):
        directory=root/'experiments/results/06_pca_htru_noiseless_fresh_400'/f'subset_{subset}_split_{42+subset}'
        manifest=load_json(directory/'experiment_manifest.json'); cfg=manifest['configuration']
        require(not cfg['experiment'].get('resume_source_directory') and cfg['training']['epochs']==400,'Expected fresh clean 400-epoch protocol')
        require(manifest['data_fingerprint']==raw_hash and _fingerprint(cfg,raw_hash)==manifest['fingerprint'],'Fresh-400 raw data/manifest mismatch')
        compare = _scientific(cfg); compare['training']['epochs']=200; compare['noise']=scientific['noise']
        require(compare==scientific, 'Fresh-400 scientific settings differ beyond budget/channel catalogue')
        data=load_npz(directory/'fixed_split.npz')
        require(set(data)==set(datasets[42+subset]) and all(np.array_equal(data[k],datasets[42+subset][k]) for k in data),'Fresh-400 split/preprocessing mismatch')
        for depth in [4,5]:
            for seed in range(10):
                folder=directory/f'depth_{depth}'/f'seed_{seed}'/'none__g0.0__after_gate'
                p=load_json(folder/'completed.json')
                require((p['depth'],p['seed'],p['epochs_completed'],p['noise']['type'],p['config_fingerprint'])==(depth,seed,400,'none',manifest['fingerprint']),'Fresh-400 run identity mismatch')
                require(np.array_equal(load_npz(folder/'initial_weights.npz')['weights'],np.random.default_rng(seed).normal(0,.1,(depth,4,2))),'Fresh-400 initialisation differs')
                f=_read_monitor(folder,cfg,400)
                f=f[f.evaluation_condition=='clean'].copy()
                for key,value in zip(MODEL_KEYS,[42+subset,depth,seed]):f[key]=value
                long_frames.append(f)
    require(hashlib.sha256((root/'data/raw/htru2/HTRU_2.csv').read_bytes()).hexdigest()==raw_hash,
        'Current raw CSV differs from the collected experiment fingerprint')
    return {'runs':runs,'selected':pd.DataFrame(selected_rows),'monitoring':monitoring,
        'diagnostics':diagnostics,'coverage':pd.DataFrame(coverage),'datasets':datasets,
        'long_monitoring':pd.concat(long_frames,ignore_index=True),'raw_sha256':raw_hash}


def load_collection(root, use_cache=True):
    root=Path(root).resolve()
    signature=source_signature(root)
    cache=root/'outputs/final_results/_cache/validated_collection.pkl'
    if use_cache and cache.exists():
        with cache.open('rb') as f:payload=pickle.load(f)
        if payload.get('signature')==signature:
            print('Loaded validated saved-result cache (source metadata unchanged).',flush=True)
            return payload['collection']
    collection=_read_source(root)
    collection['source_signature']=signature
    cache.parent.mkdir(parents=True,exist_ok=True)
    temporary=cache.with_suffix('.tmp')
    with temporary.open('wb') as f:pickle.dump({'signature':signature,'collection':collection},f,pickle.HIGHEST_PROTOCOL)
    temporary.replace(cache)
    return collection


def attach(frame, runs):
    return frame.merge(runs[['run_id',*MODEL_KEYS,'noise_type','noise_strength']],on='run_id',validate='many_to_one')


def partition_stats(frame, metric, groups=CONDITION):
    """Equal weight to each partition, after averaging its initialisations."""
    partition=frame.groupby([*groups,'split_seed'],observed=True)[metric].mean().reset_index()
    stats=partition.groupby(groups,observed=True)[metric].agg(mean='mean',sd='std',n_partitions='count').reset_index()
    require((stats.n_partitions==5).all(),'Final presentation requires all five partitions in every group')
    return stats,partition


def paired(frame, metrics, extra_keys=None):
    keys=[*MODEL_KEYS,*(extra_keys or [])]
    base=frame[frame.noise_type=='none']
    require(not base.duplicated(keys).any(),'Reference is not unique at pairing keys')
    result=frame[frame.noise_type!='none'].merge(base[keys+list(metrics)],on=keys,suffixes=('','_baseline'),validate='many_to_one',how='left',indicator=True)
    require((result['_merge']=='both').all(),'Missing paired reference')
    for metric in metrics:result['delta_'+metric]=result[metric]-result[metric+'_baseline']
    return result.drop(columns='_merge')


def log_ratios(frame, metrics):
    result=paired(frame,metrics)
    for metric in metrics:
        valid=(result[metric]>0)&(result[metric+'_baseline']>0)
        result['log_ratio_'+metric]=np.nan
        result.loc[valid,'log_ratio_'+metric]=np.log10(result.loc[valid,metric]/result.loc[valid,metric+'_baseline'])
        result['valid_ratio_'+metric]=valid
    return result


def representative(frame, baseline=True):
    return frame[frame.noise_strength.isin(SUMMARY_STRENGTHS) | ((frame.noise_type=='none') if baseline else False)].copy()


def formatted_table(frame, metrics, groups=CONDITION, scales=None, digits=3):
    scales=scales or {}
    out=None
    for metric,label in metrics.items():
        stats,_=partition_stats(frame,metric,groups)
        scale=scales.get(metric,1.)
        stats[label]=[f'{m*scale:.{digits}f} ({s*scale:.{digits}f})' for m,s in zip(stats['mean'],stats.sd)]
        part=stats[groups+[label]]
        out=part if out is None else out.merge(part,on=groups,validate='one_to_one')
    out=out.sort_values(groups).rename(columns={'noise_type':'Channel','noise_strength':'Strength','depth':'Depth'})
    if 'Channel' in out:out['Channel']=out.Channel.map(LABELS)
    return out.set_index([{'noise_type':'Channel','noise_strength':'Strength','depth':'Depth'}.get(g,g) for g in groups])


def present(table, stem, output, export=True, note=None):
    from IPython.display import display
    display(table.style.set_properties(**{'font-family':'Georgia, serif','font-size':'10pt'}).set_table_styles([
        {'selector':'th','props':[('text-align','left'),('border-bottom','1px solid #777')]},
        {'selector':'td','props':[('padding','4px 8px')]}]))
    if export:
        target=Path(output)/'tables';target.mkdir(parents=True,exist_ok=True)
        table.to_csv(target/f'{stem}.csv')
        table.to_latex(target/f'{stem}.tex',escape=True)
        (target/f'{stem}.html').write_text(table.to_html(escape=True),encoding='utf-8')
        if note:(target/f'{stem}_caption.txt').write_text(note,encoding='utf-8')


def save_figure(fig, stem, output, caption, export=True):
    if export:
        target=Path(output)/'figures';target.mkdir(parents=True,exist_ok=True)
        for ext in ['pdf','svg','png']:fig.savefig(target/f'{stem}.{ext}',bbox_inches='tight',facecolor='white')
        (target/f'{stem}_caption.txt').write_text(caption,encoding='utf-8')
    plt.show()
    plt.close(fig)


def channel_legend(fig):
    handles=[Line2D([],[],color=COLORS[n],marker=MARKERS[n],linestyle='-' if n==CHANNELS[0] else '--',label=LABELS[n]) for n in CHANNELS]
    fig.legend(handles=handles,loc='outside upper center',ncol=2,frameon=False)


def strength_axis(ax):
    ax.set_xscale('log');ax.set_xticks([.001,.01,.1,.5],labels=['0.001','0.01','0.1','0.5'])
    ax.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    ax.set_xlabel(r'Per-channel damping strength, $\gamma$')


def response_figure(frame, metrics, labels=None, reference=None, zero=False, scale=None, band=True):
    """Two depth rows; up to three concise metric columns."""
    labels=labels or {};scale=scale or {}
    fig,axes=plt.subplots(2,len(metrics),figsize=(7.2,5.0),squeeze=False,sharey='col',layout='constrained')
    for row,depth in enumerate([4,5]):
        for col,metric in enumerate(metrics):
            ax=axes[row,col];stats,_=partition_stats(frame[frame.noise_type!='none'],metric)
            for noise in CHANNELS:
                f=stats[(stats.depth==depth)&(stats.noise_type==noise)].sort_values('noise_strength')
                x=f.noise_strength.to_numpy();m=f['mean'].to_numpy()*scale.get(metric,1);sd=f.sd.to_numpy()*scale.get(metric,1)
                ax.plot(x,m,color=COLORS[noise],marker=MARKERS[noise],linestyle='-' if noise==CHANNELS[0] else '--')
                if band:ax.fill_between(x,m-sd,m+sd,color=COLORS[noise],alpha=.12,linewidth=0)
            if reference is not None:
                base,_=partition_stats(reference,metric)
                value=base[base.depth==depth]['mean'].iloc[0]*scale.get(metric,1)
                ax.axhline(value,color=COLORS['none'],linestyle=':',linewidth=1)
            if zero:ax.axhline(0,color='#444444',linestyle=':',linewidth=.9)
            ax.set_title(f'({chr(97+row*len(metrics)+col)}) Depth {depth}')
            ax.set_ylabel(labels.get(metric,metric));strength_axis(ax)
    channel_legend(fig)
    return fig


def trace_figure(frame, metric, ylabel, log=False):
    colors=mpl.colormaps['viridis'](np.linspace(.12,.88,len(TRACE_STRENGTHS)))
    fig,axes=plt.subplots(2,2,figsize=(7.2,5.0),sharey=True,layout='constrained')
    epoch='update' if 'update' in frame.columns else 'epoch'
    groups=[*CONDITION,epoch]
    stats,_=partition_stats(frame,metric,groups)
    for row,depth in enumerate([4,5]):
        for col,noise in enumerate(CHANNELS):
            ax=axes[row,col]
            base=stats[(stats.depth==depth)&(stats.noise_type=='none')].sort_values(epoch)
            ax.plot(base[epoch],base['mean'],color=COLORS['none'],linestyle='--',label='Clean')
            for strength,color in zip(TRACE_STRENGTHS,colors):
                f=stats[(stats.depth==depth)&(stats.noise_type==noise)&(stats.noise_strength==strength)].sort_values(epoch)
                ax.plot(f[epoch],f['mean'],color=color,label=f'{strength:g}')
            if log:ax.set_yscale('log')
            ax.set(xlabel='Update' if epoch=='update' else 'Epoch',ylabel=ylabel,title=f'({chr(97+row*2+col)}) Depth {depth}, {LABELS[noise]}')
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='outside upper center',ncol=5,frameon=False,title=r'Training strength $\gamma$ (fixed illustrative values)')
    return fig


def partition_heatmap(frame, metric, label):
    stats,partition=partition_stats(frame,metric)
    bound=float(np.abs(partition[metric]).max()) or 1
    fig,axes=plt.subplots(2,2,figsize=(7.2,7.0),layout='constrained')
    for row,depth in enumerate([4,5]):
        for col,noise in enumerate(CHANNELS):
            ax=axes[row,col]
            table=partition[(partition.depth==depth)&(partition.noise_type==noise)].pivot(index='noise_strength',columns='split_seed',values=metric).reindex(index=list(STRENGTHS),columns=range(42,47))
            im=ax.imshow(table,aspect='auto',cmap='RdBu_r',norm=TwoSlopeNorm(0,-bound,bound),interpolation='nearest')
            ax.set_xticks(range(5),labels=range(42,47));ax.set_yticks(range(16),labels=[f'{x:g}' for x in STRENGTHS])
            ax.set(xlabel='Partition seed',ylabel=r'$\gamma$',title=f'({chr(97+row*2+col)}) Depth {depth}, {LABELS[noise]}')
            ax.grid(False)
    fig.colorbar(im,ax=axes,label=label,shrink=.8,pad=.025)
    return fig


def temporal_heatmap(frame, metric, label):
    frame=frame.copy();frame['block']=((frame['update']-1)//5).astype(int)
    # Average log ratios within each five-update block, then seeds, then partitions.
    b=frame.groupby([*MODEL_KEYS,'noise_type','noise_strength','block'],observed=True)[metric].mean().reset_index()
    stats,_=partition_stats(b,metric,[*CONDITION,'block'])
    bound=float(np.nanmax(np.abs(stats['mean']))) or 1
    fig,axes=plt.subplots(2,2,figsize=(7.2,7),layout='constrained')
    for row,depth in enumerate([4,5]):
        for col,noise in enumerate(CHANNELS):
            ax=axes[row,col]
            t=stats[(stats.depth==depth)&(stats.noise_type==noise)].pivot(index='noise_strength',columns='block',values='mean').reindex(index=list(STRENGTHS),columns=range(40))
            im=ax.imshow(t,aspect='auto',cmap='RdBu_r',norm=TwoSlopeNorm(0,-bound,bound),extent=[.5,200.5,15.5,-.5],interpolation='nearest')
            ax.set_yticks(range(16),labels=[f'{s:g}' for s in STRENGTHS]);ax.set_xticks([1,50,100,150,200])
            ax.set(xlabel='Update (five-update blocks)',ylabel=r'$\gamma$',title=f'({chr(97+row*2+col)}) Depth {depth}, {LABELS[noise]}');ax.grid(False)
    fig.colorbar(im,ax=axes,label=label,shrink=.8,pad=.025)
    return fig
