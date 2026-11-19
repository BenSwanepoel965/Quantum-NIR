"""Presentation-only views of the existing paired generalisation measurements."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import LogNorm
from matplotlib.cm import ScalarMappable
import _shared as final

METRICS=['mse','balanced_accuracy','average_precision']
LABELS=[r'$\Delta$ MSE',r'$\Delta$ BA (pp)',r'$\Delta$ AP (pp)']
PART_COLORS=plt.get_cmap('tab10')(np.arange(5))

def strength_axis(ax,weak=False):
    ax.set_xscale('log')
    ticks=[.001,.005,.01,.02,.05] if weak else [.001,.01,.1,.5]
    ax.set_xticks(ticks,labels=[f'{x:g}' for x in ticks]);ax.minorticks_off()
    ax.set_xlabel(r'Damping strength, $\gamma$')

def zero(ax):ax.axhline(0,color='#444444',ls=':',lw=1.15,zorder=1)

def response(frame,weak=False,row_column_labels=False,g1_axis=False):
    if weak:frame=frame[frame.noise_strength<=.05]
    fig,axes=plt.subplots(2,3,figsize=(9,5.6),sharex=True,sharey='col',layout='constrained')
    for row,d in enumerate([4,5]):
        for col,m in enumerate(METRICS):
            ax=axes[row,col];st,_=final.partition_stats(frame,'delta_'+m);scale=1 if m=='mse' else 100
            for noise in final.CHANNELS:
                f=st[(st.depth==d)&(st.noise_type==noise)].sort_values('noise_strength')
                ax.plot(f.noise_strength,f['mean']*scale,color=final.COLORS[noise],marker=final.MARKERS[noise],ls='-' if noise==final.CHANNELS[0] else '--',ms=3.5)
                ax.fill_between(f.noise_strength,(f['mean']-f.sd)*scale,(f['mean']+f.sd)*scale,color=final.COLORS[noise],alpha=.12,linewidth=0)
            zero(ax)
            if g1_axis:
                final.strength_axis(ax)
                if weak:
                    ax.set_xticks([.001,.005,.01,.02,.05],labels=['0.001','0.005','0.01','0.02','0.05'])
                    ax.set_xlim(.00085,.058)
            else:strength_axis(ax,weak)
            if row_column_labels:
                ax.tick_params(axis='x',labelbottom=True)
                if row==0:ax.set_title(LABELS[col],pad=10)
                if col==0:ax.set_ylabel(rf'$L={d}$',labelpad=12)
                ax.text(.025,.96,f'({chr(97+row*3+col)})',transform=ax.transAxes,va='top',fontsize=9)
            else:
                ax.set_ylabel(LABELS[col]);ax.set_title(f'({chr(97+row*3+col)}) '+rf'$L={d}$')
            if row==0:ax.set_xlabel('')
    final.channel_legend(fig)
    return fig

def partitions(frame,compact=False):
    rows=2 if compact else 4;cols=2 if compact else 3
    fig,axes=plt.subplots(rows,cols,figsize=(7.6,5.6) if compact else (9,9),sharex=True,sharey=True if compact else 'col',layout='constrained')
    for idx,(d,noise) in enumerate([(d,n) for d in [4,5] for n in final.CHANNELS]):
        for col,m in enumerate(['mse'] if compact else METRICS):
            ax=axes.flat[idx] if compact else axes[idx,col]
            st,part=final.partition_stats(frame,'delta_'+m);scale=1 if m=='mse' else 100
            for split,color in zip(range(42,47),PART_COLORS):
                f=part[(part.depth==d)&(part.noise_type==noise)&(part.split_seed==split)].sort_values('noise_strength')
                ax.plot(f.noise_strength,f['delta_'+m]*scale,color=color,lw=.9,marker='.',ms=2.5,label=f'Partition {split}')
            f=st[(st.depth==d)&(st.noise_type==noise)].sort_values('noise_strength')
            ax.plot(f.noise_strength,f['mean']*scale,color='black',lw=2,label='Overall mean');zero(ax);strength_axis(ax,True)
            if compact:ax.set(title=f'({chr(97+idx)}) {final.LABELS[noise]}, '+rf'$L={d}$',ylabel=LABELS[0])
            else:
                ax.text(.02,.96,f'({chr(97+idx*3+col)})',transform=ax.transAxes,va='top',fontsize=9)
                if idx==0:ax.set_title(['MSE','Balanced accuracy','Average precision'][col])
                if col==0:ax.set_ylabel(final.LABELS[noise]+', '+rf'$L={d}$')
                if idx<3:ax.set_xlabel('')
                if idx==0:ax.text(.98,.96,LABELS[col],transform=ax.transAxes,ha='right',va='top',fontsize=8)
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc='outside upper center',ncol=3,frameon=False)
    return fig

def joint(frame,policy,weak=False):
    if weak:frame=frame[frame.noise_strength<=.05]
    part=frame.groupby([*final.CONDITION,'split_seed'])[['delta_mse_train','delta_mse_validation']].mean().reset_index()
    mean=part.groupby(final.CONDITION)[['delta_mse_train','delta_mse_validation']].mean().reset_index()
    # Same limits for all panels and policies at each declared range.
    limits=(-.035,.23,-.08,.16) if weak else (-.09,.93,-.11,.8)
    fig,axes=plt.subplots(2,2,figsize=(8.6,6.4),sharex=True,sharey=True,layout='constrained');norm=LogNorm(.001,.05 if weak else .5)
    for idx,(ax,(d,noise)) in enumerate(zip(axes.flat,[(d,n) for d in [4,5] for n in final.CHANNELS])):
        p=part[(part.depth==d)&(part.noise_type==noise)];q=mean[(mean.depth==d)&(mean.noise_type==noise)]
        # Expand fixed comparison limits only if a saved partition point lies outside.
        for f in [part,mean]:
            final.require(f.delta_mse_train.between(limits[0],limits[1]).all() and f.delta_mse_validation.between(limits[2],limits[3]).all(),'Joint view limits would hide data; expand common limits')
        ax.scatter(p.delta_mse_train,p.delta_mse_validation,c=p.noise_strength,cmap='viridis',norm=norm,s=15,alpha=.65,linewidths=0)
        ax.scatter(q.delta_mse_train,q.delta_mse_validation,c=q.noise_strength,cmap='viridis',norm=norm,s=38,marker='D',edgecolor='black',linewidth=.7)
        zero(ax);ax.axvline(0,color='#444444',ls=':',lw=1.1)
        ax.set(title=f'({chr(97+idx)}) {final.LABELS[noise]}, '+rf'$L={d}$',xlabel=r'$\Delta$ training MSE',ylabel=r'$\Delta$ validation MSE',xlim=limits[:2],ylim=limits[2:])
        # Outcome key uses corners rather than obscuring the near-origin measurements.
        for x,y,text,ha,va in [(0.02,.98,'Train improves\nVal. worsens','left','top'),(.98,.98,'Both worsen','right','top'),(.02,.02,'Both improve','left','bottom'),(.98,.02,'Train worsens\nVal. improves','right','bottom')]:
            ax.text(x,y,text,transform=ax.transAxes,ha=ha,va=va,fontsize=6.5,color='#555555',bbox={'facecolor':'white','alpha':.75,'edgecolor':'none','pad':1})
    cb=fig.colorbar(ScalarMappable(norm=norm,cmap='viridis'),ax=list(axes.flat),label=r'Damping strength, $\gamma$',shrink=.82)
    ticks=[.001,.005,.01,.02,.05] if weak else [.001,.01,.1,.5]
    cb.set_ticks(ticks,labels=[f'{value:g}' for value in ticks])
    handles=[Line2D([],[],marker='o',ls='',color='#777777',markersize=4,label='Partition mean'),Line2D([],[],marker='D',ls='',mfc='white',mec='black',color='black',markersize=5,label='Overall mean')]
    fig.legend(handles=handles,loc='outside upper center',ncol=2,title=policy+(' | weak/moderate: '+r'$0.001\leq\gamma\leq0.05$' if weak else ' | full range'),frameon=False)
    return fig

def distribution(frame,strengths):
    fig,axes=plt.subplots(4,len(strengths),figsize=(9,8.5) if len(strengths)==4 else (7.6,8),sharex=True,sharey='col',layout='constrained')
    for row,(d,noise) in enumerate([(d,n) for d in [4,5] for n in final.CHANNELS]):
        for col,strength in enumerate(strengths):
            ax=axes[row,col];f=frame[(frame.depth==d)&(frame.noise_type==noise)&(frame.noise_strength==strength)]
            for pos,(split,color) in enumerate(zip(range(42,47),PART_COLORS)):
                q=f[f.split_seed==split].sort_values('seed')
                ax.scatter(pos+np.linspace(-.19,.19,10),q.delta_mse,s=11,color=color,alpha=.8,linewidths=0)
                ax.plot([pos-.25,pos+.25],[q.delta_mse.mean()]*2,color='black',lw=1.6)
            zero(ax);ax.set_xticks(range(5),labels=['42','43','44','45','46'])
            ax.set_title(f'({chr(97+row*len(strengths)+col)}) {final.LABELS[noise]}, '+rf'$L={d},\ \gamma={strength:g}$',fontsize=8.5)
            if col==0:ax.set_ylabel(r'$\Delta$ validation MSE')
            if row==3:ax.set_xlabel('Partition')
    return fig

def late(frame,pairs,compact=False):
    fig,axes=plt.subplots(2,2,figsize=(7.8,5.8),sharex=True,sharey=True,layout='constrained') if compact else plt.subplots(4,2,figsize=(8.2,9),sharex=True,sharey='col',layout='constrained')
    # Hue consistently encodes channel; strength is encoded by lightness/markers.
    for row,(d,noise) in enumerate([(d,n) for d in [4,5] for n in final.CHANNELS]):
        right=axes.flat[row] if compact else axes[row,1]
        for strength,alpha,marker in [(.005,.55,'o'),(.02,1,'s')]:
            if not compact:
                for stg in ([0] if strength==.005 else [])+[strength]:
                    f=frame[(frame.depth==d)&(frame.noise_type==('none' if stg==0 else noise))&(frame.noise_strength==stg)]
                    for split,style in [('train','-'),('validation','--')]:
                        st,_=final.partition_stats(f[f.split==split],'mse',groups=['depth','epoch']);st=st.sort_values('epoch')
                        axes[row,0].plot(st.epoch,st['mean'],color='#333333' if stg==0 else final.COLORS[noise],alpha=1 if stg==0 else alpha,ls=style,lw=1.2,marker=None if stg==0 else marker,markevery=5,ms=2.6)
            f=pairs[(pairs.depth==d)&(pairs.noise_type==noise)&(pairs.noise_strength==strength)]
            st,_=final.partition_stats(f,'delta_mse',groups=['depth','epoch']);st=st.sort_values('epoch')
            right.plot(st.epoch,st['mean'],color=final.COLORS[noise],alpha=alpha,marker=marker,markevery=5,ms=3,ls='-' if noise==final.CHANNELS[0] else '--')
            right.fill_between(st.epoch,st['mean']-st.sd,st['mean']+st.sd,color=final.COLORS[noise],alpha=.07 if strength==.005 else .14,linewidth=0)
        zero(right)
        targets=[right] if compact else list(axes[row])
        for col,ax in enumerate(targets):
            letter=chr(97+row) if compact else chr(97+row*2+col)
            ax.set(title=f'({letter}) {final.LABELS[noise]}, '+rf'$L={d}$',xlim=(100,200),ylabel=r'$\Delta$ validation MSE' if compact or col==1 else 'Clean MSE')
            ax.axvline(150,color='#555555',ls=':',lw=1)
            if compact or row==3:ax.set_xlabel('Epoch')
            if row==0:ax.text(150,.97,'Screen starts',transform=ax.get_xaxis_transform(),ha='center',va='top',fontsize=7,bbox={'facecolor':'white','edgecolor':'none','alpha':.8})
    strength_handles=[Line2D([],[],color='#333333',label='Clean')]+[Line2D([],[],color='#555555',alpha=alpha,marker=m,label=rf'$\gamma={s:g}$') for s,alpha,m in [(.005,.55,'o'),(.02,1,'s')]]
    fig.legend(handles=strength_handles if not compact else strength_handles[1:],loc='outside upper left',ncol=3,frameon=False,title='Strength (AD blue; PD orange)')
    if not compact:fig.legend(handles=[Line2D([],[],color='black',ls=s,label=l) for s,l in [('-','Training'),('--','Validation')]],loc='outside upper right',frameon=False,title='Absolute MSE',ncol=2)
    return fig


def print_joint_quadrants(frame,policy,weak=False,tolerance=1e-12):
    """Count the plotted partition circles/overall diamonds, not individual runs."""
    import pandas as pd
    if weak:frame=frame[frame.noise_strength<=.05]
    keys=final.CONDITION
    part=frame.groupby([*keys,'split_seed'])[['delta_mse_train','delta_mse_validation']].mean().reset_index()
    final.require((part.groupby(keys).size()==5).all(),'Quadrant counts require five partition means')
    mean=part.groupby(keys)[['delta_mse_train','delta_mse_validation']].mean().reset_index()
    rows=[]
    def add(f,panel,kind):
        x=f.delta_mse_train;y=f.delta_mse_validation
        counts=[int(((x < -tolerance)&(y < -tolerance)).sum()),
                int(((x > tolerance)&(y < -tolerance)).sum()),
                int(((x > tolerance)&(y > tolerance)).sum()),
                int(((x < -tolerance)&(y > tolerance)).sum())]
        boundary=int(((x.abs()<=tolerance)|(y.abs()<=tolerance)).sum())
        final.require(sum(counts)+boundary==len(f),'Quadrant counts do not sum to plotted points')
        rows.append(dict(zip(['Panel','Means','I: Joint deterioration','II: Training-only improvement','III: Joint improvement','IV: Validation-only improvement','Boundary','Total'],[panel,kind,counts[2],counts[3],counts[0],counts[1],boundary,len(f)])))
    for d in [4,5]:
        for noise in final.CHANNELS:
            label=f'{final.LABELS[noise]}, L={d}'
            for f,kind in [(part,'Partition'),(mean,'Overall')]:
                add(f[(f.depth==d)&(f.noise_type==noise)],label,kind)
    for f,kind in [(part,'Partition'),(mean,'Overall')]:add(f,'All panels',kind)
    label='0.001 <= gamma <= 0.05' if weak else 'all sixteen strengths'
    print(f'Quadrant counts | {policy} | {label}'.replace('gamma',chr(947)))
    print(pd.DataFrame(rows).to_string(index=False))
    print(f'Boundary: either |paired mean MSE change| <= {tolerance:g}. Counts describe plotted means, not independent datasets.\n')


def late_joint_evolution(monitoring,endpoint_pairs):
    """Clean matched late trajectories; endpoint alignment with GX3b is verified."""
    clean=monitoring[(monitoring.evaluation_condition=='clean')&monitoring.epoch.between(100,200)&monitoring.split.isin(['train','validation'])].copy()
    clean=clean[(clean.noise_type=='none')|clean.noise_strength.isin([.005,.02])]
    pairs=final.paired(clean,['mse'],extra_keys=['epoch','split'])
    final.require(len(pairs)==16800,'Expected 400 models at 21 monitored epochs and two splits')
    final.require((pairs.groupby([*final.CONDITION,'split_seed','epoch','split']).size()==10).all(),'Missing initialisations')
    final.require(set(pairs.epoch)==set(range(100,201,5)),'Missing monitored epochs')
    stats,part=final.partition_stats(pairs,'delta_mse',groups=[*final.CONDITION,'epoch','split'])
    keys=[*final.MODEL_KEYS,'noise_type','noise_strength']
    check=pairs[pairs.epoch==200].pivot(index=keys,columns='split',values='delta_mse').reset_index()
    reference=endpoint_pairs[endpoint_pairs.noise_strength.isin([.005,.02])]
    check=check.merge(reference[keys+['delta_mse_train','delta_mse_validation']],on=keys,validate='one_to_one')
    final.require(len(check)==400,'Incomplete GX3b endpoint alignment')
    final.require(np.allclose(check.train,check.delta_mse_train,atol=1e-12,rtol=0) and np.allclose(check.validation,check.delta_mse_validation,atol=1e-12,rtol=0),'GX5c endpoints disagree with GX3b')
    lo=min(0.,stats['mean'].min());hi=max(0.,stats['mean'].max());pad=.08*(hi-lo) if hi>lo else .001
    fig,axes=plt.subplots(2,2,figsize=(8,5.6),sharex=True,sharey=True,layout='constrained');colors={.005:'#0072B2',.02:'#D55E00'}
    for row,d in enumerate([4,5]):
        for col,noise in enumerate(final.CHANNELS):
            ax=axes[row,col]
            for strength in [.005,.02]:
                for split,style in [('train','-'),('validation','--')]:
                    f=stats[(stats.depth==d)&(stats.noise_type==noise)&(stats.noise_strength==strength)&(stats.split==split)].sort_values('epoch')
                    ax.plot(f.epoch,f['mean'],color=colors[strength],ls=style,lw=1.5)
            ax.axhline(0,color='#333333',ls=':',lw=1.25,zorder=1)
            ax.set(title=f'({chr(97+row*2+col)}) {final.LABELS[noise]}, '+rf'$L={d}$',xlim=(100,200),ylim=(lo-pad,hi+pad),ylabel=r'$\Delta$ MSE')
            ax.tick_params(axis='x',labelbottom=True)
            if row==1:ax.set_xlabel('Epoch')
    fig.legend(handles=[Line2D([],[],color=colors[g],lw=1.5,label=rf'$\gamma={g:g}$') for g in [.005,.02]],loc='outside upper left',ncol=2,frameon=False,title='Damping strength')
    fig.legend(handles=[Line2D([],[],color='black',ls=s,lw=1.5,label=l) for s,l in [('-','Training'),('--','Validation')]],loc='outside upper right',ncol=2,frameon=False,title='Evaluation split')
    return fig,pairs,part,stats
