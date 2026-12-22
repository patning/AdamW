"""Publication-width figures; original trials and figures are left untouched."""
import os
os.environ.setdefault('MPLCONFIGDIR', '/tmp/adamw-practical-matplotlib')
from pathlib import Path
import json
import hashlib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
COLORS = ['#2166ac', '#d95f02']
plt.rcParams.update({
    'font.family': 'serif', 'font.size': 8.5, 'axes.titlesize': 9,
    'axes.labelsize': 8.5, 'legend.fontsize': 7.5,
    'xtick.labelsize': 8, 'ytick.labelsize': 8,
    'axes.spines.top': False, 'axes.spines.right': False,
    'pdf.fonttype': 42, 'savefig.pad_inches': .025,
})

def finish(fig, axes, name):
    for ax in axes:
        ax.grid(alpha=.18, linewidth=.55)
    fig.savefig(HERE/(name+'.pdf'), bbox_inches='tight')
    fig.savefig(HERE/(name+'.png'), dpi=250, bbox_inches='tight')
    plt.close(fig)

def tabular():
    data = np.load(ROOT/'tabular/final/raw.npz')
    meta = json.loads((ROOT/'tabular/final/metadata.json').read_text())
    dist, losses = data['distances'], data['losses']
    nruns = len(data['seeds']); window = 500
    dist = np.sqrt(np.mean(dist.reshape(2, -1, window, nruns)**2, axis=2))
    losses = np.mean(losses.reshape(2, -1, window, nruns), axis=2)
    updates = np.arange(1, dist.shape[1]+1)*window
    fig, axes = plt.subplots(1,2,figsize=(6.8,2.65),layout='constrained')
    names = ['Constant steps', 'Decreasing steps']
    for arm, color in enumerate(COLORS):
        for ax, vals in zip(axes, [losses[arm],dist[arm]]):
            lo, mid, hi = np.quantile(vals,[.25,.5,.75],axis=-1)
            ax.plot(updates,mid,color=color,lw=1.5,label=names[arm])
            ax.fill_between(updates,lo,hi,color=color,alpha=.16,linewidth=0)
    axes[0].axhline(meta['loss_at_equilibrium'], color='.4',ls='--',lw=1,
                    label='Equilibrium loss')
    axes[0].set(title='(a) Training loss',xscale='log',xlabel='Optimizer updates',
                ylabel='Empirical half squared error')
    axes[0].legend(frameon=False,loc='center right')
    axes[1].set(title='(b) Parameter fluctuations',xscale='log',yscale='log',
                xlabel='Optimizer updates',ylabel=r'RMS distance $\|w-w_\lambda\|_2$')
    axes[1].text(.97,.96,'24 paired seeds',ha='right',va='top',fontsize=8,
                 transform=axes[1].transAxes)
    finish(fig, axes, 'tabular_schedule')

def neural():
    data = np.load(ROOT/'neural/neural_stationary_results.npz')
    fig, axes = plt.subplots(1,2,figsize=(6.8,2.65),layout='constrained')
    names = ['Bounded noise', 'Student-$t$ noise']
    for arm, color in enumerate(COLORS):
        vals = np.sort(data['v_relative_step'][arm].ravel())
        ccdf = 1 - np.arange(len(vals))/len(vals)
        idx = np.unique(np.r_[np.linspace(0,len(vals)-1,1200).astype(int),
                              np.arange(len(vals)-1000,len(vals))])
        axes[0].plot(vals[idx],ccdf[idx],color=color,lw=1.5,label=names[arm])
        for group,key in enumerate(['v_relative_step','theta_relative_step']):
            maxima = data[key][arm].max(axis=0)*100
            loc = group+(arm-.5)*.30
            axes[1].scatter(loc+np.linspace(-.06,.06,len(maxima)),maxima,
                            color=color,s=13,alpha=.7,edgecolors='none')
            axes[1].plot([loc-.10,loc+.10],[np.median(maxima)]*2,color=color,lw=2)
    axes[0].set(title='(a) Second-moment jump tail',xscale='log',yscale='log',
                xlabel=r'Relative second-moment jump $J_v$',ylabel='Empirical exceedance fraction')
    axes[0].legend(frameon=False,loc='lower left')
    axes[1].set(title='(b) Largest changes in each run',yscale='log',
                xticks=[0,1],xticklabels=[r'Second moment $v$',r'Parameters $\theta$'],
                ylabel='Largest relative change (%)')
    axes[1].text(.98,.96,'16 seeds',ha='right',va='top',fontsize=8,
                 transform=axes[1].transAxes)
    finish(fig, axes, 'neural_stationary_noise')

def language_model():
    data = np.load(ROOT/'language_model/results.npz')
    tail, targets, mle, lambdas = (data[k] for k in ['tail_mean','target','mle','lambdas'])
    fig, axes = plt.subplots(1,2,figsize=(6.8,2.65),layout='constrained')
    names = ['Uniform sampling','Hard-token sampling']
    for arm,color in enumerate(COLORS):
        pred = np.linalg.norm(targets[arm]-mle,axis=-1)
        means=[];errors=[]
        for j in range(len(lambdas)):
            displacement = targets[arm,j]-mle
            if np.linalg.norm(displacement)>1e-9:
                direction=displacement/np.linalg.norm(displacement)
            else:
                direction=(targets[arm,-1]-mle)/np.linalg.norm(targets[arm,-1]-mle)
            vals=(tail[arm,j]-mle)@direction
            means.append(vals.mean())
            errors.append(1.96*vals.std(ddof=1)/np.sqrt(len(vals)))
        axes[0].plot(lambdas,pred,color=color,lw=1.5,ls='--',label=names[arm])
        axes[0].errorbar(lambdas,means,yerr=errors,fmt='o',color=color,ms=3.5,
                         capsize=2,elinewidth=.8)
    axes[0].set(title='(a) Decay-induced equilibrium shift',xlabel=r'Weight decay $\lambda$',
                ylabel=r'Projected shift from $c_0$')
    axes[0].legend(frameon=False,loc='upper left')
    axes[0].text(.98,.03,'Dashed: equilibrium\nPoints: AdamW',ha='right',va='bottom',
                 fontsize=7.5,transform=axes[0].transAxes)
    j=-1
    separation=targets[1,j]-targets[0,j]
    direction=separation/np.linalg.norm(separation)
    for arm,color in enumerate(COLORS):
        vals=(tail[arm,j]-targets[0,j])@direction
        axes[1].scatter(arm+np.linspace(-.12,.12,len(vals)),vals,color=color,
                        s=15,alpha=.72,edgecolors='none')
        pred=float((targets[arm,j]-targets[0,j])@direction)
        axes[1].plot([arm-.24,arm+.24],[pred]*2,color=color,lw=1.5,ls='--')
        axes[1].errorbar(arm,vals.mean(),yerr=1.96*vals.std(ddof=1)/np.sqrt(len(vals)),
                         fmt='ks',ms=3.5,capsize=3,elinewidth=.8)
    axes[1].set(title='(b) Fitted biases under two samplers',xticks=[0,1],
                xticklabels=['Uniform','Hard-token'],ylabel='Common projection of fitted bias')
    axes[1].text(.5,.55,r'$\lambda=0.1$; all 16 seeds',ha='center',va='center',
                 fontsize=8,transform=axes[1].transAxes)
    finish(fig, axes, 'language_model_sampling_bias')

if __name__=='__main__':
    tabular(); neural(); language_model()
    sources=['tabular/final/raw.npz','neural/neural_stationary_results.npz',
             'language_model/results.npz']
    (HERE/'figure_source_hashes.json').write_text(json.dumps({
        source:hashlib.sha256((ROOT/source).read_bytes()).hexdigest() for source in sources
    },indent=2)+'\n')
