"""Real-data AdamW schedule experiment; run with Python 3.12.

Every update is monitored. A single minibatch stream is shared by the two
schedules within each independent seed; intervals across seeds are pointwise.
"""
from pathlib import Path
import os
os.environ.setdefault('MPLCONFIGDIR', '/tmp/adamw-practical-matplotlib')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
import argparse
import hashlib
import json
import platform
import time
import numpy as np
import scipy
from scipy.optimize import root
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / 'data' / 'winequality-red.csv'


def load_data():
    raw = np.loadtxt(DATA, delimiter=';', skiprows=1)
    # Fixed preprocessing of the full training dataset: this is an optimization
    # experiment, without model selection or predictive generalization claims.
    xx, yy = raw[:, :-1], raw[:, -1]
    x = np.column_stack(((xx-xx.mean(0))/xx.std(0), np.ones(len(raw))))
    y = (yy-yy.mean())/yy.std()
    return x, y


def equilibrium(x, y, batch, decay, eps):
    a, c = x.T @ x / len(x), x.T @ y / len(x)
    def grad_second(w):
        residual = x @ w-y
        mu = a @ w-c
        single = (x*x).T @ (residual*residual)/len(x)
        second = mu*mu+(single-mu*mu)/batch
        return mu, second
    def balance(w):
        mu, second = grad_second(w)
        return mu+decay*(eps+np.sqrt(second))*w
    ols = np.linalg.solve(a, c)
    sol = root(balance, ols, tol=1e-11)
    assert sol.success and np.linalg.norm(balance(sol.x)) < 1e-9
    m, v = grad_second(sol.x)
    # Verify local stability of the full-state autonomous field numerically.
    def field(z):
        w, mm, vv = np.split(z, 3)
        mu, second = grad_second(w)
        return np.r_[-mm/(eps+np.sqrt(vv))-decay*w,
                     5*(mu-mm), second-vv]
    z = np.r_[sol.x, m, v]
    delta = 1e-6
    jac = np.column_stack([(field(z+delta*np.eye(len(z))[j])-
                            field(z-delta*np.eye(len(z))[j]))/(2*delta)
                           for j in range(len(z))])
    max_real = float(np.max(np.linalg.eigvals(jac).real))
    assert max_real < 0
    return sol.x, m, v, a, c, ols, max_real


def run(steps=60000, runs=24, tag='final'):
    started = time.time()
    x, y = load_data()
    batch, h0, a_rate, b_rate = 16, .02, 5., 1.
    decay, eps, n0, power = .01, .01, 2000., .7
    wstar, mstar, vstar, hessian, c, ols, max_real = equilibrium(x,y,batch,decay,eps)
    d = x.shape[1]
    # Seed enumeration is fixed; no run is discarded.
    seeds = np.arange(2026112800, 2026112800+runs)
    rngs = [np.random.default_rng(int(seed)) for seed in seeds]
    w = np.zeros((2,runs,d)); m=np.zeros_like(w); v=np.zeros_like(w)
    prod_a = np.ones(2); prod_b=np.ones(2)
    distances=np.empty((2,steps,runs)); state_distances=np.empty_like(distances)
    losses=np.empty_like(distances); times=np.zeros((2,steps)); stepsizes=np.empty((2,steps))
    stride=25
    saved_steps=np.unique(np.r_[np.arange(1,steps+1,stride),steps])
    full_states=np.empty((2,len(saved_steps),runs,3,d))
    saved_idx=0
    # Initial sample stream is identical between schedule arms for a given seed.
    for step in range(steps):
        indices=np.stack([rng.integers(len(x),size=batch) for rng in rngs])
        xb,yb=x[indices],y[indices]
        hh=np.array([h0,h0*(1+step/n0)**(-power)])
        alpha=1-a_rate*hh; beta=1-b_rate*hh
        prod_a*=alpha; prod_b*=beta
        residual=np.einsum('srd,rbd->srb',w,xb)-yb[None]
        g=np.einsum('srb,rbd->srd',residual,xb)/batch
        m=alpha[:,None,None]*m+(1-alpha)[:,None,None]*g
        v=beta[:,None,None]*v+(1-beta)[:,None,None]*g*g
        corrected_m=m/(1-prod_a)[:,None,None]
        corrected_v=v/(1-prod_b)[:,None,None]
        w-=hh[:,None,None]*(corrected_m/(eps+np.sqrt(corrected_v))+decay*w)
        distances[:,step]=np.linalg.norm(w-wstar,axis=-1)
        state_distances[:,step]=np.sqrt(np.sum((w-wstar)**2+(corrected_m-mstar)**2+(corrected_v-vstar)**2,axis=-1))
        losses[:,step]=.5*(np.einsum('srd,de,sre->sr',w,hessian,w)-2*np.einsum('srd,d->sr',w,c)+np.mean(y*y))
        stepsizes[:,step]=hh
        times[:,step]=hh+(times[:,step-1] if step else 0)
        if step+1==saved_steps[saved_idx]:
            full_states[:,saved_idx,:]=np.stack((w,corrected_m,corrected_v),axis=-2)
            saved_idx+=1
        if (step+1)%10000==0:
            print(f'{tag}: {step+1}/{steps} updates; elapsed {time.time()-started:.1f}s',flush=True)
    out=HERE/tag;out.mkdir(exist_ok=True)
    np.savez_compressed(out/'raw.npz',seeds=seeds,distances=distances,
        state_distances=state_distances,losses=losses,stepsizes=stepsizes,times=times,
        saved_steps=saved_steps,full_states=full_states,wstar=wstar,mstar=mstar,
        vstar=vstar,ols=ols,hessian=hessian,x=x,y=y)
    # Independent-run uncertainty, not successive observations treated as iid.
    tail=slice(int(.8*steps),steps)
    tail_rms=np.sqrt(np.mean(distances[:,tail]**2,axis=1))
    tail_ratio=tail_rms[1]/tail_rms[0]
    loss_at_star=float(.5*np.mean((x@wstar-y)**2))
    cfg=dict(dataset='UCI Wine Quality, red variant',dataset_url='https://archive.ics.uci.edu/dataset/186/wine+quality',
        data_sha256=hashlib.sha256(DATA.read_bytes()).hexdigest(),seed_list=seeds.tolist(),
        n_data=len(y),dimension=d,minibatch_size=batch,sampling='iid with replacement, paired within seed',
        schedules=['constant h=0.02','h_n=0.02*(1+(n-1)/2000)^(-0.7)'],a=a_rate,b=b_rate,
        epsilon=eps,weight_decay=decay,steps=steps,runs=runs,memory='alpha_n=1-a*h_n; beta_n=1-b*h_n',
        bias_correction='products of varying alpha_n and beta_n',initialization='parameters and uncorrected moments zero',
        precision='float64',saved_state_stride=stride,all_step_metrics=['parameter_distance','unscaled_full_state_distance','training_half_mse'],
        stopping='fixed number of updates; all runs retained; no censoring',
        uncertainty='pointwise 25th/75th percentiles across independent seeds; paired schedules; time points dependent',
        equilibrium=wstar.tolist(),equilibrium_m=mstar.tolist(),equilibrium_v=vstar.tolist(),
        equilibrium_max_real_jacobian_eigenvalue=max_real,loss_at_equilibrium=loss_at_star,
        accumulated_times=times[:,-1].tolist(),final_step_sizes=stepsizes[:,-1].tolist(),
        tail_interval_updates=[int(.8*steps)+1,steps],tail_rms_by_run=tail_rms.tolist(),
        tail_rms_means=tail_rms.mean(1).tolist(),tail_rms_ratio_by_run=tail_ratio.tolist(),
        endpoint_distances=distances[:,-1].tolist(),runtime_seconds=time.time()-started,
        python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,
        matplotlib=matplotlib.__version__,platform=platform.platform(),processor=platform.machine(),
        code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (out/'metadata.json').write_text(json.dumps(cfg,indent=2))
    print(json.dumps({k:cfg[k] for k in ['tail_rms_means','accumulated_times','final_step_sizes','runtime_seconds']},indent=2),flush=True)
    make_plot(out)


def make_plot(out):
    raw=np.load(out/'raw.npz'); meta=json.loads((out/'metadata.json').read_text())
    all_distances=raw['distances']; all_losses=raw['losses']; all_times=raw['times']
    plt.rcParams.update({'font.family':'serif','font.size':10,'axes.spines.top':False,
                         'axes.spines.right':False,'pdf.fonttype':42,'ps.fonttype':42})
    fig,axs=plt.subplots(1,3,figsize=(12,3.5),constrained_layout=True)
    labels=['Constant steps','Decreasing steps'];colors=['#2166ac','#d6604d']
    n=all_distances.shape[1]
    # Nonoverlapping update blocks for display only; all-step metrics are saved.
    bins=np.array_split(np.arange(n),120)
    update=np.array([np.mean(ii+1) for ii in bins])
    for arm,(label,col) in enumerate(zip(labels,colors)):
        loss=np.array([all_losses[arm,ii].mean(0) for ii in bins])
        dist=np.array([np.sqrt(np.mean(all_distances[arm,ii]**2,axis=0)) for ii in bins])
        tt=np.array([all_times[arm,ii].mean() for ii in bins])
        for ax,xx,values in [(axs[0],update,loss),(axs[1],update,dist),(axs[2],tt,dist)]:
            ax.plot(xx,np.median(values,axis=1),color=col,label=label,lw=1.7)
            ax.fill_between(xx,*np.quantile(values,[.25,.75],axis=1),color=col,alpha=.18,lw=0)
    axs[0].axhline(meta['loss_at_equilibrium'],color='.3',ls='--',lw=1,label='ODE equilibrium loss')
    axs[0].set(title='(a) Loss can appear settled',xlabel='Optimizer updates',ylabel='Training loss (half MSE)')
    axs[1].set(title='(b) Parameter fluctuations persist',xlabel='Optimizer updates',ylabel=r'RMS distance $\|w-w_\lambda\|_2$')
    axs[2].set(title='(c) Same accumulated-time scale',xlabel=r'Accumulated time $\sum_{k\leq n}h_k$',ylabel=r'RMS distance $\|w-w_\lambda\|_2$')
    for ax in axs:
        ax.set_xscale('log');ax.grid(alpha=.15)
    axs[1].set_yscale('log');axs[2].set_yscale('log')
    axs[0].legend(frameon=False,fontsize=8,loc='center right')
    axs[1].legend(frameon=False,fontsize=8)
    fig.savefig(out/'tabular_schedule.pdf',bbox_inches='tight')
    fig.savefig(out/'tabular_schedule.png',dpi=200,bbox_inches='tight')
    plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--steps',type=int,default=60000)
    parser.add_argument('--runs',type=int,default=24);parser.add_argument('--tag',default='final')
    args=parser.parse_args();run(args.steps,args.runs,args.tag)
