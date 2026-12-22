"""Stationary equal-variance label-noise comparison on the same real-data MLP."""
from pathlib import Path
import json,time,hashlib
import numpy as np
import matplotlib.pyplot as plt
from run_neural import ROOT, CONFIG, gradient, predict, update, summarize

def run():
    start=time.time()
    cfg=dict(CONFIG)
    cfg.update(noise_df=3.5,noise_sd=1.0,noise_burnin=2000,noise_observation_steps=8000,
               noise_seeds=list(range(5100,5116)))
    base=np.load(ROOT/'neural_results.npz')
    data=np.loadtxt(ROOT.parent/'data'/'winequality-red.csv',delimiter=';',skiprows=1)
    x=(data[:,:-1]-base['xmean'])/base['xstd'];y=(data[:,-1]-base['ymean'])/base['ystd']
    xt,yt=x[base['train_indices']],y[base['train_indices']]
    xv,yv=x[base['test_indices']],y[base['test_indices']]
    count=len(cfg['noise_seeds']);d=xt.shape[1];hidden=cfg['hidden']
    rngs=[np.random.default_rng(s) for s in cfg['noise_seeds']]
    theta=np.stack([base['pretrained_theta'].copy()]*2)
    m=np.stack([base['pretrained_m'].copy()]*2)
    v=np.stack([base['pretrained_v'].copy()]*2)
    n=cfg['noise_observation_steps'];warm=cfg['noise_burnin']
    out={key:np.zeros((2,n,count)) for key in ['gradient_norm','v_relative_step','theta_relative_step','v_norm','theta_norm','max_noise']}
    mse=[];eval_steps=[]
    for j in range(warm+n):
        step=cfg['pretrain_steps']+j+1
        batch=np.stack([r.integers(len(yt),size=cfg['batch_size']) for r in rngs])
        normalizer=cfg['noise_sd']*np.sqrt((cfg['noise_df']-2)/cfg['noise_df'])
        heavy=np.stack([r.standard_t(cfg['noise_df'],size=cfg['batch_size']) for r in rngs])*normalizer
        bounded=np.stack([2*r.integers(2,size=cfg['batch_size'])-1 for r in rngs])*cfg['noise_sd']
        for b,noise in enumerate([bounded,heavy]):
            g=gradient(theta[b],xt[batch],yt[batch]+noise,d,hidden)
            next_theta,next_m,next_v=update(theta[b],m[b],v[b],g,step,cfg)
            if j>=warm:
                idx=j-warm
                current_v=v[b]/(1-(1-cfg['b']*cfg['learning_rate'])**(step-1))
                corrected_v=next_v/(1-(1-cfg['b']*cfg['learning_rate'])**step)
                out['gradient_norm'][b,idx]=np.linalg.norm(g,axis=1)
                out['v_relative_step'][b,idx]=np.linalg.norm(corrected_v-current_v,axis=1)/np.linalg.norm(current_v,axis=1)
                out['theta_relative_step'][b,idx]=np.linalg.norm(next_theta-theta[b],axis=1)/np.linalg.norm(theta[b],axis=1)
                out['v_norm'][b,idx]=np.linalg.norm(corrected_v,axis=1)
                out['theta_norm'][b,idx]=np.linalg.norm(next_theta,axis=1)
                out['max_noise'][b,idx]=np.max(np.abs(noise),axis=1)
            theta[b],m[b],v[b]=next_theta,next_m,next_v
        if j>=warm and (j-warm)%100==0:
            mse.append([np.mean((predict(theta[b],np.broadcast_to(xv,(count,)+xv.shape),d,hidden)-yv)**2,axis=1)*float(base['ystd'])**2 for b in range(2)])
            eval_steps.append(j-warm+1)
    np.savez_compressed(ROOT/'neural_stationary_results.npz',**out,
                        test_mse=np.array(mse),evaluation_steps=eval_steps,
                        final_theta=theta,final_m=m,final_v=v)
    summaries={}
    for b,name in enumerate(['bounded','student_t']):
        summaries[name]={key:summarize(out[key][b].max(axis=0)) for key in ['gradient_norm','v_relative_step','theta_relative_step']}
        summaries[name]['observed_updates']=n*count
        summaries[name]['observed_individual_noise_samples']=n*count*cfg['batch_size']
    metadata=dict(config=cfg,results=summaries,runtime_seconds=time.time()-start,
                  definitions={'gradient_norm':'Euclidean norm of the averaged minibatch gradient.',
                               'v_relative_step':'||v_(n+1)-v_n||_2/||v_n||_2, using bias-corrected v.',
                               'theta_relative_step':'||theta_(n+1)-theta_n||_2/||theta_n||_2.'},
                  interpretation='Stationary iid label noise; both laws have zero mean and variance one in standardized target units. They therefore preserve the expected squared-loss gradient and its second moment at every fixed parameter. Only higher moments/tails differ.',
                  moment_condition='Student t(3.5) has finite third absolute moment but infinite fourth moment, fitting p=1.5 in the draft. Local gradient third moments exist for this smooth finite-data MLP. Global convergence/stability assumptions are not certified.',
                  limitations=['Observed sample-tail differences do not establish a residence exponent.',
                               'One-step relative component changes are not equilibrium exits.',
                               'Both the MLP and optimizer remain stochastic; no point limit is claimed.',
                               'Across-update samples in an optimizer trajectory are dependent; CCDF curves are descriptive, not confidence bands.'])
    (ROOT/'stationary_metadata.json').write_text(json.dumps(metadata,indent=2))
    plot(out,cfg)
    print(json.dumps(metadata,indent=2))

def plot(out,cfg):
    plt.rcParams.update({'font.family':'serif','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
    fig,axs=plt.subplots(1,3,figsize=(12.8,3.7),layout='constrained')
    colors=['#2166ac','#d87521'];names=['Bounded noise','Student-t noise (df = 3.5)']
    for b,(color,name) in enumerate(zip(colors,names)):
        vals=np.sort(out['v_relative_step'][b].ravel())
        surv=1-np.arange(len(vals))/len(vals)
        # Display every quantile on an even grid plus all top 1,000 observations.
        idx=np.unique(np.r_[np.linspace(0,len(vals)-1,1200).astype(int),np.arange(len(vals)-1000,len(vals))])
        axs[0].plot(vals[idx],surv[idx],color=color,lw=1.6,label=name)
        for ax,key in zip(axs[1:],['v_relative_step','theta_relative_step']):
            maxima=np.max(out[key][b],axis=0)
            xpos=b+np.linspace(-.08,.08,len(maxima))
            ax.scatter(xpos,maxima,color=color,s=25,alpha=.8)
            ax.hlines(np.median(maxima),b-.16,b+.16,color=color,lw=3)
    axs[0].set_title('(a) Second-moment jump tail',loc='left')
    axs[0].set_xscale('log');axs[0].set_yscale('log')
    axs[0].set_xlabel(r'$\|v_{n+1}-v_n\|_2/\|v_n\|_2$')
    axs[0].set_ylabel('Empirical exceedance fraction')
    axs[0].legend(frameon=False,fontsize=8,loc='lower left')
    axs[1].set_title('(b) Largest second-moment jump',loc='left')
    axs[2].set_title('(c) Largest parameter step',loc='left')
    axs[1].set_ylabel('Maximum relative change per run')
    axs[2].set_ylabel('Maximum relative change per run')
    for ax in axs[1:]:
        ax.set_xticks([0,1],['Bounded','Student-t'])
        ax.set_yscale('log')
    for ax in axs: ax.grid(alpha=.2)
    fig.savefig(ROOT/'neural_stationary_noise.pdf',bbox_inches='tight')
    fig.savefig(ROOT/'neural_stationary_noise.png',dpi=220,bbox_inches='tight')
    plt.close(fig)

if __name__=='__main__':run()
