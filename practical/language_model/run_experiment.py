"""Same-loss, different-sampler AdamW experiment on frozen GPT-2 outputs.

Adds 16 output-logit biases to a frozen GPT-2-medium. The loss remains the
exact full-vocabulary next-token cross entropy, not a 17-class replacement.
"""
import os
os.environ.setdefault('MPLCONFIGDIR', '/tmp/adamw-practical-matplotlib')
from pathlib import Path
import argparse
import json
import platform
import time
import numpy as np
from scipy.optimize import root
from scipy.special import softmax
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent

def setup():
    data = np.load(ROOT/'cached_predictions.npz')
    P = data['train_p0']
    Y = (data['train_target_ids'][:, None] == data['token_ids'][None, :]).astype(float)
    N, K = P.shape
    # Hard-token oversampling is fixed from the pretrained model, never adaptive.
    hard = np.zeros(N, bool)
    hard[np.argsort(-data['train_logp_y'], kind='stable')[-N//4:]] = True
    q = np.stack([np.full(N,1/N), np.where(hard, .90/hard.sum(), .10/(~hard).sum())])
    assert np.allclose(q.sum(axis=1), 1)
    return data, P, Y, q, hard

def probabilities(bias, P):
    eb = np.exp(bias)
    Z = 1 + np.sum(P*(eb-1), axis=-1, keepdims=True)
    return P*eb/Z

def quantities(bias, P, Y, q, batch):
    prob = probabilities(bias, P)
    gradient_i = prob-Y
    mu = gradient_i.mean(axis=0)
    second = np.sum(gradient_i**2 / q[:,None],axis=0)/len(P)**2
    S = second/batch + (1-1/batch)*mu**2
    return mu, S

def loss(bias, P, Y, base_lp):
    return float(np.mean(-base_lp - Y@bias + np.log1p(P@np.expm1(bias))))

def equilibria(P,Y,q,lambdas,batch,eps,a,b):
    K=P.shape[1]
    mle=root(lambda x: quantities(x,P,Y,q[0],batch)[0],np.zeros(K),tol=1e-11)
    assert np.linalg.norm(mle.fun)<1e-9
    roots=np.zeros((2,len(lambdas),K)); eigen=np.zeros((2,len(lambdas)))
    maxres=0.
    for mode in range(2):
        for j,decay in enumerate(lambdas):
            drift=lambda x: quantities(x,P,Y,q[mode],batch)[0]+decay*(eps+np.sqrt(quantities(x,P,Y,q[mode],batch)[1]))*x
            r=root(drift,mle.x,tol=1e-10)
            maxres=max(maxres,float(np.linalg.norm(r.fun)))
            assert np.linalg.norm(r.fun)<1e-8
            roots[mode,j]=r.x
            mu,S=quantities(r.x,P,Y,q[mode],batch)
            prob=probabilities(r.x,P)
            H=np.diag(prob.mean(0))-prob.T@prob/len(P)
            delta=1e-5
            dS=np.column_stack([(quantities(r.x+np.eye(K)[k]*delta,P,Y,q[mode],batch)[1]-quantities(r.x-np.eye(K)[k]*delta,P,Y,q[mode],batch)[1])/(2*delta) for k in range(K)])
            J=np.block([[-decay*np.eye(K),-np.diag(1/(eps+np.sqrt(S))),np.diag(mu/(2*np.sqrt(S)*(eps+np.sqrt(S))**2))],
                        [a*H,-a*np.eye(K),np.zeros((K,K))],
                        [b*dS,np.zeros((K,K)),-b*np.eye(K)]])
            eigen[mode,j]=np.linalg.eigvals(J).real.max()
    assert np.all(eigen<0)
    return mle.x,roots,eigen,maxres

def validate(P,Y,q):
    rng=np.random.default_rng(101)
    bias=rng.normal(0,.2,size=P.shape[1])
    g=probabilities(bias,P)-Y
    errors=[float(np.max(np.abs(np.sum(qi[:,None]*g/(len(P)*qi[:,None]),axis=0)-g.mean(0)))) for qi in q]
    assert max(errors)<1e-12
    # Independently construct a complete small softmax to check cached-loss algebra.
    logits=rng.normal(size=(7,31));selected=np.arange(6);targets=rng.integers(0,31,size=7)
    fullp=softmax(logits,axis=1);shift=rng.normal(size=6)
    changed=logits.copy();changed[:,selected]+=shift
    pred=probabilities(shift,fullp[:,selected])
    assert np.max(np.abs(pred-softmax(changed,axis=1)[:,selected]))<1e-12
    nll=-np.log(softmax(changed,axis=1)[np.arange(7),targets]).mean()
    yy=(targets[:,None]==selected[None,:]).astype(float)
    assert abs(nll-loss(shift,fullp[:,selected],yy,np.log(fullp[np.arange(7),targets])))<1e-12
    return errors

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--pilot',action='store_true');args=parser.parse_args()
    started=time.time()
    data,P,Y,q,hard=setup();N,K=P.shape
    batch=16;eps=.01;a=5.;b=1.
    lambdas=np.array([0.,.01,.03,.1])
    errors=validate(P,Y,q)
    mle,targets,eigen,maxres=equilibria(P,Y,q,lambdas,batch,eps,a,b)
    print('MLE',mle,flush=True)
    print('Predicted distance to MLE',np.linalg.norm(targets-mle,axis=-1),flush=True)
    print('Between-sampler equilibrium separation',np.linalg.norm(targets[0]-targets[1],axis=-1),flush=True)
    print('Max stability eigenvalues',eigen,flush=True)
    if args.pilot:
        (ROOT/'pilot_equilibria.json').write_text(json.dumps({'lambdas':lambdas.tolist(),'distance_to_mle':np.linalg.norm(targets-mle,axis=-1).tolist(),'sampler_separation':np.linalg.norm(targets[0]-targets[1],axis=-1).tolist(),'stability_eigenvalues':eigen.tolist()},indent=2))
        return
    seeds=list(range(3100,3116));runs=len(seeds);steps=300000
    eta=.02;n0=1000.;power=.7
    # Each seed has independent sampler streams; decay settings reuse that seed's
    # samples to permit paired comparisons. No trajectory is selected for plotting.
    rng=[[np.random.default_rng(np.random.SeedSequence([seed,mode])) for seed in seeds] for mode in range(2)]
    bias=np.zeros((2,len(lambdas),runs,K));mt=np.zeros_like(bias);vt=np.zeros_like(bias)
    Ac=Bc=0.;timegrid=0.;stride=100
    snapshots=[];moments=[];second=[];times=[];indices=[]
    cdf=np.cumsum(q,axis=1);weights=1/(N*q)
    positions=np.zeros((2,len(lambdas),runs,K));positions2=np.zeros_like(positions);tailcount=0
    for n in range(1,steps+1):
        h=eta*(1+(n-1)/n0)**(-power)
        alpha=1-a*h;beta=1-b*h
        Ac=Ac+(1-Ac)*a*h;Bc=Bc+(1-Bc)*b*h
        for mode in range(2):
            u=np.stack([r.random(batch) for r in rng[mode]])
            idx=np.searchsorted(cdf[mode],u,side='right')
            eb=np.exp(bias[mode,:, :,None,:])
            pp=P[idx][None,...]
            pb=pp*eb/(1+np.sum(pp*(eb-1),axis=-1,keepdims=True))
            g=((pb-Y[idx][None,...])*weights[mode,idx][None,:,:,None]).mean(axis=2)
            mt[mode]=alpha*mt[mode]+(1-alpha)*g
            vt[mode]=beta*vt[mode]+(1-beta)*g*g
        bias-=h*(mt/Ac/(eps+np.sqrt(vt/Bc))+lambdas[None,:,None,None]*bias)
        timegrid+=h
        assert np.all(np.isfinite(bias))
        if n>steps-5000:
            positions+=bias;positions2+=bias*bias;tailcount+=1
        if n%stride==0 or n==1:
            snapshots.append(bias.copy());moments.append((mt/Ac).copy());second.append((vt/Bc).copy())
            times.append(timegrid);indices.append(n)
        if n%10000==0:
            print('step',n,'seconds',round(time.time()-started,1),'t',round(timegrid,2),flush=True)
    trace=np.stack(snapshots);tail=positions/tailcount
    np.savez_compressed(ROOT/'results.npz',bias=trace,m=np.stack(moments),v=np.stack(second),
                        time=np.array(times),steps=np.array(indices),seeds=seeds,lambdas=lambdas,
                        target=targets,mle=mle,tail_mean=tail,tail_sd=np.sqrt(np.maximum(positions2/tailcount-tail**2,0)),
                        q=q,hard_mask=hard,stability_eigenvalues=eigen)
    results={
        'mean_bias_distance_to_mle': np.linalg.norm(tail.mean(2)-mle,axis=-1).tolist(),
        'mean_bias_error_to_predicted_equilibrium': np.linalg.norm(tail.mean(2)-targets,axis=-1).tolist(),
        'observed_between_sampler_distance':np.linalg.norm(tail[0].mean(1)-tail[1].mean(1),axis=-1).tolist(),
        'predicted_between_sampler_distance':np.linalg.norm(targets[0]-targets[1],axis=-1).tolist(),
        'validation_nll_at_seed_mean_tail_bias':[[loss(tail[mode,j].mean(0),data['validation_p0'],(data['validation_target_ids'][:,None]==data['token_ids'][None,:]).astype(float),data['validation_logp_y']) for j in range(len(lambdas))] for mode in range(2)],
        'base_validation_nll':float(-data['validation_logp_y'].mean()),
        'root_residual_max':maxres, 'max_eigenvalues':eigen.tolist(), 'unbiased_gradient_check_errors':errors}
    meta={'experiment':'GPT-2-medium output-bias adaptation under importance-corrected hard-token sampling',
          'runs_per_condition':runs,'seeds':seeds,'steps':steps,'batch_size':batch,'lambda':lambdas.tolist(),
          'eta':eta,'step_schedule':'eta * (1+(n-1)/1000)^(-0.7)','a':a,'b':b,'epsilon':eps,
          'memory':'alpha_n=1-a*h_n; beta_n=1-b*h_n; exact product bias correction; zero initial uncorrected moments',
          'initial_bias':'all zero','samplers':['uniform tokens','hardest pretrained-loss quartile receives 90% probability'],
          'importance_weight':'1/(N*q_i); minibatch mean is unbiased for identical full empirical objective',
          'saved_stride':stride,'event_or_residence_claim':False,'tail_mean_updates':5000,
          'interval':'95% pointwise normal interval across 16 independent optimizer seeds; paired across lambda values',
          'result':results,'elapsed_seconds':time.time()-started,'python':platform.python_version(),'numpy':np.__version__,
          'limitations':['16 added output biases only; pretrained backbone frozen','4096 train and 1024 validation token predictions from fixed WikiText-2 slices','finite run, no general LLM convergence or asymptotic exponent claim','numerical local linear stability checked; global theorem hypotheses not fully certified']}
    (ROOT/'metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
    make_plot(trace,np.array(times),lambdas,targets,mle,tail)
    print(json.dumps(results,indent=2))

def make_plot(trace,times,lambdas,targets,mle,tail):
    plt.rcParams.update({'font.family':'serif','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
    colors=['#2166ac','#d95f02'];names=['Uniform sampling','Hard-token oversampling']
    fig,ax=plt.subplots(1,3,figsize=(12.6,3.7),layout='constrained')
    # Signed projection on deterministic bias displacement avoids positive norm
    # bias from stochastic dispersion, and retains the full vector information
    # in the companion second panel and raw files.
    for mode in range(2):
        pred=np.linalg.norm(targets[mode]-mle,axis=-1)
        value=[];err=[]
        for j in range(len(lambdas)):
            d=targets[mode,j]-mle
            direction=d/np.linalg.norm(d) if np.linalg.norm(d)>1e-9 else (targets[mode,-1]-mle)/np.linalg.norm(targets[mode,-1]-mle)
            v=(tail[mode,j]-mle)@direction
            value.append(v.mean());err.append(1.96*v.std(ddof=1)/np.sqrt(len(v)))
        ax[0].plot(lambdas,pred,color=colors[mode],lw=1.7,label=names[mode]+' (equilibrium)')
        ax[0].errorbar(lambdas,value,yerr=err,fmt='o',ms=4,capsize=3,color=colors[mode],label=names[mode]+' (AdamW)')
    ax[0].set(xlabel='Weight decay $\\lambda$',ylabel='Shift along equilibrium-bias direction',title='(a) Same objective, different equilibrium')
    ax[0].legend(fontsize=7,loc='upper left')
    j=-1
    for mode in range(2):
        d=targets[mode,j]-mle;direction=d/np.linalg.norm(d)
        projected=(trace[:,mode,j]-mle)@direction
        mean=projected.mean(1);se=1.96*projected.std(1,ddof=1)/np.sqrt(projected.shape[1])
        ax[1].plot(times,mean,color=colors[mode],label=names[mode])
        ax[1].fill_between(times,mean-se,mean+se,color=colors[mode],alpha=.16)
        ax[1].axhline(np.linalg.norm(d),color=colors[mode],ls='--',lw=1)
    ax[1].set(xlabel='Accumulated time',ylabel='Shift along equilibrium-bias direction',title='(b) Approaching predicted biased states')
    ax[1].text(.98,.97,'$\\lambda=0.1$; dashed: equilibrium',transform=ax[1].transAxes,ha='right',va='top',fontsize=8)
    # A common projection exhibits actual separation in parameter coordinates.
    d=targets[1,j]-targets[0,j];direction=d/np.linalg.norm(d)
    for mode in range(2):
        v=(tail[mode,j]-targets[0,j])@direction
        jitter=np.linspace(-.12,.12,len(v))
        ax[2].scatter(mode+jitter,v,color=colors[mode],alpha=.7,s=18)
        pred=float((targets[mode,j]-targets[0,j])@direction)
        ax[2].plot([mode-.25,mode+.25],[pred,pred],color=colors[mode],lw=2,ls='--')
        ax[2].errorbar(mode,v.mean(),yerr=1.96*v.std(ddof=1)/np.sqrt(len(v)),fmt='ks',ms=5,capsize=4)
    ax[2].set(xticks=[0,1],xticklabels=['Uniform','Hard-token'],ylabel='Common projection of final bias',title='(c) All 16 seeds; identical objective')
    for a in ax:a.grid(alpha=.18)
    fig.suptitle('Pretrained GPT-2 medium (355M): tuning 16 output biases on WikiText-2',fontsize=12)
    fig.savefig(ROOT/'language_model_sampling_bias.pdf',bbox_inches='tight')
    fig.savefig(ROOT/'language_model_sampling_bias.png',dpi=220,bbox_inches='tight')
    plt.close(fig)

if __name__=='__main__':main()
