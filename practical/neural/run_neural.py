"""Paired, prespecified outlier-batch experiment on a real-data tanh regressor.

Every seed is retained; curves compare branches from the same optimizer state.
Run: python3.12 run_neural.py
"""
from pathlib import Path
import os
os.environ.setdefault("MPLCONFIGDIR", "/tmp/adamw-neural-matplotlib")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
import json
import time
import platform
import hashlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
CONFIG = dict(seeds=list(range(4100, 4116)), split_seed=20261128,
              train_fraction=0.8, hidden=16, batch_size=16,
              pretrain_steps=6000, response_steps=1000, learning_rate=0.01,
              a=10.0, b=1.0, epsilon=1e-8, weight_decay=0.01,
              outlier_shift_standardized=20.0,
              outlier_sample_position=0, clipped_gradient_quantile=0.95,
              clipping_reference_last_steps=1000, dtype="float64")

def unpack(theta, d, hidden):
    return (theta[:, :d*hidden].reshape(-1, d, hidden),
            theta[:, d*hidden:d*hidden+hidden],
            theta[:, d*hidden+hidden:d*hidden+2*hidden], theta[:, -1])

def predict(theta, x, d, hidden):
    w1, b1, w2, b2 = unpack(theta, d, hidden)
    hidden_y = np.tanh(np.einsum('sbd,sdh->sbh', x, w1)+b1[:, None, :])
    return np.einsum('sbh,sh->sb', hidden_y, w2)+b2[:, None]

def gradient(theta, x, y, d, hidden):
    w1, b1, w2, b2 = unpack(theta, d, hidden)
    z = np.tanh(np.einsum('sbd,sdh->sbh', x, w1)+b1[:, None, :])
    e = np.einsum('sbh,sh->sb', z, w2)+b2[:, None]-y
    ez = e[:, :, None]*w2[:, None, :]*(1-z*z)
    dw1 = np.einsum('sbd,sbh->sdh', x, ez)/x.shape[1]
    db1 = np.mean(ez, axis=1)
    dw2 = np.mean(e[:, :, None]*z, axis=1)
    db2 = np.mean(e, axis=1)[:, None]
    return np.concatenate([dw1.reshape(theta.shape[0], -1), db1, dw2, db2], axis=1)

def update(theta, m, v, g, step, c):
    h = c['learning_rate']
    alpha, beta = 1-c['a']*h, 1-c['b']*h
    m = alpha*m+(1-alpha)*g
    v = beta*v+(1-beta)*g*g
    corrected_m = m/(1-alpha**step)
    corrected_v = v/(1-beta**step)
    theta = theta-h*(corrected_m/(c['epsilon']+np.sqrt(corrected_v))
                    +c['weight_decay']*theta)
    return theta, m, v

def summarize(a):
    return dict(median=float(np.median(a)), q25=float(np.quantile(a,.25)),
                q75=float(np.quantile(a,.75)), minimum=float(np.min(a)), maximum=float(np.max(a)))

def run():
    start = time.time()
    c = CONFIG
    data_path = ROOT.parent/'data'/'winequality-red.csv'
    data = np.loadtxt(data_path, delimiter=';', skiprows=1)
    indices = np.random.default_rng(c['split_seed']).permutation(len(data))
    ntrain = int(c['train_fraction']*len(data))
    train, test = indices[:ntrain], indices[ntrain:]
    xm, xs = data[train,:-1].mean(0), data[train,:-1].std(0)
    ym, ys = data[train,-1].mean(), data[train,-1].std()
    x, y = (data[:,:-1]-xm)/xs, (data[:,-1]-ym)/ys
    xt, yt, xv, yv = x[train], y[train], x[test], y[test]
    d, hidden = xt.shape[1], c['hidden']
    seeds = c['seeds']; count = len(seeds)
    rngs = [np.random.default_rng(s) for s in seeds]
    theta = np.stack([np.concatenate([r.normal(0,1/np.sqrt(d),d*hidden),
                                     np.zeros(hidden), r.normal(0,1/np.sqrt(hidden),hidden),
                                     np.zeros(1)]) for r in rngs])
    # Numerical differentiation checks the actual multivariate MLP gradients.
    xx, yy = xt[:5][None], yt[:5][None]
    analytic = gradient(theta[:1], xx, yy,d,hidden)[0]
    errors=[]
    for j in [0,15,50,175,176,190,192,200,208]:
        plus, minus = theta[:1].copy(), theta[:1].copy()
        plus[0,j]+=1e-6;minus[0,j]-=1e-6
        fd=(np.mean((predict(plus,xx,d,hidden)-yy)**2)/2-
            np.mean((predict(minus,xx,d,hidden)-yy)**2)/2)/(2e-6)
        errors.append(abs(fd-analytic[j]))
    assert max(errors)<1e-7, errors
    m, v = np.zeros_like(theta), np.zeros_like(theta)
    saved_norms=[]; train_loss=[]
    for step in range(1,c['pretrain_steps']+1):
        batch=np.stack([r.integers(len(train),size=c['batch_size']) for r in rngs])
        g=gradient(theta,xt[batch],yt[batch],d,hidden)
        theta,m,v=update(theta,m,v,g,step,c)
        if step>c['pretrain_steps']-c['clipping_reference_last_steps']:
            saved_norms.append(np.linalg.norm(g,axis=1))
        if step%200==0:
            train_loss.append(np.mean((predict(theta,np.broadcast_to(xt,(count,)+xt.shape),d,hidden)-yt)**2,axis=1)*ys**2)
    base_theta,base_m,base_v=theta.copy(),m.copy(),v.copy()
    clip_threshold=np.quantile(np.stack(saved_norms),c['clipped_gradient_quantile'],axis=0)
    # Branches: clean, one outlier, and the same outlier with one clipped update.
    theta=np.stack([theta.copy()]*3);m=np.stack([m.copy()]*3);v=np.stack([v.copy()]*3)
    theta_scale=np.linalg.norm(base_theta,axis=1)
    v_scale=np.linalg.norm(base_v/(1-(1-c['b']*c['learning_rate'])**c['pretrain_steps']),axis=1)
    m_scale=np.maximum(np.linalg.norm(base_m/(1-(1-c['a']*c['learning_rate'])**c['pretrain_steps']),axis=1),1e-12)
    response_theta=np.zeros((3,c['response_steps']+1,count))
    response_v=np.zeros_like(response_theta);response_m=np.zeros_like(response_theta)
    v_magnitude=np.empty_like(response_theta);v_magnitude[:,0,:]=v_scale
    pred_mse=[]; eval_steps=[]
    intervention_g=None;intervention_labels=None
    for j in range(c['response_steps']):
        step=c['pretrain_steps']+j+1
        batch=np.stack([r.integers(len(train),size=c['batch_size']) for r in rngs])
        for branch in range(3):
            ybatch=yt[batch].copy()
            if j==0 and branch in [1,2]:
                ybatch[:,c['outlier_sample_position']]+=c['outlier_shift_standardized']
            g=gradient(theta[branch],xt[batch],ybatch,d,hidden)
            if j==0 and branch==1:
                intervention_g=g.copy()
                intervention_labels=np.stack([yt[batch[:,0]],ybatch[:,0]],axis=1)
            if j==0 and branch==2:
                g*=np.minimum(1,clip_threshold/np.linalg.norm(g,axis=1))[:,None]
            theta[branch],m[branch],v[branch]=update(theta[branch],m[branch],v[branch],g,step,c)
        for branch in range(3):
            response_theta[branch,j+1]=np.linalg.norm(theta[branch]-theta[0],axis=1)/theta_scale
            response_v[branch,j+1]=np.linalg.norm(v[branch]-v[0],axis=1)/(v_scale*(1-(1-c['b']*c['learning_rate'])**step))
            response_m[branch,j+1]=np.linalg.norm(m[branch]-m[0],axis=1)/(m_scale*(1-(1-c['a']*c['learning_rate'])**step))
            v_magnitude[branch,j+1]=np.linalg.norm(v[branch],axis=1)/(1-(1-c['b']*c['learning_rate'])**step)
        if j%10==0 or j==c['response_steps']-1:
            eval_steps.append(j+1)
            pred_mse.append([np.mean((predict(theta[b],np.broadcast_to(xv,(count,)+xv.shape),d,hidden)-yv)**2,axis=1)*ys**2 for b in range(3)])
    pred_mse=np.array(pred_mse).transpose(1,0,2)
    np.savez_compressed(ROOT/'neural_results.npz',
        response_theta=response_theta,response_v=response_v,response_m=response_m,
        v_magnitude=v_magnitude,prediction_mse=pred_mse,evaluation_steps=eval_steps,
        pretrained_theta=base_theta,pretrained_m=base_m,pretrained_v=base_v,
        final_theta=theta,theta_scale=theta_scale,v_scale=v_scale,m_scale=m_scale,
        clip_threshold=clip_threshold,training_mse=np.array(train_loss),
        gradient_norm_history=np.array(saved_norms),intervention_gradients=intervention_g,
        intervention_labels=intervention_labels,train_indices=train,test_indices=test,
        xmean=xm,xstd=xs,ymean=ym,ystd=ys)
    summary=dict(config=c,data_source='https://archive.ics.uci.edu/dataset/186/wine+quality',
        data_sha256=hashlib.sha256(data_path.read_bytes()).hexdigest(),
        train_rows=ntrain,test_rows=len(test),parameters=int(base_theta.shape[1]),
        versions=dict(python=platform.python_version(),numpy=np.__version__,matplotlib=matplotlib.__version__),
        platform=platform.platform(),runtime_seconds=time.time()-start,
        gradient_check_max_error=max(errors),all_seeds_retained=count,
        label_shift_original_units=float(c['outlier_shift_standardized']*ys),
        first_update=dict(raw_theta=summarize(response_theta[1,1]),raw_v=summarize(response_v[1,1]),
                          clipped_theta=summarize(response_theta[2,1]),clipped_v=summarize(response_v[2,1])),
        first_50_peak=dict(raw_theta=summarize(response_theta[1,1:51].max(0)),raw_v=summarize(response_v[1,1:51].max(0)),
                           clipped_theta=summarize(response_theta[2,1:51].max(0)),clipped_v=summarize(response_v[2,1:51].max(0))),
        limitations=['Prespecified one-batch label-corruption stress test, not an iid heavy-tail simulation.',
                     'Relative component norms use different baseline scales; they are not a common full-state exit radius.',
                     'The neural checkpoint is not certified as an AdamW equilibrium.',
                     'Clipping is applied only to the corrupted update and changes that update; it is not covered by the unmodified-AdamW theorem.',
                     'A finite response experiment does not estimate asymptotic residence exponents.'])
    (ROOT/'metadata.json').write_text(json.dumps(summary,indent=2))
    plot(c,response_theta,response_v,pred_mse,np.array(eval_steps))
    print(json.dumps(summary,indent=2),flush=True)

def plot(c,theta,v,mse,eval_steps):
    plt.rcParams.update({'font.family':'serif','font.size':10,'axes.spines.top':False,
                         'axes.spines.right':False,'pdf.fonttype':42,'ps.fonttype':42})
    fig,axs=plt.subplots(1,3,figsize=(13,3.6),layout='constrained')
    colors=['#2166ac','#d87521']
    names=['Raw outlier update','Clipped outlier update']
    t=np.arange(c['response_steps']+1)
    for k,(color,name) in enumerate(zip(colors,names),1):
        for ax,data in zip(axs[:2],[theta,v]):
            med=np.median(data[k],axis=1)
            lo,hi=np.quantile(data[k],[.25,.75],axis=1)
            ax.plot(t,med,color=color,lw=1.8,label=name)
            ax.fill_between(t,lo,hi,color=color,alpha=.15,lw=0)
        # All individual seeds: identical x-offset convention for both metrics.
        for x,data in [(0,theta),(1,v)]:
            peak=np.max(data[k,1:51],axis=0)
            xx=x+(k-1.5)*.26+np.linspace(-.045,.045,len(peak))
            axs[2].scatter(xx,peak,c=color,s=20,alpha=.7)
            axs[2].hlines(np.median(peak),x+(k-1.5)*.26-.075,x+(k-1.5)*.26+.075,color=color,lw=3)
    axs[0].set_title('(a) Parameter response',loc='left')
    axs[1].set_title('(b) Second-moment response',loc='left')
    axs[2].set_title('(c) Peak response: every seed',loc='left')
    axs[0].set_ylabel(r'$\|\theta^{\mathrm{pert}}_n-\theta^{\mathrm{clean}}_n\|_2/\|\theta_0\|_2$')
    axs[1].set_ylabel(r'$\|v^{\mathrm{pert}}_n-v^{\mathrm{clean}}_n\|_2/\|v_0\|_2$')
    for ax in axs[:2]:
        ax.set_xlabel('Updates after the corrupted mini-batch')
        ax.set_xlim(0,500)
        ax.grid(alpha=.2)
    axs[0].legend(frameon=False,fontsize=9,loc='upper left')
    axs[2].set_xticks([0,1],['Parameters','Second moment'])
    axs[2].set_ylabel('Peak relative difference, first 50 updates')
    axs[2].set_yscale('log');axs[2].grid(axis='y',alpha=.2)
    fig.savefig(ROOT/'neural_outlier_response.pdf',bbox_inches='tight')
    fig.savefig(ROOT/'neural_outlier_response.png',dpi=220,bbox_inches='tight')
    plt.close(fig)

if __name__=='__main__':
    run()
