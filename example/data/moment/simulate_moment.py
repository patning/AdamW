from pathlib import Path
import json
import numpy as np
from scipy.special import lambertw, expn

OUT=Path(__file__).resolve().parent
p=1.5
eta=0.01
lam=0.02
epsilon=1.
seed=20261128
N=200000
rng=np.random.default_rng(seed)
u=rng.random(N)
y=np.exp(lambertw(p*np.exp(p)/np.sqrt(u)).real/p)
noise=y*rng.choice(np.array([-1.,1.]),size=N)
sigma2=np.exp(2)+2*np.exp(2*p)*expn(2,2*p-2)
x=np.zeros(N+1);m=np.zeros(N+1);v=np.zeros(N+1)
unc_m=0.;unc_v=0.;A=0.;rho=1.-eta
for n in range(N):
    g=x[n]+noise[n]
    unc_m=rho*unc_m+eta*g
    unc_v=rho*unc_v+eta*g*g
    A=rho*A+eta
    m[n+1]=unc_m/A
    v[n+1]=unc_v/A
    x[n+1]=(1.-lam*eta)*x[n]-eta*m[n+1]/(epsilon+np.sqrt(v[n+1]))
# A deterministic display rule: largest upward v increment after t=20.
start=int(20/eta)
j=start+1+int(np.argmax(np.diff(v)[start:]))
lo=max(1,j-500);hi=min(N,j+900)
full_distance=np.sqrt(x*x+m*m+(v-sigma2)**2)
metadata=dict(model='Exact Theorem 6 / Appendix F distribution and AdamW recursion',p=p,eta=eta,weight_decay=lam,epsilon=epsilon,a=1.,b=1.,seed=seed,number_of_simulated_updates=N,number_of_seeds_examined=1,variance=float(sigma2),mean=0.,noise_survival='P(|xi| > u)=1 for u<e; (e/u)^(2p)/(log u)^2 for u>=e; independent equiprobable sign',sampling_formula='Y=exp(Re(W(p*exp(p)/sqrt(U)))/p), U uniform(0,1)',selection_rule='Display largest upward v increment after accumulated time 20 in one pre-specified 200000-update seed; illustrative selected event, not typicality or rate estimation.',event_step=int(j),event_accumulated_time=float(j*eta),noise_at_event=float(noise[j-1]),v_before=float(v[j-1]),v_after=float(v[j]),x_before=float(x[j-1]),x_after=float(x[j]),m_before=float(m[j-1]),m_after=float(m[j]),distance_before=float(full_distance[j-1]),distance_after=float(full_distance[j]),display_start_step=int(lo),display_end_step=int(hi),display_max_abs_x=float(np.max(np.abs(x[lo:hi+1]))),display_min_v=float(np.min(v[lo:hi+1])),display_max_v=float(np.max(v[lo:hi+1])))
np.savez_compressed(OUT/'moment_data.npz',t=np.arange(N+1)*eta,x=x,m=m,v=v,noise=noise,sigma2=sigma2,event_step=j,display_start=lo,display_end=hi)
np.savez_compressed(OUT/'moment_window.npz',t=np.arange(lo,hi+1)*eta,t_relative=(np.arange(lo,hi+1)-j)*eta,x=x[lo:hi+1],m=m[lo:hi+1],v=v[lo:hi+1],distance=full_distance[lo:hi+1],noise=noise[lo-1:hi],sigma2=sigma2,event_step=j)
(OUT/'moment_metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
print(json.dumps(metadata,indent=2))
