import numpy as np,sys,pickle,time
sys.path.insert(0,'.')
from sim import *
# generic runner: mode in {gauss, local}; schedule params
import argparse
p=argparse.ArgumentParser()
p.add_argument('--tag');p.add_argument('--seed',type=int);p.add_argument('--B',type=int);p.add_argument('--T',type=int)
p.add_argument('--sched',default='orig');p.add_argument('--beta',type=float,default=1.0);p.add_argument('--eta0',type=float,default=0.01)
p.add_argument('--c',type=float,default=0.5);p.add_argument('--t0',type=float,default=50)
p.add_argument('--alphas',default='0.5623413');p.add_argument('--n',type=int,default=10)
p.add_argument('--local_eps',default='');a=p.parse_args()
rng=np.random.default_rng(a.seed);n=a.n;M=make_M(n)
if a.local_eps:
    eps=[float(x) for x in a.local_eps.split(',')];lab=np.repeat(eps,a.B)
    base=np.zeros((n,2));base[:,0]=1
    X=base+lab[:,None,None]*rng.normal(size=(len(lab),n,2));Y=base+lab[:,None,None]*rng.normal(size=(len(lab),n,2))
else:
    al=[float(x) for x in a.alphas.split(',')];lab=np.repeat(al,a.B);Z=rng.normal(size=(2,a.B,n,2))
    Zs=np.concatenate([Z]*len(al),axis=1)   # common draws across scales
    s=(lab/np.sqrt(n))[:,None,None];X=s*Zs[0];Y=s*Zs[1]
X0,Y0=X.copy(),Y.copy()
ck=sorted(set([int(round(x)) for x in np.logspace(1,np.log10(a.T),25)]))
t=time.time()
X,Y,out,sw,tau=run(X,Y,M,a.T,schedule=a.sched,ckpts=ck,eta0=a.eta0,c=a.c,t0=a.t0,beta=a.beta)
pickle.dump(dict(X0=X0,Y0=Y0,X=X,Y=Y,out=out,tau=tau,sw=sw,lab=lab,args=vars(a)),open(f'res_{a.tag}.pkl','wb'))
print(a.tag,'done',time.time()-t)
