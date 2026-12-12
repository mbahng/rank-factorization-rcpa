import numpy as np,sys,pickle,time
sys.path.insert(0,'.')
from sim import *
seed=int(sys.argv[1]); B=int(sys.argv[2]); T=int(sys.argv[3]); sched=sys.argv[4]; alpha=float(sys.argv[5]); tag=sys.argv[6]
n=int(sys.argv[7]) if len(sys.argv)>7 else 10
rng=np.random.default_rng(seed); M=make_M(n)
X,Y=init(B,n,2,alpha,rng)
X0,Y0=X.copy(),Y.copy()
ck=sorted(set([int(round(x)) for x in np.logspace(1,np.log10(T),25)]))
t=time.time()
X,Y,out,sw,tau=run(X,Y,M,T,schedule=sched,ckpts=ck)
pickle.dump(dict(X0=X0,Y0=Y0,X=X,Y=Y,out=out,tau=tau,sw=sw,args=sys.argv),open(f'res_{tag}.pkl','wb'))
print(tag,'done',time.time()-t)
