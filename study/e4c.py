import numpy as np,sys,pickle,time
sys.path.insert(0,'.')
from sim import *
src=sys.argv[1];tag=sys.argv[2];eta=float(sys.argv[3]);T=int(sys.argv[4])
r=pickle.load(open(f'res_{src}.pkl','rb'));M=make_M(r['X'].shape[1])
ck=sorted(set([int(round(x)) for x in np.logspace(1,np.log10(T),20)]))
X,Y,out,_,_=run(r['X'],r['Y'],M,T,schedule='const',eta0=eta,ckpts=ck)
pickle.dump(dict(out=out,lab=r['lab'],X=X,Y=Y,src=src),open(f'res_{tag}.pkl','wb'));print('done')
