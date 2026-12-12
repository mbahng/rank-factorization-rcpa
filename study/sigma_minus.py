import numpy as np,pickle,sys
from sim2 import run,make_M
rng=np.random.default_rng(8);n=10;M=make_M(n)
e1=np.zeros(n);e1[0]=1;one=np.ones(n)
cfg=[]
Xs=[];Ys=[];labs=[]
for sign in [-1,+1]:
  for d in [1e-2]:
    for eps in [0,1e-4,1e-3,1e-2]:
      B=100
      X=np.stack([one,np.sqrt(d)*e1],1)[None]+eps*rng.normal(size=(B,n,2))
      Y=np.stack([one,sign*np.sqrt(d)*e1],1)[None]+eps*rng.normal(size=(B,n,2))
      Xs.append(X);Ys.append(Y);labs+= [(sign,d,eps)]*B
X=np.concatenate(Xs);Y=np.concatenate(Ys)
T=int(sys.argv[1]);ck=sorted(set([int(round(x)) for x in np.logspace(1,np.log10(T),20)]))
X,Y,out,_=run(X,Y,M,T,ck,local=True)
pickle.dump(dict(out=out,labs=labs,X=X,Y=Y),open('res_Sminus.pkl','wb'))
labs=np.array(labs)
for t in [ck[5],ck[10],ck[15],ck[-1]]:
    o=out[t]
    for key in sorted(set(map(tuple,labs))):
        m=(labs==key).all(1)
        print('t',t,'A %.2f'%o['A'][0],'sign c0 %+d eps %g'%(key[0],key[2]),'med c %+.2e'%np.median(o['c'][m]),'med max s %.2e'%np.median(np.maximum(o['sX'],o['sY'])[m]),'med min s %.2e'%np.median(np.minimum(o['sX'],o['sY'])[m]),'EM<1e-2',int((o['EM'][m]<1e-2).sum()),'EL<1e-3',int((o['EL'][m]<1e-3).sum()))
