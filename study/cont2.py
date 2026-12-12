import pickle,numpy as np,sys
from sim import run,make_M
r=pickle.load(open('res_Sminus.pkl','rb'));M=make_M(10)
T=120000;ck=sorted(set([int(round(x)) for x in np.logspace(1,np.log10(T),20)]))
X,Y,out,_,_=run(r['X'],r['Y'],M,T,schedule='const',eta0=5e-5,ckpts=ck)
pickle.dump(dict(out=out,labs=r['labs']),open('res_SminusC.pkl','wb'))
labs=np.array(r['labs']);o=out[T]
for key in sorted(set(map(tuple,labs))):
    m=(labs==key).all(1)
    print(key,'EL<1e-2',int((o['EL'][m]<1e-2).sum()),'EM<1e-2',int((o['EM'][m]<1e-2).sum()),'med max s %.2e'%np.median(np.maximum(o['sX'],o['sY'])[m]))
