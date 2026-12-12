import numpy as np,pickle,sys
def wilson(k,n,z=1.96):
    if n==0: return (0,0)
    p=k/n; d=1+z*z/n; c=(p+z*z/(2*n))/d; h=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return max(0,c-h),min(1,c+h)
def classify(o,tolE=1e-3,small=1e-2,big=0.1):
    EL,EM,sX,sY=o['EL'],o['EM'],o['sX'],o['sY']
    nearL=EL<tolE; nearM=EM<tolE
    both=nearL&(sX<small)&(sY<small)
    p21=nearL&(sY<small)&(sX>big); p12=nearL&(sX<small)&(sY>big)
    return dict(nearL=nearL,nearM=nearM,both=both,p21=p21,p12=p12,uncl=~(nearM|both|p21|p12))
if __name__=="__main__":
    r=pickle.load(open(sys.argv[1],'rb'));out=r['out'];T=max(out)
    print('tau range',r['tau'].min(),r['tau'].max(),'switched',r['sw'].mean())
    for t in sorted(out):
        if t in (100,1000,10000) or t==T or t%10000==0:
            o=out[t];c=classify(o);B=len(o['EL'])
            print(t,'A~%.2f'%np.median(o['A']),'medEL %.2e'%np.median(o['EL']),{k:int(v.sum()) for k,v in c.items()})
    o=out[T]
    ev0=np.linalg.eigvalsh(np.einsum('bik,bil->bkl',r['X0'],r['X0'])-np.einsum('bik,bil->bkl',r['Y0'],r['Y0']))
    dr=np.linalg.norm(o['drift'],ord=2,axis=(1,2))
    print('drift op norm median %.3g max %.3g; |lam(Delta0)| median %.3g'%(np.median(dr),dr.max(),np.median(np.abs(ev0))))
    defin=(ev0[:,0]>0)|(ev0[:,1]<0)
    c=classify(o)
    for k in c: print(k,'definite:',int((c[k]&defin).sum()),'/',defin.sum(),' indefinite:',int((c[k]&~defin).sum()),'/',(~defin).sum())
    evT=np.linalg.eigvalsh(o['Delta']); defT=(evT[:,0]>0)|(evT[:,1]<0)
    print('Delta_T definite fraction',defT.mean(),' among nearM',defT[c['nearM']].mean() if c['nearM'].any() else None)
