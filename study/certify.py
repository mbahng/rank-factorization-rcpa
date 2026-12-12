import numpy as np,pickle,sys
from analyze import classify,wilson
n=10;c=0.5;t0=50;m=103.0
def sums(S,s_end=10**8):
    s=np.arange(S,s_end,dtype=np.float64)
    eta=c/(t0+s); H=np.sum(eta**2)
    A=np.concatenate([[0],np.cumsum(eta)[:-1]])   # A_s - A_S
    W=np.sum(eta**2*A)
    a=(t0-1)+s_end;b=(t0-1)+S
    H+=c*c/a; W+=c**3*(np.log(a/b)+1)/a           # integral tail bounds
    return H,W
def certify(tag,T=100000):
    r=pickle.load(open(f'res_{tag}.pkl','rb'));o=r['out'][T];tau=r['tau']
    F=(r['X']**2).sum((1,2))+(r['Y']**2).sum((1,2))
    Ss=T-tau; cache={}
    D=np.zeros(len(F))
    for i,S in enumerate(Ss):
        if S not in cache: cache[S]=sums(int(S))
        H,W=cache[S]; D[i]=n*n*np.exp(n*n*H)*(F[i]*H+4*m*W)
    ev=np.linalg.eigvalsh(o['Delta'])
    pos=ev[:,0]>D; neg=ev[:,1]<-D; cert=pos|neg
    cl=classify(o)
    print(tag,'D_T median %.4f max %.4f'%(np.median(D),D.max()),'certified not-T11: %d/%d'%(cert.sum(),len(D)),'95%% CI for fraction (%.3f,%.3f)'%wilson(cert.sum(),len(D)))
    print('  pos-def certified:',pos.sum(),'of which classed p12:',int((pos&cl['p12']).sum()),' p21:',int((pos&cl['p21']).sum()),' M:',int((pos&cl['nearM']).sum()))
    print('  neg-def certified:',neg.sum(),'of which classed p21:',int((neg&cl['p21']).sum()),' p12:',int((neg&cl['p12']).sum()),' M:',int((neg&cl['nearM']).sum()))
    return cert,D
if __name__=='__main__':
    for tag in sys.argv[1:]: certify(tag)
