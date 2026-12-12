import numpy as np, time
def make_M(n):
    M=np.ones((n,n)); M[0,0]+=3.0; return M
def run(X,Y,M,steps,schedule="orig",ckpts=None,eta0=0.01,c=0.5,t0=50,beta=1.0,switched=None,tau=None,t_start=0):
    """Vectorized simultaneous subgradient iteration. X,Y:(B,n,k). Returns dict of checkpoint stats."""
    B,n,k=X.shape
    if switched is None: switched=np.zeros(B,bool); tau=np.full(B,-1)
    A=np.zeros(B); D0=None
    L=np.ones((n,n)); nL=np.linalg.norm(L); nM=np.linalg.norm(M)
    out={}; ck=set(ckpts or [])
    drift=np.zeros((B,k,k))
    for t in range(t_start,t_start+steps):
        Z=np.einsum('bik,bjk->bij',X,Y); G=np.sign(Z-M)
        if schedule not in ("local","const"):
            allneg=(G==-1).all(axis=(1,2))
            newly=(~switched)&(~allneg); tau[newly]=t; switched|=newly
        if schedule=="orig":
            eta=np.where(switched, c/(t0+t-tau), eta0)
        elif schedule=="slow":   # eta0*(1+(t-tau)/100)^(-beta) after switch
            eta=np.where(switched, eta0*(1+(t-tau)/100.0)**(-beta), eta0)
        elif schedule=="local":  # start already past switch
            eta=c/(t0+t)
        elif schedule=="const":
            eta=np.full(B,eta0)
        GY=np.einsum('bij,bjk->bik',G,Y); GtX=np.einsum('bji,bjk->bik',G,X)
        e=eta[:,None,None] if np.ndim(eta) else eta
        drift+= (e**2)*(np.einsum('bik,bil->bkl',GY,GY)-np.einsum('bik,bil->bkl',GtX,GtX))
        X=X-e*GY; Y=Y-e*GtX; A+=eta
        if (t+1) in ck:
            Z=np.einsum('bik,bjk->bij',X,Y)
            sX=np.linalg.svd(X,compute_uv=False)[:,-1]; sY=np.linalg.svd(Y,compute_uv=False)[:,-1]
            EL=np.linalg.norm(Z-L,axis=(1,2))/nL; EM=np.linalg.norm(Z-M,axis=(1,2))/nM
            out[t+1]=dict(A=A.copy(),EL=EL,EM=EM,sX=sX,sY=sY,drift=drift.copy(),
                          Delta=np.einsum('bik,bil->bkl',X,X)-np.einsum('bik,bil->bkl',Y,Y))
    return X,Y,out,switched,tau
def init(B,n,k,alpha,rng):
    s=alpha/np.sqrt(n)
    return rng.normal(0,s,(B,n,k)),rng.normal(0,s,(B,n,k))
