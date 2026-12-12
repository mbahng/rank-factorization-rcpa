import numpy as np, sys, pickle, time, argparse
def make_M(n,s=3.0):
    M=np.ones((n,n)); M[0,0]+=s; return M
def run(X,Y,M,T,ckpts,c=0.5,t0=50,eta0=0.01,update='sim',noise=0.0,rng=None,local=False):
    B,n,k=X.shape; L=np.ones((n,n)); nL=np.linalg.norm(L); nM=np.linalg.norm(M)
    sw=np.zeros(B,bool) if not local else np.ones(B,bool); tau=np.zeros(B,int)
    A=np.zeros(B); out={}; ck=set(ckpts); mask=np.ones((n,n),bool); mask[0,0]=False
    for t in range(T):
        Z=np.einsum('bik,bjk->bij',X,Y); G=np.sign(Z-M)
        if not local:
            newly=(~sw)&(~(G==-1).all(axis=(1,2))); tau[newly]=t; sw|=newly
            eta=np.where(sw,c/(t0+t-tau),eta0)
        else: eta=np.full(B,c/(t0+t))
        e=eta[:,None,None]
        if update=='sim':
            GY=np.einsum('bij,bjk->bik',G,Y); GtX=np.einsum('bji,bjk->bik',G,X)
            X=X-e*GY; Y=Y-e*GtX
        else:  # alternating: X first, then Y with fresh sign
            X=X-e*np.einsum('bij,bjk->bik',G,Y)
            Z=np.einsum('bik,bjk->bij',X,Y); G=np.sign(Z-M)
            Y=Y-e*np.einsum('bji,bjk->bik',G,X)
        if noise>0:
            X=X+e*noise*rng.normal(size=X.shape); Y=Y+e*noise*rng.normal(size=Y.shape)
        A+=eta
        if (t+1) in ck:
            Z=np.einsum('bik,bjk->bij',X,Y)
            out[t+1]=dict(A=A.copy(),EL=np.linalg.norm(Z-L,axis=(1,2))/nL,EM=np.linalg.norm(Z-M,axis=(1,2))/nM,
              sX=np.linalg.svd(X,compute_uv=False)[:,-1],sY=np.linalg.svd(Y,compute_uv=False)[:,-1],
              c=Z[:,0,0]-1.0,clean=np.abs((Z-L)[:,mask]).max(axis=1),
              Delta=np.einsum('bik,bil->bkl',X,X)-np.einsum('bik,bil->bkl',Y,Y))
    return X,Y,out,tau
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--tag');p.add_argument('--seed',type=int);p.add_argument('--B',type=int);p.add_argument('--T',type=int)
    p.add_argument('--n',type=int,default=10);p.add_argument('--s',type=float,default=3.0);p.add_argument('--alpha',type=float,default=None)
    p.add_argument('--update',default='sim');p.add_argument('--noise',type=float,default=0.0)
    p.add_argument('--local_eps',type=float,default=0.0);a=p.parse_args()
    rng=np.random.default_rng(a.seed);n=a.n;M=make_M(n,a.s)
    if a.local_eps>0:
        base=np.zeros((n,2));base[:,0]=1
        X=base+a.local_eps*rng.normal(size=(a.B,n,2));Y=base+a.local_eps*rng.normal(size=(a.B,n,2))
    else:
        al=a.alpha if a.alpha else n**-0.25; sd=al/np.sqrt(n)
        X=rng.normal(0,sd,(a.B,n,2));Y=rng.normal(0,sd,(a.B,n,2))
    ck=sorted(set([int(round(x)) for x in np.logspace(1,np.log10(a.T),25)]))
    t=time.time();X,Y,out,tau=run(X,Y,M,a.T,ck,update=a.update,noise=a.noise,rng=rng,local=a.local_eps>0)
    pickle.dump(dict(out=out,tau=tau,X=X,Y=Y,args=vars(a)),open(f'res_{a.tag}.pkl','wb'));print(a.tag,'done %.0fs'%(time.time()-t))
