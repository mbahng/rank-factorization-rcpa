"""Fast (numba) version of the reduced iteration in V; identical arithmetic to vsub.run_v.
State z=(P11,P12,P21,P22,Q11,Q12,Q21,Q22): row 1 = (x1), row 2 = (xi); same for Q.
mode 0 = original schedule (eta0 until first sign change, then c/(t0+t-tau)); mode 1 = local c/(t0+t);
mode 2 = constant step c."""
import numpy as np, numba as nb

@nb.njit(cache=True)
def sgn(x):
    return 1.0 if x>0 else (-1.0 if x<0 else 0.0)

@nb.njit(cache=True)
def one_traj(z0,T,ck,m,s,c,t0,eta0,mode,noise,seed,rec):
    np.random.seed(seed)
    p11,p12,p21,p22,q11,q12,q21,q22=z0[0],z0[1],z0[2],z0[3],z0[4],z0[5],z0[6],z0[7]
    sw=(mode!=0); tau=0; A=0.0; j=0; sq=np.sqrt(m)
    for t in range(T):
        k11=p11*q11+p12*q12; k12=p11*q21+p12*q22; k21=p21*q11+p22*q12; k22=p21*q21+p22*q22
        s11=sgn(k11-1.0-s); s12=sgn(k12-1.0); s21=sgn(k21-1.0); s22=sgn(k22-1.0)
        if mode==0:
            if (not sw) and not (s11==-1.0 and s12==-1.0 and s21==-1.0 and s22==-1.0):
                sw=True; tau=t
            eta=c/(t0+t-tau) if sw else eta0
        elif mode==1: eta=c/(t0+t)
        else: eta=c
        # S W Q  (W=diag(1,m) scales columns of S)
        a11=s11*q11+m*s12*q21; a12=s11*q12+m*s12*q22; a21=s21*q11+m*s22*q21; a22=s21*q12+m*s22*q22
        # S^T W P
        b11=s11*p11+m*s21*p21; b12=s11*p12+m*s21*p22; b21=s12*p11+m*s22*p21; b22=s12*p12+m*s22*p22
        p11-=eta*a11; p12-=eta*a12; p21-=eta*a21; p22-=eta*a22
        q11-=eta*b11; q12-=eta*b12; q21-=eta*b21; q22-=eta*b22
        if noise>0:
            p11+=eta*noise*np.random.normal(); p12+=eta*noise*np.random.normal()
            p21+=eta*noise*np.random.normal()/sq; p22+=eta*noise*np.random.normal()/sq
            q11+=eta*noise*np.random.normal(); q12+=eta*noise*np.random.normal()
            q21+=eta*noise*np.random.normal()/sq; q22+=eta*noise*np.random.normal()/sq
        A+=eta
        if j<ck.shape[0] and t+1==ck[j]:
            rec[j,0]=A; rec[j,1]=p11; rec[j,2]=p12; rec[j,3]=p21; rec[j,4]=p22
            rec[j,5]=q11; rec[j,6]=q12; rec[j,7]=q21; rec[j,8]=q22; j+=1
    return tau

@nb.njit(parallel=True,cache=True)
def batch(Z0,T,ck,m,s,c,t0,eta0,mode,noise,seed):
    B=Z0.shape[0]; R=np.zeros((B,ck.shape[0],9)); taus=np.zeros(B,np.int64)
    for b in nb.prange(B):
        taus[b]=one_traj(Z0[b],T,ck,m,s,c,t0,eta0,mode,noise,seed+b,R[b])
    return R,taus

def stats(R,s=3.0):
    """derived quantities from recorded states, shape (B,nck,...)"""
    A=R[...,0]; P=R[...,1:5].reshape(R.shape[:-1]+(2,2)); Q=R[...,5:9].reshape(R.shape[:-1]+(2,2))
    K=np.einsum('...ik,...jk->...ij',P,Q)
    KS=np.array([[1+s,1.],[1.,1.]]); KL=np.ones((2,2))
    clean=np.abs(K-KL).reshape(K.shape[:-2]+(4,))[...,1:].max(-1)
    return dict(A=A,K=K,c=K[...,0,0]-1,clean=clean,EM=np.abs(K-KS).max((-1,-2)),EL=np.abs(K-KL).max((-1,-2)),
                dP=np.linalg.norm(P[...,0,:]-P[...,1,:],axis=-1),dQ=np.linalg.norm(Q[...,0,:]-Q[...,1,:],axis=-1),
                detP=np.linalg.det(P),detQ=np.linalg.det(Q),P=P,Q=Q)

def logck(T,k=40):
    return np.array(sorted(set([int(round(x)) for x in np.logspace(1,np.log10(T),k)])),dtype=np.int64)

if __name__=='__main__':
    import time
    from vsub import run_v,init_v
    rng=np.random.default_rng(3); n=10
    P,Q=init_v(200,n,rng); Z0=np.concatenate([P.reshape(-1,4),Q.reshape(-1,4)],1)
    ck=logck(3000,5)
    t=time.time(); R,taus=batch(Z0,3000,ck,float(n-1),3.0,0.5,50.0,0.01,0,0.0,0); print('numba compile+run',time.time()-t)
    Pr,Qr,_,tr,_=run_v(P.copy(),Q.copy(),3000,[3000],n=n)
    print('max diff vs numpy reduced:',np.abs(R[:,-1,1:5]-Pr.reshape(-1,4)).max(),np.abs(R[:,-1,5:9]-Qr.reshape(-1,4)).max(),'tau eq',(taus==tr).all())
    Z0=np.repeat(Z0[:1],4000,0); t=time.time(); batch(Z0,100000,logck(100000),float(n-1),3.0,0.5,50.0,0.01,0,0.0,0); print('4000 x 1e5 steps: %.1fs'%(time.time()-t))
