"""Direction 1: the symmetric invariant subspace V = {rows 2..n of X equal, rows 2..n of Y equal}.
Reduced coordinates P=[x1;xi], Q=[y1;psi] (2x2, rows), W=diag(1,m), m=n-1, K=P Q^T,
K*=[[1+s,1],[1,1]].  Full iteration restricted to V is  P+ = P - h S W Q,  Q+ = Q - h S^T W P,
S = sign(K-K*).  This file: (i) reduced simulator, (ii) checks vs full simulator,
(iii) sliding field on Sigma_V and its linearisation at T11."""
import numpy as np
Ks=lambda s=3.0: np.array([[1+s,1.],[1.,1.]])

def run_v(P,Q,T,ckpts,n=10,s=3.0,c=0.5,t0=50,eta0=0.01,local=False,noise=0.0,rng=None,keep_path=None):
    """batched reduced iteration; P,Q shape (B,2,2). schedule identical to sim2.run ('orig' or local)."""
    B=P.shape[0]; m=n-1; w=np.array([1.,m]); KS=Ks(s)
    sw=np.zeros(B,bool) if not local else np.ones(B,bool); tau=np.zeros(B,int); A=np.zeros(B)
    out={}; ck=set(ckpts); path=[]
    for t in range(T):
        K=np.einsum('bik,bjk->bij',P,Q); S=np.sign(K-KS)
        if not local:
            newly=(~sw)&(~(S==-1).all(axis=(1,2))); tau[newly]=t; sw|=newly
            eta=np.where(sw,c/(t0+t-tau),eta0)
        else: eta=np.full(B,c/(t0+t))
        e=eta[:,None,None]
        SW=S*w[None,None,:]                     # S W   (scale columns)
        StW=np.swapaxes(S,1,2)*w[None,None,:]   # S^T W
        Pn=P-e*np.einsum('bij,bjk->bik',SW,Q); Qn=Q-e*np.einsum('bij,bjk->bik',StW,P)
        P,Q=Pn,Qn
        if noise>0:   # isotropic noise in the FULL space, projected onto V (Euclidean metric of the full space)
            P=P+e*noise*rng.normal(size=P.shape)/np.sqrt(np.array([1.,m]))[None,:,None]
            Q=Q+e*noise*rng.normal(size=Q.shape)/np.sqrt(np.array([1.,m]))[None,:,None]
        A+=eta
        if keep_path is not None and t%keep_path==0: path.append((t,P[:8].copy(),Q[:8].copy()))
        if (t+1) in ck: out[t+1]=summ(P,Q,A,s)
    return P,Q,out,tau,path

def summ(P,Q,A,s=3.0):
    K=np.einsum('bik,bjk->bij',P,Q); KS=Ks(s); KL=np.ones((2,2))
    clean=np.abs(K-KL).reshape(-1,4)[:,1:].max(1)
    return dict(A=A.copy(),c=K[:,0,0]-1.0,clean=clean,EM=np.abs(K-KS).max((1,2)),EL=np.abs(K-KL).max((1,2)),
                dP=np.linalg.norm(P[:,0]-P[:,1],axis=1),dQ=np.linalg.norm(Q[:,0]-Q[:,1],axis=1),
                detP=np.linalg.det(P),detQ=np.linalg.det(Q),nP=np.linalg.norm(P,axis=(1,2)),nQ=np.linalg.norm(Q,axis=(1,2)))

def lift(P,Q,n):
    """embed reduced (P,Q) into full X,Y (n x 2)"""
    X=np.concatenate([P[:,:1],np.repeat(P[:,1:],n-1,axis=1)],1)
    Y=np.concatenate([Q[:,:1],np.repeat(Q[:,1:],n-1,axis=1)],1); return X,Y

def init_v(B,n,rng,alpha=None):
    al=alpha if alpha else n**-0.25; sd=al/np.sqrt(n)
    return rng.normal(0,sd,(B,2,2)),rng.normal(0,sd,(B,2,2))

# ---------- sliding (Filippov) field on Sigma_V, sigma11=-1 ----------
def sliding_S(P,Q,n,s11=-1.0):
    """solve dK12=dK21=dK22=0 for (S12,S21,S22) given S11; returns S (2x2) or None if singular."""
    m=n-1; W=np.diag([1.,m])
    def Kdot(S): return -(S@W@Q@Q.T + P@P.T@W@S)
    base=np.array([[s11,0],[0,0.]]); b=Kdot(base)
    cols=[]
    for (i,j) in [(0,1),(1,0),(1,1)]:
        E=np.zeros((2,2));E[i,j]=1;cols.append((Kdot(E)).ravel()[[1,2,3]])
    Amat=np.array(cols).T; rhs=-b.ravel()[[1,2,3]]
    x=np.linalg.solve(Amat,rhs); S=base.copy(); S[0,1],S[1,0],S[1,1]=x; return S

def sliding_field(z,n):
    P=z[:4].reshape(2,2);Q=z[4:].reshape(2,2);m=n-1;W=np.diag([1.,m])
    S=sliding_S(P,Q,n); return np.concatenate([(-S@W@Q).ravel(),(-S.T@W@P).ravel()])

def sigma_point(a,b,p,q):
    """point of Sigma_V: xi=a, psi=b (a.b=1), x1=a+p*b_perp, y1=b+q*a_perp, c=p*q*(b_perp.a_perp)"""
    bp=np.array([-b[1],b[0]]); ap=np.array([-a[1],a[0]])
    P=np.stack([a+p*bp,a]); Q=np.stack([b+q*ap,b]); return np.concatenate([P.ravel(),Q.ravel()])

if __name__=='__main__':
    import sys
    from sim2 import run,make_M
    rng=np.random.default_rng(0)
    # (ii) reduced vs full, symmetric init, n=10
    for n in [3,10]:
        P,Q=init_v(64,n,rng); X,Y=lift(P,Q,n)
        Xf,Yf,_,tf=run(X.copy(),Y.copy(),make_M(n),4000,[4000])
        Pr,Qr,_,tr,_=run_v(P.copy(),Q.copy(),4000,[4000],n=n)
        Xr,Yr=lift(Pr,Qr,n)
        print('n',n,'max |full - reduced| after 4000 steps:',np.abs(Xf-Xr).max(),np.abs(Yf-Yr).max(),'tau equal:',(tf==tr).all())
    # (iii) dual at T11 and sliding linearisation
    for n in [3,5,10,20]:
        m=n-1; a=np.array([0.8,0.3]); b=np.array([1.0,0.4]); b=b/(a@b)
        z0=sigma_point(a,b,0,0)
        P=z0[:4].reshape(2,2);Q=z0[4:].reshape(2,2); S=sliding_S(P,Q,n)
        Sbar=np.array([[-1,1/m],[1/m,-1/m**2]])
        # Jacobian of the sliding field (finite differences on the ambient 8-dim chart, then restricted to T Sigma_V)
        h=1e-6; J=np.zeros((8,8))
        for k in range(8):
            e=np.zeros(8);e[k]=h; J[:,k]=(sliding_field(z0+e,n)-sliding_field(z0-e,n))/(2*h)
        # tangent basis of Sigma_V at z0 from the parametrisation (a,b,p,q) with a.b=1
        def chart(u):
            a_=a+u[0]*np.array([1,0])+u[1]*np.array([0,1]); b_=b+u[2]*np.array([-b[1],b[0]]); b_=b_/(a_@b_)
            return sigma_point(a_,b_,u[3],u[4])
        Tb=np.array([(chart(h*np.eye(5)[k])-chart(-h*np.eye(5)[k]))/(2*h) for k in range(5)]).T
        Jr=np.linalg.lstsq(Tb,J@Tb,rcond=None)[0]
        ev=np.sort(np.linalg.eigvals(Jr).real)
        print('n',n,'S==Sbar',np.allclose(S,Sbar),'eig on T Sigma_V:',np.round(ev,6),' kappa=n/(n-1)=',n/(n-1))
