import numpy as np
def minnorm(X,Y,R,iters=20000,tol=1e-12):
    """min ||D Y||^2+||D^T X||^2 over D with D_ij=sign(R_ij) if R_ij!=0 else D_ij in [-1,1]. Projected accelerated gradient."""
    n=X.shape[0];fixed=np.abs(R)>1e-14;Dfix=np.sign(R)
    D=np.where(fixed,Dfix,0.0);Lc=2*(np.linalg.norm(Y,2)**2+np.linalg.norm(X,2)**2)+1e-12
    Yk=D.copy();tk=1.0
    for it in range(iters):
        grad=2*(Yk@Y@Y.T + X@X.T@Yk)
        Dn=np.clip(Yk-grad/Lc,-1,1);Dn=np.where(fixed,Dfix,Dn)
        tn=(1+np.sqrt(1+4*tk*tk))/2;Yk=Dn+(tk-1)/tn*(Dn-D);
        if np.abs(Dn-D).max()<tol: D=Dn;break
        D=Dn;tk=tn
    g=np.concatenate([(D@Y).ravel(),(D.T@X).ravel()]);return D,g@g
if __name__=='__main__':
    for n in [3,10]:
        M=np.ones((n,n));M[0,0]+=3
        e1=np.zeros(n);e1[0]=1;one=np.ones(n)
        for c in [1e-1,1e-2,1e-3]:
            X=np.stack([one,np.sqrt(c)*e1],1);Y=X.copy();R=X@Y.T-M
            D,g2=minnorm(X,Y,R)
            print('n',n,'c',c,'|g|^2',g2,'|g|^2/c',g2/c,'pred 2n/(n-1)=',2*n/(n-1))
