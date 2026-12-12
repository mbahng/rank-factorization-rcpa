import io
import pickle
from pathlib import Path
from zipfile import ZipFile
import numpy as np
from matplotlib import pyplot as plt
from matplotlib import rcParams
from matplotlib.ticker import LogLocator
try:
    from numpy._core.multiarray import _reconstruct, scalar
except ImportError:
    from numpy.core.multiarray import _reconstruct, scalar

here=Path(__file__).resolve().parent
data_dir=here.parent/'study'
class Arrays(pickle.Unpickler):
    def find_class(self,module,key):
        if module in {'numpy.core.multiarray','numpy._core.multiarray'} and key in {'_reconstruct','scalar'}:
            return {'_reconstruct':_reconstruct,'scalar':scalar}[key]
        if module=='numpy' and key in {'dtype','ndarray'}:
            return getattr(np,key)
        raise ValueError((module,key))
def read(tag):
    with (data_dir / ('res_' + tag + '.pkl')).open('rb') as stream:
        return Arrays(stream).load()
def classes(o,threshold=.001):
    x,y,L,M=(o[k] for k in ('sX','sY','EL','EM'))
    vals=[(L<threshold)&(x>.1)&(y<.01),(L<threshold)&(y>.1)&(x<.01),M<threshold,(L<threshold)&(x<.01)&(y<.01)]
    return vals+[~np.any(vals,axis=0)]
def counts(o,tol=.001):
    return [int(v.sum()) for v in classes(o,tol)]
def subset(o,sel):
    return {k:v[sel] for k,v in o.items()}
rcParams.update({'font.family':'DejaVu Sans','font.size':9.3,'axes.labelcolor':'#21333A','axes.edgecolor':'#83939A','xtick.color':'#42555C','ytick.color':'#42555C','text.color':'#1C3037','axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'legend.frameon':False})
blue='#156481'; orange='#ad5c23'; grey='#87989c'; green='#267860'
def style(ax):
    ax.set_axisbelow(True)
    ax.grid(axis='y',alpha=.22,lw=.6)
def save(fig,name):
    fig.savefig(here.parent/"report"/"figures"/name,bbox_inches='tight',pad_inches=.055)
    plt.close(fig)
n=10;T=100000;M=np.ones((n,n));M[0,0]=4
r=read('E1a');X,Y=r['X'],r['Y'];Z=X@Y.swapaxes(1,2)
eL=np.linalg.norm(Z-1,axis=(1,2))/n
eM=np.linalg.norm(Z-M,axis=(1,2))/np.linalg.norm(M)
o=dict(EL=eL,EM=eM,sX=np.linalg.svd(X,compute_uv=False)[:,-1],sY=np.linalg.svd(Y,compute_uv=False)[:,-1])
print('base',counts(o),'nearL',sum(eL<1e-3),'A',np.median(r['out'][T]['A']),r['args'],r['tau'].min(),r['tau'].max())
ev=np.linalg.eigvalsh(X.swapaxes(1,2)@X-Y.swapaxes(1,2)@Y)
den=49+T-r['tau']; H=.25/den; W=.125/den; F=(X**2+Y**2).sum(axis=(1,2));D=100*np.exp(100*H)*(F*H+4*103*W)
pos=ev[:,0]>D; neg=ev[:,1]<-D
assert counts(o)==[340,361,192,0,107] and sum(eL<1e-3)==726 and (sum(pos),sum(neg))==(89,86)
print('certificate',sum(pos),sum(neg),np.median(D))
fig,ax=plt.subplots(figsize=(5.8,2.08))
for mask,color,label in [(~(pos|neg),'#a2adb0','Undecided (825)'),(neg,orange,'Negative definite (86)'),(pos,blue,'Positive definite (89)')]:
    ax.scatter(ev[mask,0]-D[mask],ev[mask,1]+D[mask],c=color,s=9,alpha=.68,edgecolors='none',label=label)
ax.axvline(0,color='#364c55',ls='--',lw=.75);ax.axhline(0,color='#364c55',ls='--',lw=.75);style(ax)
ax.set_xlabel(r'$\lambda_{\min}(\Delta_T)-D_T$');ax.set_ylabel(r'$\lambda_{\max}(\Delta_T)+D_T$');ax.legend(fontsize=8.1,loc='center left',bbox_to_anchor=(1,.56),handlelength=1);save(fig,'certificate.pdf')
for tag in ('E1a','E2slow','E2b','S4base','R1n3','R1n5','R1n20','R2alt','R3n01','R3n1','R4s1','R4s10'):
    rr=read(tag);oo=rr['out'][T];print(tag,len(oo['EL']),round(np.median(oo['A']),3),counts(oo),counts(oo,.01),str(rr.get('args','')))
for tag in ('E4a','E4b','E4d','E1d','E1c','E3loc','E5loc','Sminus','SminusC'):
    rr=read(tag);tt=max(rr['out']);oo=rr['out'][tt]
    if 'lab' in rr:
        for key in np.unique(rr['lab']):
            s=subset(oo,rr['lab']==key);print(tag,key,counts(s),counts(s,.01),np.median(s['A']),np.median(np.minimum(s['sX'],s['sY'])))
    elif 'labs' in rr:
        lab=np.array(rr['labs'])
        for key in np.unique(lab,axis=0):
            s=subset(oo,np.all(lab==key,axis=1));print(tag,key.tolist(),counts(s,.01),np.median(np.maximum(s['sX'],s['sY'])))
    else:print(tag,counts(oo),counts(oo,.01))
    if tag in ('E1c','E1d'):
        cl=classes(o);qc=classes(oo,.01);print('baseline change .01',int(((cl[0]|cl[1])&(qc[0]|qc[1])).sum()),int(((cl[0]|cl[1])&qc[2]).sum()),int((cl[0]&qc[2]).sum()))
S4=read('S4base')
for t in [1000,10000,100000]:
    oo=S4['out'][t];tau=S4['tau'];print('S4clean',t,np.median(oo['clean']*(50.+t-tau)/.5))
for tag in ('L5','L20','L10s1','L10s10','E5loc','E3loc'):
    rr=read(tag);ts=sorted(rr['out']);oo=rr['out'];sel=rr['lab']==.003 if 'lab' in rr else slice(None)
    A=[oo[t]['A'][0] for t in ts];s=[np.median(np.minimum(oo[t]['sX'][sel],oo[t]['sY'][sel])) for t in ts];print('slopes',tag,np.round((np.diff(np.log(s))/np.diff(A))[-4:],4))
# Two factorizations, full coordinates. The same residual matrix is used for both updates.
X=np.zeros((2,n,2));Y=np.zeros_like(X);X[:,:,0]=1;Y[:,:,0]=1;X[:,0,1]=(.1,.2);Y[:,0,1]=(-.1,-.05)
check=np.unique(np.rint(np.geomspace(1,T,240)).astype(int));checkmap=set(check.tolist());z11=[];secs=[]
for t in range(T):
    G=np.sign(X@Y.swapaxes(1,2)-M);eta=.5/(50+t)
    X,Y=X-eta*(G@Y),Y-eta*(G.swapaxes(1,2)@X)
    if t+1 in checkmap:
        Z=X@Y.swapaxes(1,2);z11.append(Z[:,0,0].copy())
        secs.append(np.maximum(np.linalg.svd(X,compute_uv=False)[:,-1],np.linalg.svd(Y,compute_uv=False)[:,-1]))
Z=X@Y.swapaxes(1,2);el=np.linalg.norm(Z-1,axis=(1,2))/10;em=np.linalg.norm(Z-M,axis=(1,2))/np.linalg.norm(M)
print('pair',Z[:,0,0],el,em,'max sigma2',secs[-1]);assert abs(el[0]-4.27776897e-5)<1e-10 and abs(em[1]-3.21175531e-5)<1e-10
fig,axes=plt.subplots(1,2,figsize=(6.45,2.52));x=check
for j,(color,ls,label) in enumerate([(blue,'-','(0.10, −0.10)'),(orange,'--','(0.20, −0.05)')]):
    axes[0].plot(x,np.array(z11)[:,j],ls,c=color,lw=1.55,label=label);axes[1].plot(x,np.array(secs)[:,j],ls,c=color,lw=1.65)
for ax in axes: ax.set_xscale('log');style(ax);ax.set_xlabel('Updates')
axes[0].set_ylabel(r'Corrupted entry $Z_{11}$');axes[0].set_yticks([1,2,3,4]);axes[0].legend(loc='upper left',fontsize=8.2)
axes[1].set_ylabel(r'Largest of $\sigma_2(X),\,\sigma_2(Y)$');axes[1].set_yscale('log')
fig.subplots_adjust(wspace=.42,bottom=.22,left=.09,right=.99,top=.99);save(fig,'paired.pdf')
