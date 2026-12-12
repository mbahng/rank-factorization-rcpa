import pickle,numpy as np,matplotlib
matplotlib.use('Agg');import matplotlib.pyplot as plt
from analyze import classify
from certify import certify
plt.rcParams.update({'font.size':9})
def cats(o):
    c=classify(o);return [c['p21'].mean(),c['p12'].mean(),c['nearM'].mean(),c['both'].mean(),c['uncl'].mean()]
# Fig1 categories vs A, E1a
r=pickle.load(open('res_E1a.pkl','rb'));out=r['out'];ts=[t for t in sorted(out) if t>=1000]
A=[np.median(out[t]['A']) for t in ts];C=np.array([cats(out[t]) for t in ts]).T
fig,ax=plt.subplots(figsize=(5.2,3));ax.stackplot(A,C,labels=['(2,1) proxy','(1,2) proxy','near M','both small','unclassified'],alpha=.85)
ax.set_xlabel('cumulative step size $A_t$');ax.set_ylabel('fraction of 1000 runs');ax.legend(fontsize=7,loc='center left');ax.set_title('E1: original schedule, $\\alpha=n^{-1/4}$')
fig.tight_layout();fig.savefig('fig1_cats.pdf')
# Fig2 local escape rate
fig,ax=plt.subplots(1,2,figsize=(7,2.8))
r=pickle.load(open('res_E3loc.pkl','rb'));out=r['out'];ts=sorted(out);lab=r['lab']
for e in [0.003,0.01,0.03]:
    m=lab==e;A=[out[t]['A'][0] for t in ts];s=[np.median(np.minimum(out[t]['sX'],out[t]['sY'])[m]) for t in ts]
    ax[0].semilogy(A,s,label=f'$\\varepsilon$={e}')
Ar=np.linspace(2.5,3.8);ax[0].semilogy(Ar,0.026*np.exp(10/9*(Ar-2.66)),'k--',label='slope 10/9')
ax[0].set_xlabel('$A_t$');ax[0].set_ylabel('median min$(s_X,s_Y)$');ax[0].set_title('n=10, start near $T_{11}$');ax[0].legend(fontsize=7)
r=pickle.load(open('res_E5loc.pkl','rb'));out=r['out'];ts=sorted(out)
A=[out[t]['A'][0] for t in ts];s=[np.median(np.minimum(out[t]['sX'],out[t]['sY'])) for t in ts]
ax[1].semilogy(A,s,label='$\\varepsilon$=0.003');Ar=np.linspace(2,3.6);ax[1].semilogy(Ar,0.031*np.exp(1.5*(Ar-2.08)),'k--',label='slope 3/2')
ax[1].set_xlabel('$A_t$');ax[1].set_title('n=3, start near $T_{11}$');ax[1].legend(fontsize=7)
fig.tight_layout();fig.savefig('fig2_escape.pdf')
# Fig3 small alpha transient
fig,ax=plt.subplots(1,2,figsize=(7,2.8))
r=pickle.load(open('res_E4b.pkl','rb'));out=r['out'];ts=[t for t in sorted(out) if t>=100];lab=r['lab']
rc=pickle.load(open('res_E4d.pkl','rb'));oc=rc['out'];tc=sorted(oc)
for al,col in [(0.03,'C0'),(0.01,'C1')]:
    m=lab==al;A=[np.median(out[t]['A'][m]) for t in ts];A0=A[-1]
    EL=[np.median(out[t]['EL'][m]) for t in ts];EM=[np.median(out[t]['EM'][m]) for t in ts]
    Ac=[A0+oc[t]['A'][0] for t in tc];ELc=[np.median(oc[t]['EL'][m]) for t in tc];EMc=[np.median(oc[t]['EM'][m]) for t in tc]
    ax[0].semilogy(A+Ac,EL+ELc,col,label=f'$E_L$, $\\alpha$={al}');ax[0].semilogy(A+Ac,EM+EMc,col,ls=':',label=f'$E_M$, $\\alpha$={al}')
    s=[np.median(np.minimum(out[t]['sX'],out[t]['sY'])[m]) for t in ts]+[np.median(np.minimum(oc[t]['sX'],oc[t]['sY'])[m]) for t in tc]
    ax[1].semilogy(A+Ac,s,col,label=f'$\\alpha$={al}')
for a in ax: a.axvline(A0,color='gray',lw=.8,ls='--')
ax[0].set_xlabel('$A_t$');ax[0].set_ylabel('median relative error');ax[0].legend(fontsize=6);ax[0].set_title('original schedule | continuation')
ax[1].set_xlabel('$A_t$');ax[1].set_ylabel('median min$(s_X,s_Y)$');ax[1].legend(fontsize=7)
fig.tight_layout();fig.savefig('fig3_transient.pdf')
# Fig4 certificate scatter
cert,D=certify('E1a');r=pickle.load(open('res_E1a.pkl','rb'));o=r['out'][100000];c=classify(o);ev=np.linalg.eigvalsh(o['Delta'])
fig,ax=plt.subplots(figsize=(4.6,3.4))
for k,lab_,col in [('p21','(2,1) proxy','C0'),('p12','(1,2) proxy','C1'),('nearM','near M','C2'),('uncl','unclassified','C7')]:
    ax.scatter(ev[c[k],0],ev[c[k],1],s=4,c=col,label=lab_)
d=np.median(D);ax.axvline(d,color='k',lw=.7);ax.axhline(-d,color='k',lw=.7)
ax.set_xlabel('$\\lambda_{\\min}(\\Delta_T)$');ax.set_ylabel('$\\lambda_{\\max}(\\Delta_T)$');ax.legend(fontsize=7,markerscale=3)
ax.set_title('balance matrix at $T=10^5$; lines $\\pm D_T$',fontsize=8);fig.tight_layout();fig.savefig('fig4_cert.pdf')
# Fig5 schedule dependence
rows=[]
for tag,name in [('E1a','$0.5/(50+s)$'),('E2slow','$1/(100+s)$'),('E2b','$0.01(1+s/100)^{-0.6}$')]:
    o=pickle.load(open(f'res_{tag}.pkl','rb'))['out'][100000]
    mixed=((o['EL']<1e-2)&(np.minimum(o['sX'],o['sY'])<1e-2)&(np.maximum(o['sX'],o['sY'])>.1)).mean()
    rows.append((name,mixed,(o['EM']<1e-2).mean(),np.median(o['A'])))
fig,ax=plt.subplots(figsize=(5,2.6));x=np.arange(3)
ax.bar(x-.18,[r[1] for r in rows],.36,label='mixed-rank (near $L$)');ax.bar(x+.18,[r[2] for r in rows],.36,label='near $M$')
ax.set_xticks(x);ax.set_xticklabels([f'{r[0]}\n$A_T$={r[3]:.1f}' for r in rows],fontsize=7);ax.set_ylabel('fraction at $T=10^5$');ax.legend(fontsize=7)
fig.tight_layout();fig.savefig('fig5_sched.pdf')
for r_ in rows: print(r_)
