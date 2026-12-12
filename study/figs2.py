import pickle,numpy as np,matplotlib
matplotlib.use('Agg');import matplotlib.pyplot as plt
from summ5 import summ
plt.rcParams.update({'font.size':9})
r=pickle.load(open('res_Sminus.pkl','rb'));rc=pickle.load(open('res_SminusC.pkl','rb'))
out,oc=r['out'],rc['out'];labs=np.array(r['labs']);ts=sorted(out);tc=sorted(oc)
fig,ax=plt.subplots(figsize=(5.4,3.2))
for (sg,eps),col in zip([(-1,0),(-1,1e-4),(-1,1e-3),(-1,1e-2),(1,0)],['k','C0','C1','C2','C3']):
    m=(labs[:,0]==sg)&(labs[:,2]==eps)
    A=[out[t]['A'][0] for t in ts];A0=A[-1];A2=[A0+oc[t]['A'][0] for t in tc]
    s=[np.median(np.maximum(out[t]['sX'],out[t]['sY'])[m]) for t in ts]+[np.median(np.maximum(oc[t]['sX'],oc[t]['sY'])[m]) for t in tc]
    ax.semilogy(A+A2,s,col,label=('$c_0<0$' if sg<0 else '$c_0>0$')+(f', $\\varepsilon$={eps:g}' if eps else ', exact'))
ax.axvline(A0,color='gray',ls='--',lw=.8)
Ar=np.linspace(1.6,3.8);ax.semilogy(Ar,0.0156*np.exp(-10/9*(Ar-1.64)),'k:',lw=1,label='slope $-10/9$')
ax.set_xlabel('$A_t$');ax.set_ylabel('median max$(s_X,s_Y)$');ax.legend(fontsize=6.5);ax.set_title('Start on the stable branch $\\Sigma_-$ ($c_0=-0.01$)',fontsize=8)
fig.tight_layout();fig.savefig('fig6_stable_branch.pdf')
rows=[('n=3','R1n3'),('n=5','R1n5'),('n=10','S4base'),('n=20','R1n20'),('alternating','R2alt'),('noise 0.1','R3n01'),('noise 1','R3n1'),('s=1','R4s1'),('s=10','R4s10')]
S=[summ(t) for _,t in rows]
fig,ax=plt.subplots(figsize=(7,2.8));x=np.arange(len(rows));w=.27
ax.bar(x-w,[s['mixed']/s['B'] for s in S],w,label='mixed rank (near $L$)')
ax.bar(x,[s['M']/s['B'] for s in S],w,label='near $M$')
ax.bar(x+w,[s['U']/s['B'] for s in S],w,label='unclassified')
ax.set_xticks(x);ax.set_xticklabels([r[0] for r in rows],fontsize=7);ax.set_ylabel('fraction at $T=10^5$');ax.legend(fontsize=7)
ax.set_title('Robustness: no run in any condition had both spare singular values small',fontsize=8)
fig.tight_layout();fig.savefig('fig7_robust.pdf')
for (nm,_),s in zip(rows,S): print(nm,s)
