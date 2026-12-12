import pickle,numpy as np,matplotlib
matplotlib.use('Agg');import matplotlib.pyplot as plt
from pathlib import Path
import sys
base=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(base/'study'))
from analyze import classify

plt.rcParams.update({'font.size':9})
def cats(o):
    c=classify(o);return [c['p21'].mean(),c['p12'].mean(),c['nearM'].mean(),c['both'].mean(),c['uncl'].mean()]
# Fig1 categories vs A, E1a
r=pickle.load(open(base/'study'/'res_E1a.pkl','rb'));out=r['out'];ts=[t for t in sorted(out) if t>=1000]
A=[np.median(out[t]['A']) for t in ts];C=np.array([cats(out[t]) for t in ts]).T
fig,ax=plt.subplots(figsize=(5.2,3));ax.stackplot(A,C,labels=['(2,1) proxy','(1,2) proxy','near M','both small','unclassified'],alpha=.85)
ax.set_xlabel('cumulative step size $A_t$');ax.set_ylabel('fraction of 1000 runs');ax.legend(fontsize=7,loc='center left');ax.set_title('E1: original schedule, $\\alpha=n^{-1/4}$')
fig.tight_layout();fig.savefig(base/'report'/'figures'/'fig1_cats.pdf')
