import pickle,numpy as np
from analyze import classify,wilson
def summ(tag):
    r=pickle.load(open(f'res_{tag}.pkl','rb'));o=r['out'][100000];c=classify(o);B=len(o['EL'])
    mixed=int((c['p21']|c['p12']).sum());M=int(c['nearM'].sum());both=int(c['both'].sum());U=int(c['uncl'].sum())
    return dict(tag=tag,B=B,A=float(np.median(o['A'])),mixed=mixed,M=M,both=both,U=U,minS=float(np.median(np.minimum(o['sX'],o['sY']))))
def rate(tag):
    r=pickle.load(open(f'res_{tag}.pkl','rb'));out=r['out'];ts=sorted(out)
    A=np.array([out[t]['A'][0] for t in ts]);s=np.array([np.median(np.minimum(out[t]['sX'],out[t]['sY'])) for t in ts])
    sel=(s>0.02)&(s<0.3)&(A>1.5)
    if sel.sum()<3: sel=A>A.max()-1.0
    k=np.polyfit(A[sel],np.log(s[sel]),1)[0];return k,A[sel].min(),A[sel].max()
if __name__=='__main__':
    for t in ['R1n3','R1n5','S4base','R1n20','R2alt','R3n01','R3n1','R4s1','R4s10']: print(summ(t))
    for t,n in [('L5',5),('E3loc',10),('L20',20),('L10s1',10),('L10s10',10)]:
        if t=='E3loc': continue
        print(t,'rate %.3f over A[%.2f,%.2f]'%rate(t),'pred',n/(n-1))
