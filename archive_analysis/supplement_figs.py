from pathlib import Path
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
p=Path(__file__).resolve().parent
space={'__file__':str(p/'data_check.py')};exec((p/'data_check.py').read_text().split('n=10;T=100000')[0],space)
read,classes,save,style,blue,orange=map(space.get,['read','classes','save','style','blue','orange'])
# Visualize the change of clock at each initialization scale separately.
r=read('E4b');c=read('E4d')
fig,axs=plt.subplots(1,2,figsize=(6.25,2.52));ts=[t for t in sorted(r['out']) if t>=100];cs=sorted(c['out'])
for al,col in [(.03,blue),(.01,orange)]:
    m=(r['lab']==al);A=[np.median(r['out'][t]['A'][m]) for t in ts];A2=[A[-1]+np.median(c['out'][t]['A'][m]) for t in cs]
    for metric,ls in [('EL','-'),('EM','--')]:
        y=[np.median(r['out'][t][metric][m]) for t in ts];y2=[np.median(c['out'][t][metric][m]) for t in cs]
        axs[0].semilogy(A+A2,y+y2,c=col,ls=ls,lw=1.5);axs[0].plot(A[-1],y[-1],'o',ms=4,mec=col,mfc='white',mew=1.0)
    def s(o):return np.median(np.minimum(o['sX'][m],o['sY'][m]))
    y=[s(r['out'][t]) for t in ts];y2=[s(c['out'][t]) for t in cs];axs[1].semilogy(A+A2,y+y2,c=col,lw=1.5,label=rf'$\alpha={al:g}$');axs[1].plot(A[-1],y[-1],'o',ms=4,mec=col,mfc='white',mew=1.0)
for ax in axs:style(ax);ax.set_xlabel('Cumulative step size')
axs[0].set_ylabel('Median relative error');axs[0].legend(handles=[Line2D([],[],color='#31454d',label=r'$E_L$'),Line2D([],[],color='#31454d',ls='--',label=r'$E_M$')],fontsize=8.2,loc='lower left')
axs[1].set_ylabel(r'Median of $\min(s_X,s_Y)$');axs[1].legend(loc='lower right',fontsize=8.2)
fig.subplots_adjust(wspace=.40,left=.10,right=.985,bottom=.21,top=.985);save(fig,'init.pdf')
# Archived S4 signed, perturbed starts. One trajectory per noiseless configuration.
r,c=read('Sminus'),read('SminusC');labs=np.asarray(r['labs']);ts=sorted(r['out']);cs=sorted(c['out']);A=[r['out'][t]['A'][0] for t in ts];A2=[A[-1]+c['out'][t]['A'][0] for t in cs]
fig,ax=plt.subplots(figsize=(6.1,2.4))
series=[(-1,0,'#21333c','-',r'Opposite, $\varepsilon=0$'),(-1,.0001,blue,'--',r'Opposite, $10^{-4}$'),(-1,.001,orange,'-.',r'Opposite, $10^{-3}$'),(-1,.01,'#347d5d',':',r'Opposite, $10^{-2}$'),(1,0,'#886586','-',r'Equal, $\varepsilon=0$')]
for sign,eps,col,ls,label in series:
    m=(labs[:,0]==sign)&(labs[:,2]==eps)
    def s(o):return np.median(np.maximum(o['sX'][m],o['sY'][m]))
    yy=[s(r['out'][t]) for t in ts]+[s(c['out'][t]) for t in cs];ax.semilogy(A+A2,yy,c=col,ls=ls,lw=1.6,label=label)
ax.axvline(A[-1],color='#7d8689',ls='--',lw=.8);style(ax);ax.set_xlabel('Cumulative step size');ax.set_ylabel(r'Median of $\max(s_X,s_Y)$');ax.legend(loc='center left',bbox_to_anchor=(1,.5),fontsize=8)
save(fig,'perturbations.pdf')
