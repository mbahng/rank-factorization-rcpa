"""Figures for the revised report (written to ../figures/)."""
import numpy as np, pickle, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from common import *

plt.rcParams.update({'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False,
                     'font.family': 'serif', 'mathtext.fontset': 'cm'})
C = dict(mixed='#175C70', nearM='#C8553D', uncl='#999999', both='#000000', cert='#E0A100')
d, cks, S = load_baseline(); tau = d['tau']; medtau = np.median(tau)
eta = lambda t: 0.5 / (50 + t - medtau)

# time series: archived checkpoints (t<=1e5) + continuation (t>1e5)
ts, ms = [], []
for t in sorted(d['out']):
    if t >= 1000 and t < 100000:
        o = d['out'][t]; ts.append(t); ms.append(dict(EL=o['EL'], EM=o['EM'], sX=o['sX'], sY=o['sY']))
for i, c in enumerate(cks):
    ts.append(c); ms.append(measures(S[:, i, 0], S[:, i, 1]))
ts = np.array(ts); labs = [classify(m) for m in ms]
cnt = np.array([counts(l) for l in labs])
cert = {c: int((certificate(S[:, i, 0], S[:, i, 1], c, tau)[0] != 0).sum()) for i, c in enumerate(cks)}

fig, ax = plt.subplots(1, 3, figsize=(6.5, 2.25), constrained_layout=True)
# (a) scatter of near-L runs
for c, mk, col, lab in [(10**5, 'o', C['mixed'], r'$t=10^5$'), (10**7, 'x', C['nearM'], r'$t=10^7$')]:
    m = measures(S[:, cks.index(c), 0], S[:, cks.index(c), 1]); nl = m['EL'] < 1e-3
    lo, hi = np.minimum(m['sX'], m['sY'])[nl], np.maximum(m['sX'], m['sY'])[nl]
    ax[0].scatter(lo, hi, s=6 if mk == 'o' else 7, marker=mk, c=col, lw=0.6, alpha=0.6,
                  label=lab + f', {nl.sum()} runs')
    ax[0].axvline(10 * eta(c), color=col, ls=':', lw=0.9)
ax[0].add_patch(plt.Rectangle((1e-9, 1e-9), 1e-2 - 1e-9, 1e-2 - 1e-9, color='k', alpha=0.07, lw=0))
ax[0].text(2e-8, 1.6e-3, 'both small: empty', fontsize=7)
ax[0].axvline(1e-2, color='k', lw=0.6); ax[0].axhline(0.1, color='k', lw=0.6)
ax[0].set(xscale='log', yscale='log', xlim=(1e-8, 2), ylim=(1e-3, 3), xlabel=r'smaller $\sigma_2$ of the two factors',
          ylabel=r'larger $\sigma_2$', title='(a) runs with $E_L<10^{-3}$')
ax[0].legend(loc='center left', bbox_to_anchor=(0.0, 0.36), fontsize=6.5, handletextpad=0.2)
# (b) class counts over time
ax[1].plot(ts, cnt[:, 0] + cnt[:, 1], color=C['mixed'], label='mixed rank')
ax[1].plot(ts, cnt[:, 2], color=C['nearM'], label=r'near $M$')
ax[1].plot(ts, cnt[:, 4], color=C['uncl'], label='unclassified')
ax[1].plot(ts, cnt[:, 3], color=C['both'], ls='--', label='both small')
ax[1].plot(list(cert), list(cert.values()), color=C['cert'], marker='.', ms=3, label='certificate passes')
ax[1].axvline(1e5, color='k', lw=0.5, ls=':')
ax[1].set(xscale='log', xlabel='iteration $t$', ylabel='runs (of 1,000)', title='(b) class counts over time', ylim=(-20, 1450)); ax[1].set_yticks([0, 200, 400, 600, 800, 1000])
ax[1].legend(fontsize=6.2, loc='upper right', ncol=2, handlelength=1.3, columnspacing=0.8, borderaxespad=0.1)
# (c) scale of the small singular value
mix = np.isin(labs[list(ts).index(10**5)], ['mixed21', 'mixed12'])
lo = np.array([np.median(np.minimum(m['sX'], m['sY'])[mix]) for m in ms])
el = np.array([np.median(m['EL'][mix]) for m in ms])
ax[2].plot(ts, lo, color=C['mixed'], label=r'median smaller $\sigma_2$')
ax[2].plot(ts, el, color=C['nearM'], label=r'median $E_L$')
ax[2].plot(ts, 10 * eta(ts), color='k', ls='--', lw=0.8, label=r'$10\,\eta_t$')
ax[2].axvline(1e5, color='k', lw=0.5, ls=':')
ax[2].set(xscale='log', yscale='log', xlabel='iteration $t$', title='(c) mixed-rank runs')
ax[2].legend(fontsize=6.3, loc='upper right', handlelength=1.4)
fig.savefig('../figures/fig_numerics.pdf'); plt.close(fig)

# appendix: replicate scatter at 1e5 and 1e6
rck, RS, rtau = load_replicate()
fig, ax = plt.subplots(1, 2, figsize=(6.2, 2.4), constrained_layout=True, sharey=True)
for a, c in zip(ax, [10**5, 10**6]):
    m = measures(RS[:, rck.index(c), 0], RS[:, rck.index(c), 1]); nl = m['EL'] < 1e-3
    lo, hi = np.minimum(m['sX'], m['sY'])[nl], np.maximum(m['sX'], m['sY'])[nl]
    a.scatter(lo, hi, s=2, c=C['mixed'], alpha=0.3, lw=0)
    a.axvline(1e-2, color='k', lw=0.6); a.axhline(0.1, color='k', lw=0.6)
    a.axvline(10 * 0.5 / (50 + c - np.median(rtau)), color=C['nearM'], ls=':', lw=0.9)
    a.add_patch(plt.Rectangle((1e-9, 1e-9), 1e-2 - 1e-9, 1e-2 - 1e-9, color='k', alpha=0.07, lw=0))
    a.set(xscale='log', yscale='log', xlim=(1e-8, 2), ylim=(1e-3, 3), xlabel=r'smaller $\sigma_2$',
          title=f'$t=10^{int(np.log10(c))}$: {nl.sum():,} runs with $E_L<10^{{-3}}$')
ax[0].set_ylabel(r'larger $\sigma_2$')
fig.savefig('../figures/fig_replicate.pdf'); plt.close(fig)
print('figures written')
