"""Per-run details quoted in the report that are not part of data/summary.txt."""
import numpy as np
from common import *
d, cks, S = load_baseline(); tau = d['tau']; medtau = np.median(tau)
ms = [measures(S[:, i, 0], S[:, i, 1]) for i in range(len(cks))]
l5, l7 = classify(ms[0]), classify(ms[-1])
# 1. the mixed run that loses its label
j = np.where(np.isin(l5, ['mixed21', 'mixed12']) & (l7 != l5))[0]
for r in j:
    print('exception run index', r, 'label', l5[r], '->', l7[r],
          'smaller s2: %.4f -> %.4f' % (min(ms[0]['sX'][r], ms[0]['sY'][r]), min(ms[-1]['sX'][r], ms[-1]['sY'][r])),
          'E_L at 1e7: %.4f' % ms[-1]['EL'][r],
          'motion 1e6->1e7: %.3f' % np.linalg.norm((S[r, -1] - S[r, cks.index(10**6)]).ravel()))
# 2. unclassified at 1e7
u = l7 == 'unclassified'; nl = ms[-1]['EL'] < 1e-3
lo = np.minimum(ms[-1]['sX'], ms[-1]['sY']); hi = np.maximum(ms[-1]['sX'], ms[-1]['sY'])
Z = S[:, -1, 0] @ np.swapaxes(S[:, -1, 1], 1, 2)
print('unclassified at 1e7:', u.sum(), '| near L:', (u & nl).sum(), 'max smaller s2 %.1e, larger s2 in [%.3f, %.3f]' % (lo[u & nl].max(), hi[u & nl].min(), hi[u & nl].max()))
print('   between L and M:', (u & ~nl).sum(), 'E_L in [%.4f, %.3f], Z11 in [%.3f, %.3f]' % (ms[-1]['EL'][u & ~nl].min(), ms[-1]['EL'][u & ~nl].max(), Z[u & ~nl, 0, 0].min(), Z[u & ~nl, 0, 0].max()),
      '| of these, unclassified at 1e5:', (u & ~nl & (l5 == 'unclassified')).sum())
# 3. oscillation scale for runs mixed at 1e5, t in [1e4, 1e7]
mix = np.isin(l5, ['mixed21', 'mixed12']); r1, r2 = [], []
for t in sorted(d['out']):
    if 10**4 <= t < 10**5:
        o = d['out'][t]; e = 0.5 / (50 + t - medtau)
        r1.append(np.median(np.minimum(o['sX'], o['sY'])[mix]) / e); r2.append(np.median(o['EL'][mix]) / e)
for i, c in enumerate(cks):
    e = 0.5 / (50 + c - medtau); r1.append(np.median(np.minimum(ms[i]['sX'], ms[i]['sY'])[mix]) / e); r2.append(np.median(ms[i]['EL'][mix]) / e)
print('median smaller s2 / eta_t over [1e4,1e7]: %.1f to %.1f ; median E_L / eta_t: %.1f to %.1f' % (min(r1), max(r1), min(r2), max(r2)))
# 4. both-small never occurs (any eps, delta, any recorded time, both batches)
worst = 0
for m in ms + [dict(EL=o['EL'], sX=o['sX'], sY=o['sY']) for o in d['out'].values()]:
    for eL in (1e-2, 1e-3, 1e-4):
        worst = max(worst, int(((m['EL'] < eL) & (np.maximum(m['sX'], m['sY']) < 1e-2)).sum()))
rck, RS, rtau = load_replicate()
for i in range(len(rck)):
    m = measures(RS[:, i, 0], RS[:, i, 1])
    for eL in (1e-2, 1e-3, 1e-4):
        worst = max(worst, int(((m['EL'] < eL) & (np.maximum(m['sX'], m['sY']) < 1e-2)).sum()))
print('max number of both-small runs over all checks (delta=1e-2 is the loosest cut):', worst)
# 5. certificate sign by label at 1e7
res, D, _ = certificate(S[:, -1, 0], S[:, -1, 1], 10**7, tau)
for c in CLASSES:
    print('certificate at 1e7, %-12s +%d -%d' % (c, ((l7 == c) & (res == 1)).sum(), ((l7 == c) & (res == -1)).sum()))
