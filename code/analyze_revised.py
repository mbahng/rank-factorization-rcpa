"""Builds every table and number of the revised report's numerical section from the stored arrays.
Writes ../data/summary.json and ../data/summary.txt.  Inputs:
  study/res_E1a.pkl (archived baseline to t=1e5), ../data/long_baseline_*.npz (same runs, t<=1e7),
  ../data/replicate_part{0,1}.npz (independent 10,000-run batch, t<=1e6)."""
import numpy as np, pickle, glob, json, collections
from common import *
from common import load_baseline, load_replicate

def sweep(m, tolsL=(1e-2, 1e-3, 1e-4), deltas=(1e-2, 1e-3, 1e-4)):
    """Single-threshold rank rule for near-L runs: 'numerically rank one' iff sigma_2 < delta."""
    rows = []
    lo, hi = np.minimum(m['sX'], m['sY']), np.maximum(m['sX'], m['sY'])
    for eL in tolsL:
        nl = m['EL'] < eL
        for dl in deltas:
            rows.append(dict(tolL=eL, delta=dl, nearL=int(nl.sum()), mixed=int((nl & (lo < dl) & (hi >= dl)).sum()),
                             both_small=int((nl & (hi < dl)).sum()), neither=int((nl & (lo >= dl)).sum())))
    return rows

def headline(m, lab):
    k = counts(lab); nl = int((m['EL'] < 1e-3).sum()); mx = k[0] + k[1]
    return dict(counts=dict(zip(CLASSES, k)), nearL=nl, mixed=mx, cond_frac=mx / nl, cond_ci=wilson(mx, nl),
                uncond_frac=mx / len(lab), uncond_ci=wilson(mx, len(lab)), both_small_ci=wilson(k[3], nl))

R = {}
d, cks, S = load_baseline(); tau = d['tau']; B = S.shape[0]
labs = {}; ms = {}
for i, c in enumerate(cks):
    ms[c] = measures(S[:, i, 0], S[:, i, 1]); labs[c] = classify(ms[c])
key = [10**5, 10**6, 10**7]
R['baseline'] = {str(c): headline(ms[c], labs[c]) for c in key}
for c in key:
    r, D, e = certificate(S[:, cks.index(c), 0], S[:, cks.index(c), 1], c, tau)
    R['baseline'][str(c)]['cert'] = dict(pos=int((r == 1).sum()), neg=int((r == -1).sum()), medD=float(np.median(D)),
                                         by_class={cl: int(((labs[c] == cl) & (r != 0)).sum()) for cl in CLASSES})
R['baseline_cert_series'] = [(c, int((certificate(S[:, i, 0], S[:, i, 1], c, tau)[0] != 0).sum())) for i, c in enumerate(cks)]
R['transitions_1e5_1e7'] = {f'{a}->{b}': v for (a, b), v in collections.Counter(zip(labs[10**5], labs[10**7])).items()}
R['transitions_1e5_1e6'] = {f'{a}->{b}': v for (a, b), v in collections.Counter(zip(labs[10**5], labs[10**6])).items()}
R['sweep_baseline'] = {str(c): sweep(ms[c]) for c in key}
# near-L runs that the headline rule leaves unclassified: where are they?
for c in key:
    m = ms[c]; nl = m['EL'] < 1e-3; u = nl & (labs[c] == 'unclassified')
    lo, hi = np.minimum(m['sX'], m['sY']), np.maximum(m['sX'], m['sY'])
    R['baseline'][str(c)]['nearL_unclassified'] = dict(n=int(u.sum()), max_lo=float(lo[u].max()) if u.any() else None,
        hi_range=[float(hi[u].min()), float(hi[u].max())] if u.any() else None)
    mix = np.isin(labs[c], ['mixed21', 'mixed12'])
    R['baseline'][str(c)]['mixed_sigma'] = dict(lo_median=float(np.median(lo[mix])), lo_max=float(lo[mix].max()),
                                              hi_min=float(hi[mix].min()), EL_median=float(np.median(m['EL'][mix])))
# factor motion between decades, by class at 1e5
z = S.reshape(B, len(cks), -1); i5, i6, i7 = cks.index(10**5), cks.index(10**6), cks.index(10**7)
R['motion'] = {}
for nm, mask in [('mixed', np.isin(labs[10**5], ['mixed21', 'mixed12'])), ('nearM', labs[10**5] == 'nearM'),
                 ('unclassified', labs[10**5] == 'unclassified')]:
    a = np.linalg.norm(z[mask, i6] - z[mask, i5], axis=1); b = np.linalg.norm(z[mask, i7] - z[mask, i6], axis=1)
    R['motion'][nm] = dict(n=int(mask.sum()), med_5_6=float(np.median(a)), q99_5_6=float(np.quantile(a, .99)),
                           med_6_7=float(np.median(b)), q99_6_7=float(np.quantile(b, .99)), max_6_7=float(b.max()))
# replicate
rck, RS, rtau = load_replicate()
R['replicate'] = {}
for i, c in enumerate(rck):
    m = measures(RS[:, i, 0], RS[:, i, 1]); lab = classify(m)
    h = headline(m, lab) if (m['EL'] < 1e-3).any() else dict(counts=dict(zip(CLASSES, counts(lab))), nearL=0)
    r, D, _ = certificate(RS[:, i, 0], RS[:, i, 1], c, rtau)
    h['cert'] = int((r != 0).sum()); R['replicate'][str(c)] = h
    if c in (10**5, 10**6): R['replicate'][str(c)]['sweep'] = sweep(m)
    if c == 10**5: lab5 = lab
    if c == 10**6: lab6 = lab
R['replicate_transitions_1e5_1e6'] = {f'{a}->{b}': v for (a, b), v in collections.Counter(zip(lab5, lab6)).items()}

json.dump(R, open('../data/summary.json', 'w'), indent=1, default=float)
with open('../data/summary.txt', 'w') as f:
    def w(*a): print(*a, file=f); print(*a)
    for name in ['baseline', 'replicate']:
        for c, h in R[name].items():
            if 'cond_frac' in h:
                w(name, c, h['counts'], 'nearL', h['nearL'], 'mixed', h['mixed'],
                  'cond %.4f [%.4f,%.4f]' % (h['cond_frac'], *h['cond_ci']), 'uncond %.4f [%.4f,%.4f]' % (h['uncond_frac'], *h['uncond_ci']),
                  'bothsmall CI [%.4f,%.4f]' % h['both_small_ci'], 'cert', h['cert'])
            else: w(name, c, h['counts'], 'cert', h['cert'])
    for k in ['transitions_1e5_1e6', 'transitions_1e5_1e7', 'replicate_transitions_1e5_1e6', 'motion', 'baseline_cert_series']:
        w(k, R[k])
    for c in map(str, key):
        w('baseline', c, 'nearL_uncl', R['baseline'][c]['nearL_unclassified'], 'mixed_sigma', R['baseline'][c]['mixed_sigma'])
    for c, rows in R['sweep_baseline'].items():
        for r in rows: w('sweep baseline', c, r)
    for c in ('100000', '1000000'):
        for r in R['replicate'][c]['sweep']: w('sweep replicate', c, r)

# shrinkage of the smaller second singular value in runs that were mixed at 1e5
m5, m7 = ms[10**5], ms[10**7]; mix = np.isin(labs[10**5], ['mixed21', 'mixed12'])
lo = lambda m: np.minimum(m['sX'], m['sY'])
ratio = lo(m7)[mix] / lo(m5)[mix]
medtau = float(np.median(tau)); eta_ = lambda t: 0.5 / (50 + t - medtau)
R['shrink'] = dict(n=int(mix.sum()), ratio_quantiles=np.quantile(ratio, [0, .05, .5, .95, 1]).tolist(),
                   n_ratio_below_005=int((ratio < 0.05).sum()), n_increased=int((ratio > 1).sum()),
                   lo_over_eta_1e5=float(np.median(lo(m5)[mix]) / eta_(1e5)), lo_over_eta_1e7=float(np.median(lo(m7)[mix]) / eta_(1e7)),
                   EL_over_eta_1e5=float(np.median(m5['EL'][mix]) / eta_(1e5)), EL_over_eta_1e7=float(np.median(m7['EL'][mix]) / eta_(1e7)),
                   eta_1e5=eta_(1e5), eta_1e7=eta_(1e7), A_1e5=float(np.median(d['out'][100000]['A'])),
                   A_1e7=float(np.median(d['out'][100000]['A']) + np.median(np.log((49.5 + 1e7 - tau) / (49.5 + 1e5 - tau)) * 0.5)))
json.dump(R, open('../data/summary.json', 'w'), indent=1, default=float)
print('shrink', R['shrink'])
