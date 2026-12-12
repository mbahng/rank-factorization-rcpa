"""Check fastsim.py against the archived numpy implementation (sim.py) and the archived baseline E1a."""
import numpy as np, pickle, time, sys
import sim, fastsim, os
from common import STUDY
d = pickle.load(open(os.path.join(STUDY, 'res_E1a.pkl'), 'rb'))
M = fastsim.make_M(10)
X0, Y0 = d['X0'][:200], d['Y0'][:200]
t = time.time(); Xa, Ya, _, _, taua = sim.run(X0.copy(), Y0.copy(), M, 3000, schedule='orig'); ta = time.time() - t
t = time.time(); Xb, Yb, taub, _ = fastsim.run(X0, Y0, M, 0, 3000); tb = time.time() - t
print('3000 steps, 200 runs: max|numpy-numba| X %.2e Y %.2e, tau equal %s (numpy %.1fs, numba %.1fs)'
      % (np.abs(Xa - Xb).max(), np.abs(Ya - Yb).max(), (taua == taub).all(), ta, tb))
t = time.time(); Xc, Yc, tauc, _ = fastsim.run(d['X0'], d['Y0'], M, 0, 100000); print('full baseline 1e5 steps: %.1fs' % (time.time() - t))
print('tau equal to archive:', (tauc == d['tau']).all())
dev = np.abs(np.concatenate([(Xc - d['X']).reshape(1000, -1), (Yc - d['Y']).reshape(1000, -1)], 1)).max(1)
print('endpoint deviation from archived E1a: median %.2e, 99th pct %.2e, max %.2e' % (np.median(dev), np.quantile(dev, .99), dev.max()))
