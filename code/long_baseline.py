"""Experiment A: continue the archived 1,000-run baseline (E1a, stopped at t=1e5) under the SAME
harmonic schedule eta_t = 0.5/(50+t-tau) up to t=1e7.  Run in chunks:
    python long_baseline.py 100000 3000000
    python long_baseline.py 3000000 6000000
    python long_baseline.py 6000000 10000000
States (X,Y) are stored at 21 log-spaced checkpoints in ../data/long_baseline_<start>_<end>.npz."""
import numpy as np, pickle, sys, time, glob
import fastsim, os
from common import STUDY
t0, t1 = int(sys.argv[1]), int(sys.argv[2])
CK = np.unique(np.round(np.logspace(5, 7, 21)).astype(int))
if t0 == 100000:
    d = pickle.load(open(os.path.join(STUDY, 'res_E1a.pkl'), 'rb'))
    X, Y, tau = d['X'], d['Y'], d['tau']
else:
    p = np.load(glob.glob(f'../data/long_baseline_*_{t0}.npz')[0])
    X, Y, tau = p['X'], p['Y'], p['tau']
ck = [c for c in CK if t0 < c <= t1]
t = time.time()
X, Y, tau2, out = fastsim.run(X, Y, fastsim.make_M(10), t0, t1, tau=tau, ckpts=ck)
assert (tau2 == tau).all()
np.savez_compressed(f'../data/long_baseline_{t0}_{t1}.npz', X=X, Y=Y, tau=tau, ck=np.array(ck),
                    states=np.stack([out[c] for c in ck], 1))
print('chunk', t0, t1, 'done in %.0fs' % (time.time() - t))
