"""Experiment B: an independent batch of 10,000 Gaussian starts (alpha = 0.5623413 ~ n^{-1/4}),
original schedule, run to t = 1e6.  Run as two halves:  python replicate.py 0 ; python replicate.py 1
Initial factors for all 10,000 runs are generated from one seed, so the halves are reproducible."""
import numpy as np, sys, time
import fastsim
part = int(sys.argv[1]); B, n, alpha, seed = 10000, 10, 0.5623413, 20261211
rng = np.random.default_rng(seed); sd = alpha / np.sqrt(n)
X0 = rng.normal(0, sd, (B, n, 2)); Y0 = rng.normal(0, sd, (B, n, 2))
sl = slice(part * B // 2, (part + 1) * B // 2)
CK = [10**3, 10**4, 10**5, 2 * 10**5, 5 * 10**5, 10**6]
t = time.time()
X, Y, tau, out = fastsim.run(X0[sl], Y0[sl], fastsim.make_M(n), 0, 10**6, ckpts=CK)
np.savez_compressed(f'../data/replicate_part{part}.npz', X0=X0[sl], Y0=Y0[sl], X=X, Y=Y, tau=tau, ck=np.array(CK),
                    states=np.stack([out[c] for c in CK], 1))
print('part', part, 'done in %.0fs' % (time.time() - t))
