"""Shared definitions: error measures, finite-time classification rule, Wilson intervals, certificate."""
import numpy as np, pickle, glob, os
HERE = os.path.dirname(os.path.abspath(__file__))
STUDY = os.environ.get("RPCA_STUDY", os.path.join(HERE, "..", "study"))
DATA = os.path.join(HERE, "..", "data")
n = 10
L = np.ones((n, n)); M = L.copy(); M[0, 0] = 4.0
NL, NM = np.linalg.norm(L), np.linalg.norm(M)

def measures(X, Y):
    """X,Y: (...,n,2). Returns dict of E_L, E_M, s_X, s_Y (second singular values)."""
    Z = X @ np.swapaxes(Y, -1, -2)
    return dict(EL=np.linalg.norm(Z - L, axis=(-2, -1)) / NL, EM=np.linalg.norm(Z - M, axis=(-2, -1)) / NM,
                sX=np.linalg.svd(X, compute_uv=False)[..., -1], sY=np.linalg.svd(Y, compute_uv=False)[..., -1])

CLASSES = ['mixed21', 'mixed12', 'nearM', 'both_small', 'unclassified']

def classify(m, tolL=1e-3, tolM=1e-3, small=1e-2, big=0.1):
    """Finite-time endpoint signature (the rule of the report; thresholds are parameters)."""
    EL, EM, sX, sY = m['EL'], m['EM'], m['sX'], m['sY']
    nearL = EL < tolL
    lab = np.full(EL.shape, 'unclassified', dtype=object)
    lab[nearL & (sY < small) & (sX > big)] = 'mixed21'
    lab[nearL & (sX < small) & (sY > big)] = 'mixed12'
    lab[nearL & (np.maximum(sX, sY) < small)] = 'both_small'
    lab[(EM < tolM) & ~nearL] = 'nearM'
    return lab

def counts(lab):
    return [int((lab == c).sum()) for c in CLASSES]

def wilson(k, N, z=1.959963984540054):
    if N == 0: return (np.nan, np.nan)
    p = k / N; den = 1 + z * z / N; cen = (p + z * z / (2 * N)) / den
    half = z * np.sqrt(p * (1 - p) / N + z * z / (4 * N * N)) / den
    return (max(0.0, cen - half), min(1.0, cen + half))

def certificate(X, Y, T, tau, n=10, m=103.0):
    """Theorem 2 test at step T (harmonic tail 0.5/(50+t-tau)) with the conservative tail bounds
    H_T <= 1/(4(49+S)), W_T <= 1/(8(49+S)), S=T-tau.  Returns (+1 pass pos, -1 pass neg, 0 inconclusive), D_T, eigs."""
    S = T - tau
    H = 0.25 / (49 + S); W = 0.125 / (49 + S)
    F = (X ** 2).sum(axis=(-2, -1)) + (Y ** 2).sum(axis=(-2, -1))
    D = n ** 2 * np.exp(n ** 2 * H) * (F * H + 4 * m * W)
    Delta = np.swapaxes(X, -1, -2) @ X - np.swapaxes(Y, -1, -2) @ Y
    e = np.linalg.eigvalsh(Delta)
    res = np.where(e[..., 0] > D, 1, np.where(e[..., 1] < -D, -1, 0))
    return res, D, e

def load_baseline():
    d = pickle.load(open(os.path.join(STUDY, 'res_E1a.pkl'), 'rb'))
    files = sorted(glob.glob(os.path.join(DATA, 'long_baseline_*.npz')), key=lambda f: int(f.split('_')[-2]))
    cks = [100000]; S = [np.stack([d['X'], d['Y']], 1)]
    for f in files:
        p = np.load(f); cks += [int(c) for c in p['ck']]; S += list(np.moveaxis(p['states'], 1, 0))
    return d, cks, np.stack(S, 1)

def load_replicate():
    P = [np.load(os.path.join(DATA, f'replicate_part{i}.npz')) for i in (0, 1)]
    return [int(c) for c in P[0]['ck']], np.concatenate([p['states'] for p in P]), np.concatenate([p['tau'] for p in P])

