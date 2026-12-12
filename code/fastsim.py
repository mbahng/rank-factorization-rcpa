"""Fast (numba) implementation of the simultaneous subgradient iteration used in the report.

    G_t = sign0(X_t Y_t^T - M),  X_{t+1} = X_t - eta_t G_t Y_t,  Y_{t+1} = Y_t - eta_t G_t^T X_t,

with the original schedule: eta_t = eta0 before the switch time tau (first t with G_t != -11^T),
eta_t = c/(t0 + t - tau) afterwards.  Arithmetic follows sim.py (study/) step for step; the
function `run` can start at any global step t_start with a known tau, which is how the archived
baseline E1a (stopped at t = 10^5) is continued under the *same* schedule.
"""
import numpy as np
import numba as nb


@nb.njit(cache=True)
def _traj(X, Y, M, t_start, T_end, tau, ck, c, t0, eta0, out):
    n, k = X.shape
    Z = np.empty((n, n)); G = np.empty((n, n)); GY = np.empty((n, k)); GtX = np.empty((n, k))
    switched = tau >= 0
    j = 0
    while j < ck.shape[0] and ck[j] <= t_start:
        j += 1
    for t in range(t_start, T_end):
        allneg = True
        for i in range(n):
            for l in range(n):
                s = 0.0
                for q in range(k):
                    s += X[i, q] * Y[l, q]
                r = s - M[i, l]
                g = 1.0 if r > 0 else (-1.0 if r < 0 else 0.0)
                G[i, l] = g
                if g != -1.0:
                    allneg = False
        if (not switched) and (not allneg):
            switched = True
            tau = t
        eta = c / (t0 + t - tau) if switched else eta0
        for i in range(n):
            for q in range(k):
                a = 0.0
                b = 0.0
                for l in range(n):
                    a += G[i, l] * Y[l, q]
                    b += G[l, i] * X[l, q]
                GY[i, q] = a
                GtX[i, q] = b
        for i in range(n):
            for q in range(k):
                X[i, q] -= eta * GY[i, q]
                Y[i, q] -= eta * GtX[i, q]
        if j < ck.shape[0] and t + 1 == ck[j]:
            for i in range(n):
                for q in range(k):
                    out[j, 0, i, q] = X[i, q]
                    out[j, 1, i, q] = Y[i, q]
            j += 1
    return tau


@nb.njit(parallel=True, cache=True)
def _batch(X, Y, M, t_start, T_end, tau, ck, c, t0, eta0):
    B, n, k = X.shape
    out = np.zeros((B, ck.shape[0], 2, n, k))
    tau2 = tau.copy()
    for b in nb.prange(B):
        tau2[b] = _traj(X[b], Y[b], M, t_start, T_end, tau[b], ck, c, t0, eta0, out[b])
    return out, tau2


def run(X, Y, M, t_start, T_end, tau=None, ckpts=(), c=0.5, t0=50.0, eta0=0.01):
    """Advance X,Y (B,n,k) from global step t_start to T_end. tau=-1 means 'not yet switched'.
    Returns final X,Y (copies), tau, and the states recorded at the checkpoint steps."""
    X = np.ascontiguousarray(X, dtype=np.float64).copy()
    Y = np.ascontiguousarray(Y, dtype=np.float64).copy()
    B = X.shape[0]
    tau = np.full(B, -1, np.int64) if tau is None else np.asarray(tau, np.int64)
    ck = np.array(sorted(set(int(x) for x in ckpts)), dtype=np.int64)
    out, tau2 = _batch(X, Y, np.asarray(M, np.float64), int(t_start), int(T_end), tau, ck, float(c), float(t0), float(eta0))
    return X, Y, tau2, dict(zip(ck.tolist(), [out[:, i] for i in range(len(ck))]))


def make_M(n=10, s=3.0):
    M = np.ones((n, n)); M[0, 0] += s; return M
