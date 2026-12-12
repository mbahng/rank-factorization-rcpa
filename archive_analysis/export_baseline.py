"""Export one row per baseline run, in the original array order."""
import csv
from pathlib import Path
import pickle
import numpy as np

root = Path(__file__).resolve().parents[1]
with (root / "study/res_E1a.pkl").open("rb") as stream:
    run = pickle.load(stream)
X, Y = run["X"], run["Y"]
Z = X @ Y.swapaxes(1, 2)
M = np.ones((10, 10))
M[0, 0] = 4
EL = np.linalg.norm(Z - 1, axis=(1, 2)) / 10
EM = np.linalg.norm(Z - M, axis=(1, 2)) / np.linalg.norm(M)
sx, sy = (np.linalg.svd(a, compute_uv=False)[:, 1] for a in (X, Y))
eig = np.linalg.eigvalsh(X.swapaxes(1, 2) @ X - Y.swapaxes(1, 2) @ Y)
h = .25 / (49 + 100000 - run["tau"])
energy = (X**2 + Y**2).sum(axis=(1, 2))
bound = 100 * np.exp(100*h) * (energy*h + 4*103*h/2)
labels = np.select([(EL<.001)&(sx>.1)&(sy<.01), (EL<.001)&(sx<.01)&(sy>.1),
                    EM<.001, (EL<.001)&(sx<.01)&(sy<.01)],
                   ["mixed21","mixed12","nearM","both_small"], default="unclassified")
passes = (eig[:,0]>bound) | (eig[:,1]<-bound)
assert sum(passes)==175 and sum(EL<.001)==726 and len(X)==1000
with (root / "results/baseline_1000.csv").open("w", newline="") as stream:
    out = csv.writer(stream)
    out.writerow(["run_1based","switch_step","relative_error_L","relative_error_M","sigma2_X","sigma2_Y","endpoint_class","lambda_min","lambda_max","drift_bound","passes_exclusion"])
    out.writerows(zip(range(1,1001),run["tau"],EL,EM,sx,sy,labels,eig[:,0],eig[:,1],bound,passes))
