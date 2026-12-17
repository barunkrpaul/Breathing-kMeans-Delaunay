"""Two extra checks: (a) point-weighted number of Delaunay neighbours at converged solutions,
(b) time of one breathing step: full matrix in NumPy, full scan compiled with Numba, local routine."""
import time, numpy as np, pandas as pd, numba as nb
from protocol import data, err_util_full, err_util_local, RES
from dnak_kmeans import run_algo, warmup
from dnak_kmeans.runner import delaunay_csr
from sklearn.cluster import kmeans_plusplus
@nb.njit(cache=True)
def err_util_numba(X, C):
    n, d = X.shape; k = C.shape[0]; E = np.zeros(k); U = np.zeros(k)
    for i in range(n):
        b1 = np.inf; b2 = np.inf; a = 0
        for j in range(k):
            s = 0.0
            for t in range(d):
                v = X[i, t] - C[j, t]; s += v * v
            if s < b1: b2 = b1; b1 = s; a = j
            elif s < b2: b2 = s
        E[a] += b1; U[a] += b2 - b1
    return E, U
@nb.njit(cache=True)
def _local_numba(X, C, a, ptr, idx):
    n, d = X.shape; k = C.shape[0]; E = np.zeros(k); U = np.zeros(k)
    for i in range(n):
        c = a[i]; b1 = 0.0
        for t in range(d):
            v = X[i, t] - C[c, t]; b1 += v * v
        b2 = np.inf
        for p in range(ptr[c], ptr[c + 1]):
            j = idx[p]; s = 0.0
            for t in range(d):
                v = X[i, t] - C[j, t]; s += v * v
            if s < b2: b2 = s
        E[c] += b1; U[c] += b2 - b1
    return E, U
def err_util_local_numba(X, C, a):
    ptr, idx = delaunay_csr(C); return _local_numba(X, C, a, ptr, idx)
warmup(); _local_numba(np.random.rand(50, 2), np.random.rand(5, 2), np.zeros(50, np.int64), np.array([0, 1, 2, 3, 4, 5]), np.array([1, 0, 1, 2, 3])); err_util_numba(np.random.rand(50, 2), np.random.rand(5, 2)); rows = []
for nm, n, k in [("quake", 0, 64), ("quake", 0, 256), ("uber", 50000, 64), ("uber", 50000, 256), ("uber", 200000, 256), ("uber", 50000, 1024)]:
    X = data(nm, n, None)
    for seed in (0, 1, 2):
        r = run_algo("DNAK-6", X, kmeans_plusplus(X, k, random_state=seed)[0]); C, a = r["C"], r["labels"]
        ptr, idx = delaunay_csr(C); deg = np.diff(ptr)
        t = {}
        for name, f in (("numpy", lambda: err_util_full(X, C)), ("numba", lambda: err_util_numba(X, C)), ("local", lambda: err_util_local(X, C, a)), ("localnb", lambda: err_util_local_numba(X, C, a))):
            best = np.inf
            for _ in range(3):
                t0 = time.perf_counter(); out = f(); best = min(best, time.perf_counter() - t0)
            t[name] = best; t["o_" + name] = out
        ok = all(np.allclose(t["o_numpy"][i], t["o_" + m][i], rtol=1e-9, atol=1e-12) for i in (0, 1) for m in ("numba", "local", "localnb"))
        rows.append(dict(dataset=nm, n=len(X), k=k, seed=seed, deg_mean=deg.mean(), deg_pointweighted=deg[a].mean(), deg_max=deg.max(),
                         t_numpy=t["numpy"], t_numba=t["numba"], t_local=t["local"], t_local_numba=t["localnb"], same=ok)); print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(RES + "/checks_results.csv", index=False)
d = pd.DataFrame(rows); print(d.groupby(["dataset", "n", "k"])[["deg_mean", "deg_pointweighted", "deg_max", "t_numpy", "t_numba", "t_local", "t_local_numba"]].mean().round(4)); print(d.same.all())
