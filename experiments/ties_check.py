"""Tie and boundary-case check (exactness only, no timing).

Each (data set, n, k, seeding) is run on the data with the 1e-9 perturbation of protocol.py
and on the same data without it. Two settings are compared:
  reference : Lloyd with the full distance matrix in the breathing step
  proposed  : DNAK with the local breathing step
In every breathing step of the proposed setting the script counts
  * points whose two nearest centroids are at exactly equal squared distance,
  * points whose solver label is not the nearest centroid found in the full matrix,
  * empty clusters,
  * Delaunay calls that fell back to the complete graph (breathing step and solver),
and it records the largest gap between the error and utility from the full matrix and
from the Delaunay neighbours, relative to the total error.

usage: python ties_check.py OUT.csv [spec]      spec as in protocol.py, default: all six configurations
Set BK_REPO to the repository folder (with experiments/ and data/) if the script is not inside it.
With the perturbation the Lloyd reference is not rerun; the SSE is compared with the stored
value in results/protocol_results.csv (BK_STORED can point to another copy of that file)."""
import os, sys, math, numpy as np, pandas as pd, warnings
REPO = os.environ.get("BK_REPO", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "experiments"))
from scipy.spatial.distance import cdist
from sklearn.cluster import kmeans_plusplus
import dnak_kmeans.runner as R
from dnak_kmeans import run_algo
import protocol as P
warnings.filterwarnings("ignore")
STORED = os.environ.get("BK_STORED", os.path.join(REPO, "results", "protocol_results.csv"))
SPEC = "quake:0:64:0+1+2,quake:0:256:0+1+2,uber:50000:64:0+1+2,uber:50000:256:0+1+2,uber:200000:256:0+1+2,uber:50000:1024:0+1+2"
CNT = dict(fb_step=0, fb_solver=0, graphs_solver=0)

def is_complete(ptr, k):
    return int(ptr[-1]) == k * (k - 1)

_csr, _full = R.delaunay_csr, R.delaunay_full
def csr_step(C, stats=None):                      # graph of the breathing step
    out = _csr(C, stats); CNT["fb_step"] += is_complete(out[0], len(C)); return out
def csr_solver(C, stats=None):                    # graphs built inside the solver
    out = _csr(C, stats); CNT["graphs_solver"] += 1; CNT["fb_solver"] += is_complete(out[0], len(C)); return out
def full_solver(C):
    out = _full(C); CNT["graphs_solver"] += 1; CNT["fb_solver"] += is_complete(out[0], len(C)); return out
P.delaunay_csr = csr_step; R.delaunay_csr = csr_solver; R.delaunay_full = full_solver

def load(name, n, perturb):
    """Same points as protocol.data; the noise is added only if perturb is true."""
    if name == "uber":
        d = pd.read_csv(os.path.join(P.DATA, "uber-rides-data1.csv")); u = d[(d.Lat.between(40.5, 41.0)) & (d.Lon.between(-74.3, -73.6))]
        s = u.sample(n, random_state=0); X = np.c_[(s.Lon.values - s.Lon.mean()) * np.cos(np.deg2rad(s.Lat.mean())), s.Lat.values - s.Lat.mean()]
    else:
        q = pd.read_csv(os.path.join(P.DATA, "earthquakes-23k.csv")).dropna(); la, lo = np.deg2rad(q.Latitude.values), np.deg2rad(q.Longitude.values)
        X = np.c_[np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)]
    X = (X - X.mean(0)) / X.std()
    if perturb: X = X + 1e-9 * np.random.default_rng(12345).standard_normal(X.shape)
    return np.ascontiguousarray(X)

def breathing(X, C0, solver, local, audit, m=5, tol=1e-4, seed=0):
    rng = np.random.default_rng(seed)
    S = dict(calls=0, steps=0, tie_pts=0, tie_steps=0, label_diff=0, empty=0, gapE=0.0, gapU=0.0)
    def solve(C):
        S["calls"] += 1; return run_algo(solver, X, C)
    def eu(r):
        C, a = r["C"], r["labels"]; S["steps"] += 1
        if not audit:
            return P.err_util_local(X, C, a) if local else P.err_util_full(X, C)
        k = len(C); D = cdist(X, C, "sqeuclidean"); srt = D.argpartition(kth=1)[:, :2].copy(); rr = np.arange(len(X))
        da, db = D[rr, srt[:, 0]], D[rr, srt[:, 1]]; del D
        af = np.where(da <= db, srt[:, 0], srt[:, 1]); d1, d2 = np.minimum(da, db), np.maximum(da, db)
        Ef, Uf = np.bincount(af, d1, k), np.bincount(af, d2 - d1, k)          # as err_util_full
        t = int((da == db).sum()); S["tie_pts"] += t; S["tie_steps"] += t > 0
        S["label_diff"] += int((af != a).sum()); S["empty"] += int((np.bincount(a, minlength=k) == 0).sum())
        El, Ul = P.err_util_local(X, C, a)
        S["gapE"] = max(S["gapE"], float(np.abs(Ef - El).max() / Ef.sum())); S["gapU"] = max(S["gapU"], float(np.abs(Uf - Ul).max() / Ef.sum()))
        return (El, Ul) if local else (Ef, Uf)
    r = solve(C0); Eb, Cb = r["sse"], r["C"]
    while m > 0:
        E, _ = eu(r); r = solve(P.breathe_in(r["C"], E, len(X), m, rng))
        _, U = eu(r); r = solve(P.breathe_out(r["C"], U, m))
        if r["sse"] < Eb * (1 - tol): Eb, Cb = r["sse"], r["C"]
        else: m -= 1
    S["sse"] = Eb; S["C"] = Cb
    return S

if __name__ == "__main__":
    OUT = sys.argv[1]; spec = sys.argv[2] if len(sys.argv) > 2 else SPEC
    stored = pd.read_csv(STORED); stored = stored[(stored.solver == "Lloyd") & (~stored.local)].set_index(["dataset", "n", "k", "seed"]).sse
    from dnak_kmeans.data import make_blobs, kmeanspp_init
    for d in (2, 3):                                # compile the two solvers
        Xw = make_blobs(800, d, 6, seed=0); Cw = kmeanspp_init(Xw, 12, seed=0)
        for nm in ("Lloyd", "DNAK-6"): run_algo(nm, Xw, Cw, max_iter=6)
    done = set()
    if os.path.exists(OUT):
        p = pd.read_csv(OUT); done = set(zip(p.dataset, p.n, p.k, p.seed, p.perturbed))
    for item in spec.split(","):
        name, n, k, seeds = item.split(":"); n, k = int(n), int(k)
        for perturb in (True, False):
            X = load(name, n, perturb); nn = len(X)
            if perturb: assert np.array_equal(X, P.data(name, n, None))
            distinct = len(np.unique(X, axis=0))
            for seed in [int(s) for s in seeds.split("+")]:
                if (name, nn, k, seed, perturb) in done: continue
                C0 = kmeans_plusplus(X, k, random_state=seed)[0]
                for key in CNT: CNT[key] = 0
                T = breathing(X, C0, "DNAK-6", True, True, seed=seed); c = dict(CNT)
                if perturb:                         # reference: stored Lloyd run of the main protocol
                    ref_sse = float(stored.loc[(name, nn, k, seed)]); same_c = np.nan; dc = np.nan; ref = "stored"
                else:
                    Rf = breathing(X, C0, "Lloyd", False, False, seed=seed); ref_sse = Rf["sse"]; ref = "rerun"
                    same_shape = T["C"].shape == Rf["C"].shape
                    dc = float(np.abs(T["C"] - Rf["C"]).max()) if same_shape else np.inf; same_c = bool(same_shape and dc <= 1e-9)
                row = dict(dataset=name, n=nn, d=X.shape[1], k=k, seed=seed, perturbed=perturb, distinct_points=distinct, calls=T["calls"], breathing_steps=T["steps"],
                           tie_points=T["tie_pts"], steps_with_ties=T["tie_steps"], label_differences=T["label_diff"], empty_clusters=T["empty"],
                           fallback_step=c["fb_step"], fallback_solver=c["fb_solver"], solver_graphs=c["graphs_solver"], gap_error=T["gapE"], gap_utility=T["gapU"],
                           sse=T["sse"], reference=ref, reference_sse=ref_sse, sse_rel_diff=abs(T["sse"] - ref_sse) / ref_sse, max_centroid_diff=dc, same_centroids=same_c)
                pd.DataFrame([row]).to_csv(OUT, mode="a", header=not os.path.exists(OUT), index=False)
                print({a: b for a, b in row.items() if a not in ("d", "sse", "reference_sse")}, flush=True)
