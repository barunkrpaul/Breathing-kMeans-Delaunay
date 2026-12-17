"""Breathing k-means with the ORIGINAL C++ programs of Exponion (eakmeans) and Ball k-means
as inner solvers, against DNAK and the Numba versions of the same two methods.
All settings use the local breathing step and the same random numbers.

The C++ programs are command-line tools. Each call writes the centroids to a file and reads
the labels back. Their solver time is measured inside the program, so file input and output
are NOT counted against them. For Ball k-means the timer covers the whole call, including the
first assignment of all points (see build_cpp.sh). The centroids are recomputed as cluster means.

Build the programs first with build_cpp.sh and set DNAK_EXT to dnak-kmeans/experiments/external.  usage: python original_cpp.py "uber:50000:256:0+1+2,..." """
import os, re, subprocess, sys, tempfile, time, numpy as np, pandas as pd, warnings
from protocol import data, err_util_local, breathe_in, breathe_out, RES
from dnak_kmeans import run_algo, warmup
from sklearn.cluster import kmeans_plusplus
warnings.filterwarnings("ignore")
EXT = os.environ.get("DNAK_EXT", ""); EAK = os.path.join(EXT, "eakmeans", "bin", "blaslesskmeans"); BALL = os.path.join(EXT, "ballkm_t")
OUT = os.path.join(RES, "original_cpp_results.csv")

def finish(X, lab, k):
    cnt = np.bincount(lab, minlength=k); assert cnt.min() > 0, "empty cluster"
    C = np.stack([np.bincount(lab, X[:, j], k) for j in range(X.shape[1])], 1) / cnt[:, None]
    return C, float(((X - C[lab]) ** 2).sum())

def make_solver(name, X, tmp):
    if name in ("DNAK-6", "Exponion", "Ball"):
        def f(C):
            r = run_algo(name, X, C); return dict(C=r["C"], labels=r["labels"], sse=r["sse"], time=r["time"], iters=r["iters"])
        return f
    n, d = X.shape
    if name == "Exponion-C++":
        xf = os.path.join(tmp, "X.txt"); np.savetxt(xf, X, fmt="%.17g", header=f"{n} {d}", comments="")
        def f(C):
            cf = os.path.join(tmp, "C.txt"); lf = os.path.join(tmp, "lab.txt"); np.savetxt(cf, C, fmt="%.17g")
            out = subprocess.run([EAK, "-din", xf, "-cin", cf, "-nc", str(len(C)), "-alg", "expNS", "-lou", lf, "-cver", "1", "-nth", "1"],
                                 capture_output=True, text=True, check=True).stdout
            m = re.findall(r"rounds: (\d+).*?time : (\d+) ms", out)[-1]; lab = np.loadtxt(lf, dtype=np.int64)
            Cn, sse = finish(X, lab, len(C)); return dict(C=Cn, labels=lab, sse=sse, time=int(m[1]) / 1000.0, iters=int(m[0]))
        return f
    if name == "Ball-C++":
        xf = os.path.join(tmp, "X.csv"); np.savetxt(xf, X, fmt="%.17g", delimiter=",")
        def f(C):
            cf = os.path.join(tmp, "C.csv"); lf = os.path.join(tmp, "blab.txt"); np.savetxt(cf, C, fmt="%.17g", delimiter=",")
            out = subprocess.run([BALL, xf, cf, "0", lf], capture_output=True, text=True, check=True).stdout
            it = int(re.search(r"iterations\s*:\s*\|\|(\d+)", out).group(1)); tot = float(re.search(r"TotalMs:\s*\|\|([\d.eE+-]+)", out).group(1))
            lab = np.loadtxt(lf, dtype=np.int64); Cn, sse = finish(X, lab, len(C))
            return dict(C=Cn, labels=lab, sse=sse, time=tot / 1000.0, iters=it - 1)
        return f
    raise ValueError(name)

def breathing(X, C0, solve, m=5, tol=1e-4, seed=0):
    rng = np.random.default_rng(seed); T = dict(solver=0.0, breathe=0.0, calls=0, iters=0)
    def run(C):
        r = solve(np.ascontiguousarray(C)); T["solver"] += r["time"]; T["calls"] += 1; T["iters"] += r["iters"]; return r
    def eu(r):
        t = time.perf_counter(); o = err_util_local(X, r["C"], r["labels"]); T["breathe"] += time.perf_counter() - t; return o
    t0 = time.perf_counter(); r = run(C0); Eb, Cb = r["sse"], r["C"]
    while m > 0:
        E, _ = eu(r); r = run(breathe_in(r["C"], E, len(X), m, rng))
        _, U = eu(r); r = run(breathe_out(r["C"], U, m))
        if r["sse"] < Eb * (1 - tol): Eb, Cb = r["sse"], r["C"]
        else: m -= 1
    T["wall"] = time.perf_counter() - t0; T["sse"] = Eb; T["C"] = Cb; T["total"] = T["solver"] + T["breathe"]
    return T

SETTINGS = ["DNAK-6", "Exponion", "Ball", "Exponion-C++", "Ball-C++"]
if __name__ == "__main__":
    assert os.path.exists(EAK) and os.path.exists(BALL), "build the C++ programs and set DNAK_EXT"
    warmup(); done = set()
    if os.path.exists(OUT):
        p = pd.read_csv(OUT); done = set(zip(p.dataset, p.n, p.k, p.seed, p.solver))
    for spec in sys.argv[1].split(","):
        name, n, k, seeds = spec.split(":"); n, k = int(n), int(k); X = data(name, n, None); n = len(X)
        with tempfile.TemporaryDirectory() as tmp:
            solvers = {s: make_solver(s, X, tmp) for s in SETTINGS}
            for seed in [int(s) for s in seeds.split("+")]:
                C0 = kmeans_plusplus(X, k, random_state=seed)[0]; ref = None
                for s in SETTINGS:
                    if (name, n, k, seed, s) in done and s != "DNAK-6": continue
                    T = breathing(X, C0, solvers[s], seed=seed)
                    if ref is None: ref = T
                    same = bool(T["C"].shape == ref["C"].shape and np.allclose(T["C"], ref["C"], rtol=0, atol=1e-6) and abs(T["sse"] - ref["sse"]) <= 1e-9 * ref["sse"])
                    if (name, n, k, seed, s) in done: continue
                    row = dict(dataset=name, n=n, d=X.shape[1], k=k, seed=seed, solver=s, total=T["total"], solver_time=T["solver"], breathe=T["breathe"],
                               wall=T["wall"], calls=T["calls"], iters=T["iters"], sse=T["sse"], same_as_dnak=same)
                    pd.DataFrame([row]).to_csv(OUT, mode="a", header=not os.path.exists(OUT), index=False)
                    print(name, n, k, seed, s, round(T["total"], 2), "solver", round(T["solver"], 2), "wall", round(T["wall"], 2), same, flush=True)
