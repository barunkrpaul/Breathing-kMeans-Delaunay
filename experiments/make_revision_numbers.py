"""Builds numbers_revision.tex, the numbers added to the manuscript in the revision.
Inputs (all in results/): ties_check_results.csv, protocol_results.csv (laptop),
colab_run/protocol_results.csv,
colab_run/original_cpp_results.csv, colab_run/checks_results.csv.
usage: python make_revision_numbers.py [results_dir] [out.tex]"""
import os, sys, math, numpy as np, pandas as pd
RES = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(RES, "tables", "numbers_revision.tex")
key = ["dataset", "n", "k"]; N = {}
fmt_int = lambda v: f"{int(v):,}".replace(",", "{,}")

# tie and boundary-case check
t = pd.read_csv(os.path.join(RES, "ties_check_results.csv"))
p, r = t[t.perturbed], t[~t.perturbed]
for part, tag in ((p, "perturbed"), (r, "unperturbed")):
    z = part[["tie_points", "label_differences", "empty_clusters", "fallback_step", "fallback_solver"]].sum()
    assert (z == 0).all(), (tag, z.to_dict())
assert r.same_centroids.astype(bool).all() and (r.max_centroid_diff == 0).all() and (r.sse_rel_diff == 0).all()
assert (p.sse_rel_diff <= 1e-9).all()                     # stored Lloyd SSE of the main protocol reproduced
assert len(p) == len(r)
N["ChkRawRuns"] = len(r); N["ChkSteps"] = fmt_int(t.breathing_steps.sum())
gap = max(t.gap_error.max(), t.gap_utility.max()); N["ChkGap"] = "10^{%d}" % math.ceil(math.log10(gap))
m = p.merge(r, on=key + ["seed"], suffixes=("_p", "_r")); assert len(m) == len(r)
N["ChkPathDiff"] = int((m.calls_p != m.calls_r).sum()); N["ChkSseDiff"] = "%.1f" % (100 * (m.sse_p - m.sse_r).abs().div(m.sse_r).max())
u = r[r.dataset == "uber"].groupby("n").distinct_points.first(); N["DistinctUberA"] = fmt_int(u.loc[50000]); N["DistinctUberB"] = fmt_int(u.loc[200000])

# original C++ programs: part left out of the counted time
c = pd.read_csv(os.path.join(RES, "colab_run", "original_cpp_results.csv")); g = c.groupby(key + ["solver"])[["total", "wall"]].mean()
tot, wall = g.total.unstack(), g.wall.unstack(); cpp = ["Exponion-C++", "Ball-C++"]
extra = (wall[cpp] / tot[cpp] - 1) * 100; N["CppWallMin"] = "%.0f" % extra.min().min(); N["CppWallMax"] = "%.0f" % extra.max().max()
wr = wall[cpp].min(1) / wall["DNAK-6"]; N["CppWallRatioMin"] = "%.1f" % wr.min(); N["CppWallRatioMax"] = "%.1f" % wr.max()

# main protocol on the two machines
def table(path):
    d = pd.read_csv(path); assert d.identical.all() and len(d) == 270
    d["cfg"] = d.solver + np.where(d.local, "+local", "+full"); return d.groupby(key + ["cfg"]).total.mean().unstack(), d[(d.solver == "Lloyd") & (~d.local)].set_index(key + ["seed"])
(lap, la), (col, co) = table(os.path.join(RES, "protocol_results.csv")), table(os.path.join(RES, "colab_run", "protocol_results.csv"))
# the same seeding on the two machines: same first Lloyd solution, later path may differ
assert len(la) == len(co) == 30 and (((la.sse_init - co.sse_init).abs() / la.sse_init) < 1e-9).all()
dsse = (la.sse - co.sse).abs() / la.sse; N["MachSeedings"] = len(la); N["MachPathDiff"] = int((dsse > 1e-9).sum()); N["MachSseDiff"] = "%.1f" % (100 * dsse.max())
ratio = col / lap; N["MachMin"] = "%.1f" % ratio.min().min(); N["MachMax"] = "%.1f" % ratio.max().max()
s3 = col[["Hamerly+local", "Exponion+local", "Ball+local"]].min(1) / col["DNAK-6+local"]; N["ColabSthreeMin"] = "%.1f" % s3.min(); N["ColabSthreeMax"] = "%.1f" % s3.max()
assert (col.idxmin(1) == "DNAK-6+local").sum() == 5 and (lap.idxmin(1) == "DNAK-6+local").sum() == 5

# one breathing step, both forms compiled with Numba (Colab machine)
k = pd.read_csv(os.path.join(RES, "colab_run", "checks_results.csv")); assert k.same.all() and len(k) == 18
gk = k.groupby(key)[["t_numba", "t_local_numba"]].mean(); q = gk.t_numba / gk.t_local_numba
N["NbStepMin"] = "%.1f" % q.min(); N["NbStepMax"] = "%.0f" % q.max()

os.makedirs(os.path.dirname(os.path.abspath(OUT)), exist_ok=True)
open(OUT, "w").write("".join("\\newcommand{\\%s}{%s}\n" % kv for kv in N.items()))
print(open(OUT).read())
