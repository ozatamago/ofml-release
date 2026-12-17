"""Values of Appendix E and Appendix G for Section 6.2, recomputed from the run records.

1. tab:gpm-exclusion and the decision for every true function (written to outputs/tables/p2_exclusion.csv)
2. 95% coverage of the two GP surrogate models (sec:gpm-diagnostics)
3. numbers of sequential Monte Carlo stages of the source data (sec:gpm-gp)
4. median wall-clock times, GPU hours and CPU thread-hours (Appendix G: tab:repro-runtimes, tab:repro-total)

usage: python p2_appendix_values.py
"""
import csv

import numpy as np

import p2_records as R

reps = range(R.N_REPS)
zmin = {m: np.array([R.zeta(m, r).min() for r in reps]) for _, m in R.GPN_MODELS}
hit = {m: zmin[m] < R.THRESHOLD for m in zmin}
either = hit["ofml"] | hit["indep"]
used = np.flatnonzero(~either)

print("== tab:gpm-exclusion")
print("Drawn                                                 ", R.N_REPS)
print("Met the exclusion criterion under OFML-GPN            ", int(hit["ofml"].sum()), np.flatnonzero(hit["ofml"]).tolist())
print("Met the exclusion criterion under Independent-GPN     ", int(hit["indep"].sum()), np.flatnonzero(hit["indep"]).tolist())
print("Met it under at least one GP surrogate model          ", int(either.sum()))
print("Used for the comparison of the surrogate models       ", len(used), used.tolist())
print("Functions excluded under OFML-GPN but not under Independent-GPN:", int((hit["ofml"] & ~hit["indep"]).sum()))
out = R.OP.OUT_TABLES / "p2_exclusion.csv"
with open(out, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["true_function", "min_zeta_ofml_gpn", "excluded_ofml_gpn", "min_zeta_independent_gpn",
                "excluded_independent_gpn", "used"])
    for r in reps:
        w.writerow([r, f"{zmin['ofml'][r]:.6g}", int(hit["ofml"][r]), f"{zmin['indep'][r]:.6g}", int(hit["indep"][r]),
                    int(not either[r])])
print("wrote", out)

print("== 95% coverage (sec:gpm-diagnostics)")
for lab, m in R.GPN_MODELS:
    cov = np.array([R.coverage(m, r) for r in reps])                 # (40, 201)
    stored = np.array([[s["coverage"][2] for s in R.final(m, r)["steps"]] for r in reps])
    assert np.max(np.abs(cov - stored)) < 1e-12
    late = cov[:, 101:].mean(axis=1)
    lu = late[used]
    print(f"{lab:16s} 27 functions: t=0 {cov[used, 0].mean():.3f}, t=200 {cov[used, 200].mean():.3f}, late {lu.mean():.3f}, "
          f"late < 0.90 on {int((lu < 0.90).sum())} (functions {used[lu < 0.90].tolist()}), minimum {lu.min():.3f} | "
          f"40 functions: late {late.mean():.3f}")

print("== source data of OFML-GPN (sec:gpm-gp)")
st = np.array([R.final("ofml", r)["source_endpoint"]["stages"] for r in reps])
print(f"sequential Monte Carlo stages: min {st.min()}, median {np.median(st):g}, max {st.max()}")

print("== Appendix G")
sec = {}
with open(R.RUNS / "process_seconds.csv") as f:
    for row in csv.DictReader(f):
        sec[row["model"], int(row["rep"]), row["stage"]] = float(row["seconds"])
ofml = np.array([sec["ofml", r, "source"] + sec["ofml", r, "target"] for r in reps])
src = np.array([sec["ofml", r, "source"] for r in reps])
ind = np.array([sec["indep", r, "target"] for r in reps])
print(f"OFML-GPN        median {np.median(ofml) / 3600:.1f} h ({np.median(ofml):.0f} s); source data: median {np.median(src) / 60:.1f} min")
print(f"Independent-GPN median {np.median(ind) / 60:.1f} min ({np.median(ind):.0f} s)")
print(f"GPU hours (H100 NVL): OFML-GPN {ofml.sum() / 3600:.1f} + Independent-GPN {ind.sum() / 3600:.1f} = {(ofml.sum() + ind.sum()) / 3600:.1f}")
tot_used = tot_other = 0.0
for lab, method in R.ENS:
    s = np.array([R.ens_mean(method, r, R.problem(r))[1]["seconds"] for r in reps])
    tot_used += s[used].sum()
    tot_other += s[either].sum()
    print(f"{lab:16s} median {np.median(s) / 60:.1f} min")
print(f"CPU thread-hours of the deep ensembles: 27 functions {tot_used / 3600:.1f}, other 13 functions {tot_other / 3600:.1f}")
