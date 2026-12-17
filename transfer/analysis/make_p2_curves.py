"""NRMSE curves of the six surrogate models on the 40 true functions of Section 6.2, and the exclusion decisions.

NRMSE is p2_common.nrmse (each target protocol has the same weight; groups all / serial / merge).  The curves of the
GP surrogate models are checked against the NRMSE stored in final.json.
Output: outputs/tables/p2_curves.npz (read by make_exp62.py and p2_input_distance.py).
usage: python make_p2_curves.py
"""
import numpy as np

import p2_records as R

C = R.C


def main():
    hit = {m: np.array([R.excluded(m, rep) for rep in range(R.N_REPS)]) for _, m in R.GPN_MODELS}
    for _, m in R.GPN_MODELS:      # the decision stored by the run is the same
        assert all(R.final(m, rep)["excluded_target"]["B"] == bool(hit[m][rep]) for rep in range(R.N_REPS))
    curves = {lab: {g: np.zeros((R.N_REPS, R.T + 1)) for g in R.GROUPS} for lab in R.LABELS}
    worst = 0.0
    for rep in range(R.N_REPS):
        prob = R.problem(rep)
        for lab, model in R.GPN_MODELS:
            pred = R.gpn_field(model, rep, "mean")
            steps = R.final(model, rep)["steps"]
            for g in R.GROUPS:
                c = np.array([C.nrmse(pred[t], prob, g) for t in range(R.T + 1)])
                worst = max(worst, float(np.max(np.abs(c - np.array([s["nrmse"][g] for s in steps])))))
                curves[lab][g][rep] = c
        for lab, method in R.ENS:
            pred, _ = R.ens_mean(method, rep, prob)
            for g in R.GROUPS:
                curves[lab][g][rep] = [C.nrmse(pred[t], prob, g) for t in range(R.T + 1)]
    print("max |recomputed - final.json| of the GPN NRMSE:", worst)
    assert worst < 1e-9
    out = R.OP.OUT_TABLES / "p2_curves.npz"
    np.savez(out, labels=np.array(R.LABELS), groups=np.array(R.GROUPS), hit_ofml=hit["ofml"], hit_indep=hit["indep"],
             **{f"{lab}|{g}": curves[lab][g] for lab in R.LABELS for g in R.GROUPS})
    both = ~hit["ofml"] & ~hit["indep"]
    print("wrote", out, "| functions used for the comparison:", int(both.sum()), np.flatnonzero(both).tolist())


if __name__ == "__main__":
    main()
