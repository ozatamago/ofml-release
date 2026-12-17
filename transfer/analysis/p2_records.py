"""Readers of the run records of Section 6.2 (40 true functions, six surrogate models).

GPN records     transfer/gpn/runs/p2_main/{source,target}/{ofml,indep}/rep_NN/  (final.json, rounds.jsonl, predictions.npz)
ensemble records transfer/ensembles/runs/p2_main_ens/<method>/rep_NN.{json,npz}
problems        transfer/gpn/runs/p2_main/problems/rep_NN.npz

Exclusion criterion (Appendix E): at the assimilation of the t-th target observation, t = 1..200, zeta_t is the
harmonic mean over the 16 particle populations of (effective sample size before resampling) / (number of particles);
a true function meets the criterion under a GP surrogate model if min_t zeta_t < 1e-3.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
import ofml_paths as OP  # noqa: E402

GPN = OP.TRANSFER / "gpn"
RUNS = GPN / "runs" / "p2_main"
ENS_RUNS = OP.TRANSFER / "ensembles" / "runs" / "p2_main_ens"
sys.path.insert(0, str(GPN))
os.environ.setdefault("OFML_GPN_ALLOW_ANY_GRID", "1")
import p2_common as C  # noqa: E402

T, N_REPS, N_CAND = 200, 40, 640
GROUPS = ("all", "serial", "merge")
GPN_MODELS = (("OFML-GPN", "ofml"), ("Independent-GPN", "indep"))
ENS = (("OFML-Ens", "ofml"), ("Shared-DAG-Ens", "sharedcell"), ("DAGNN-Cat-Ens", "dagnn_cat"), ("Shared-Ens", "shared"))
LABELS = [a for a, _ in GPN_MODELS] + [a for a, _ in ENS]
THRESHOLD = 1e-3


def problem(rep):
    return C.load_problem(str(RUNS / "problems" / f"rep_{rep:02d}.npz"))


def final(model, rep, stage="target"):
    return json.loads((RUNS / stage / model / f"rep_{rep:02d}" / "final.json").read_text())


def zeta(model, rep):
    """zeta_t for t = 1..200 (array of length 200), recomputed from the per-population effective sample sizes"""
    out = np.full(T + 1, np.nan)
    with open(RUNS / "target" / model / f"rep_{rep:02d}" / "rounds.jsonl") as f:
        for line in f:
            r = json.loads(line)
            if r["phase"] != "target":
                continue
            ess = np.asarray(r["island_ess"], dtype=np.float64)
            z = len(ess) / np.sum(1.0 / ess)
            assert abs(z - r["rules"]["harmonic"]) <= 1e-12 * max(1.0, z), (model, rep, r["t"])
            assert np.isnan(out[r["t"]])
            out[r["t"]] = z
    assert np.isfinite(out[1:]).all(), (model, rep)
    return out[1:]


def excluded(model, rep):
    return bool(zeta(model, rep).min() < THRESHOLD)


def gpn_field(model, rep, field):
    """(201, 640) array of a mixture quantity ('mean', 'variance' or 'pit') on the target candidates.  A particle
    system of Independent-GPN is recorded only when it is updated; its value at t is its last record with t' <= t."""
    z = np.load(RUNS / "target" / model / f"rep_{rep:02d}" / "predictions.npz")
    out = np.full((T + 1, N_CAND), np.nan)
    k = 0
    while f"s{k}_candidate" in z.files:
        cand, tt, v = z[f"s{k}_candidate"], z[f"s{k}_t"], z[f"s{k}_{field}"]
        assert tt[0] == 0 and np.all(np.diff(tt) > 0) and v.shape == (len(tt), len(cand))
        assert np.isnan(out[0, cand]).all()
        out[:, cand] = v[np.searchsorted(tt, np.arange(T + 1), side="right") - 1]
        k += 1
    assert np.isfinite(out).all() and k == (1 if model == "ofml" else 7)
    return out


def coverage(model, rep):
    """95% coverage at t = 0..200: fraction of the 640 candidates whose mixture PIT of the noise-free truth lies in
    [0.025, 0.975]"""
    pit = gpn_field(model, rep, "pit")
    return np.mean((pit >= 0.025) & (pit <= 0.975), axis=1)


def ens_mean(method, rep, prob):
    j = json.loads((ENS_RUNS / method / f"rep_{rep:02d}.json").read_text())
    assert j["status"] == "ok" and j["design_md5"] == prob.design_md5 and j["teacher_seed"] == prob.seed, (method, rep)
    pred = np.load(ENS_RUNS / method / f"rep_{rep:02d}.npz")["mean"].astype(np.float64)
    assert pred.shape == (T + 1, N_CAND)
    return pred, j
