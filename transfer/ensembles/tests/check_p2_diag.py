#!/usr/bin/env python3
"""Checks of p2_models / p2_run (CPU, one thread).

(1) "diag" design (every leaf receives the same grid index = the p1 benchmark): for ofml, sharedcell, dagnn,
    dagnn_cat the initial parameters, the member predictions at initialisation and the gradient of the loss equal
    those of p1_models.FastEnsemble bit for bit, and a trajectory of p2_run equals that of p1_run bit for bit
    (chosen candidates, observations, member means), without and with torch.compile.
(2) "p2" design: the structure (rows, distinct columns), the Shared-Ens features, a short trajectory of every method
    (finite, complete records, observations replayed), and resume from a checkpoint gives the same records.

    python tests/check_p2_diag.py [T] [compile_T]
"""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import p1_models as PM  # noqa: E402
import p1_run as R1  # noqa: E402
import p2_models as PM2  # noqa: E402
import p2_run as R2  # noqa: E402

C = PM2.C
T = int(sys.argv[1]) if len(sys.argv) > 1 else 6
TC = int(sys.argv[2]) if len(sys.argv) > 2 else 3
torch.set_num_threads(1)
GG = Path(C.__file__).resolve().parent
DIAG = C.load_design(GG / "runs/p2_design/design_diag.json")
P2D = C.load_design(GG / "runs/p2_design/design.json")
ok = True


def check(name, cond):
    global ok
    print(f"  {'OK  ' if cond else 'FAIL'} {name}", flush=True)
    ok &= bool(cond)


# ---------------------------------------------------------------- (1) diag == p1
prob1 = PM.P.load_problem(PM.P.problem_path(R1.PROBLEM_ROOT, 2))
prob2 = C.load_problem(C.problem_path(GG / "runs/p2_gate/problems_diag", 2))
check("diag problem == p1 problem", np.array_equal(prob1.truth, prob2.truth) and np.array_equal(prob1.src_y, prob2.src_y)
      and np.array_equal(prob1.tgt_noise.reshape(448, -1), prob2.tgt_noise))
S = PM2.DesignStructure.build(DIAG)
check("diag structure: keys == p1 distinct subterms in order",
      [tuple(k[0] for k in lev) for lev in S.levels] == [tuple(lev) for lev in PM.STRUCT.levels]
      and len(S.cols) == 1 and S.n_cand == 17 * 64)
cfg_small = PM.NetConfig(n_hidden=2, width=12, latent_dim=3, n_members=3, steps=60)
rng = np.random.default_rng(0)
cells = np.concatenate([prob1.src_cells, PM.P.tgt_flat_cells()[rng.integers(0, 448, 30)]])
ys = rng.standard_normal(len(cells))
for meth in ("ofml", "sharedcell", "dagnn", "dagnn_cat"):
    print(meth)
    e1 = PM.FastEnsemble(meth, cfg_small, seed_base=prob1.seed, y_mean=0.3, y_std=1.7)
    e2 = PM2.P2Ensemble(meth, cfg_small, DIAG, seed_base=prob1.seed, y_mean=0.3, y_std=1.7, S=S)
    check("initial parameters", e1.init_params.keys() == e2.init_params.keys()
          and all(torch.equal(e1.init_params[k], e2.init_params[k]) for k in e1.init_params))
    with torch.no_grad():
        a = e1.fwd(e1.init_params, e1.xb).reshape(cfg_small.n_members, -1)
        b = e2.fwd(e2.init_params)
    check("predictions at initialisation (bitwise)", torch.equal(a, b))
    g = []
    for e, f in ((e1, lambda p: e1.fwd(p, e1.xb).reshape(cfg_small.n_members, -1)), (e2, e2.fwd)):
        p = {k: v.clone().requires_grad_(True) for k, v in e.init_params.items()}
        out = f(p)
        (out * torch.linspace(-1, 1, out.shape[1])).sum().backward()
        g.append({k: v.grad for k, v in p.items()})
    check("gradient (bitwise)", all(torch.equal(g[0][k], g[1][k]) for k in g[0]))
    e1.fit(cells, ys)
    e2.fit(cells, ys)
    check("fit -> member targets (bitwise)", np.array_equal(e1.member_targets(), e2.member_targets()))

cfg_sel = lambda m: R1.config_from(str(HERE / f"runs/hpo_2026-11-05_wide/selected_{m}.json"), None, None, None)  # noqa
for meth in ("ofml", "sharedcell", "dagnn_cat"):
    for comp, TT in ((False, T), (True, TC)):
        o1 = R1.run_trajectory(meth, cfg_sel(meth), prob1, TT, compile_=comp)
        o2 = R2.run_trajectory(meth, cfg_sel(meth), DIAG, prob2, TT, compile_=comp)
        same = (o1["rec"]["chosen"] == o2["rec"]["chosen"] and o1["rec"]["y_obs"] == o2["rec"]["y_obs"]
                and np.array_equal(o1["mean"], o2["mean"]) and np.array_equal(o1["var"], o2["var"]))
        dn = np.max(np.abs(np.array(o1["rec"]["nrmse"]) - np.array(o2["rec"]["nrmse"])))
        check(f"{meth} trajectory T={TT} compile={comp}: p2(diag) == p1 bitwise (|dNRMSE| {dn:.1e})", same and dn < 1e-12)

# ---------------------------------------------------------------- (2) p2 design
print("p2 design")
S2 = PM2.DesignStructure.build(P2D)
nrows = [S2.rows[r] for r in S2.roots]
check(f"rows per protocol {nrows}", nrows == [len(x) for x in P2D.points] and S2.n_cand == sum(nrows))
ucols = {(len(x[:, k]), x[:, k].tobytes()) for x in P2D.points for k in range(x.shape[1])}
check(f"distinct leaf columns {len(S2.cols)} == distinct design columns {len(ucols)}", len(S2.cols) == len(ucols))
F = S2.shared_feat
off = P2D.cand_offset
ok_f = True
for p, term in enumerate(C.PROTOCOL_TERMS):
    L = C.n_leaves_of(term)
    blk = F[off[p]:off[p] + len(P2D.points[p])]
    ok_f &= np.array_equal(blk[:, :L], C.WX[P2D.points[p]].astype(np.float32)) and not blk[:, L:3].any()
    ok_f &= np.array_equal(blk[:, 3:6], np.tile([1.0] * L + [0.0] * (3 - L), (len(blk), 1)))
    cnt = PM.type_counts(PM.parse_term(term))
    ok_f &= np.array_equal(blk[:, 6:], np.tile([cnt[t] for t in PM.NODE_TYPES], (len(blk), 1)))
check("Shared-Ens features (slots, used flags, type counts)", ok_f)
probp = C.load_problem(C.problem_path(GG / "runs/p2_main/problems", 0))
for meth in PM2.METHODS:
    cfg = PM.NetConfig(n_hidden=2, width=12, latent_dim=3, n_members=3, steps=60)
    o = R2.run_trajectory(meth, cfg, P2D, probp, 4)
    r = o["rec"]
    visits = np.zeros(P2D.n_tgt_cells, dtype=np.int64)
    rep = [C.observe(probp, c, visits) for c in r["chosen"]]
    check(f"{meth}: p2 trajectory T=4 complete, finite, observations replayed (nrmse {[round(v, 3) for v in r['nrmse']]})",
          o["status"] == "ok" and r["t"] == list(range(5)) and o["mean"].shape == (5, 640)
          and all(len(b) == 7 for b in r["nrmse_by_target"]) and np.all(np.isfinite(r["nrmse"]))
          and np.all(np.isfinite(r["nrmse_merge"])) and rep == r["y_obs"])
cfg = PM.NetConfig(n_hidden=1, width=8, latent_dim=2, n_members=2, steps=40)
full = R2.run_trajectory("ofml", cfg, P2D, probp, 12)
with tempfile.TemporaryDirectory() as d:
    ck = Path(d) / "ck.json"
    part = R2.run_trajectory("ofml", cfg, P2D, probp, 12, ckpt=ck, ckpt_every=5, stop_after=5)
    assert part["status"] == "stopped" and ck.exists()
    res = R2.run_trajectory("ofml", cfg, P2D, probp, 12, ckpt=ck, ckpt_every=5)
check("resume identical", res["rec"]["chosen"] == full["rec"]["chosen"] and res["rec"]["nrmse"] == full["rec"]["nrmse"]
      and np.array_equal(res["mean"], full["mean"]))
print("ALL_OK" if ok else "FAILED")
