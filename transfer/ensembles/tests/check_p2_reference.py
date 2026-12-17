#!/usr/bin/env python3
"""Check of p2_models on the "p2" design against a naive reference without sharing (2026-11-28; reference written
by the review of p2_models): every protocol term is evaluated separately on its D_p design points, leaf k receiving
WX[points[:, k]]; DAGNN-Cat has one input node per leaf.  The forwards of P2Ensemble must agree up to float32
rounding (max |difference| < 1e-6 relative to the output scale), and the dense loss must equal the per-row MSE
(relative difference < 1e-6), with repeated cells.

    python tests/check_p2_reference.py
"""
import sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
torch.set_num_threads(1)
import p1_models as PM, p2_models as PM2
C = PM2.C
GG = str(Path(C.__file__).resolve().parent / "runs") + "/"
D = C.load_design(GG + "p2_design/design.json")
prob = C.load_problem(C.problem_path(GG + "p2_main/problems", 0))
cfg = PM.NetConfig(n_hidden=2, width=12, latent_dim=3, n_members=3, steps=60)
_lin, _mlp, _gru = PM._lin, PM._mlp, PM._gru
NT = PM.NODE_TYPES

def ref_ofml(p, cfg):
    outs = []
    for pi, term in enumerate(C.PROTOCOL_TERMS):
        u = PM.parse_term(term); pts = D.points[pi]; it = iter(range(pts.shape[1]))
        def ev(u):
            if len(u) == 1:
                k = next(it); x = torch.as_tensor(C.WX[pts[:, k]], dtype=torch.float32)[None, :, None].expand(cfg.n_members, -1, -1)
                return _mlp(p, f"ops.{u[0]}", _lin(p, "embed", x), cfg.n_hidden)
            ch = [ev(c) for c in u[1:]]
            return _mlp(p, f"ops.{u[0]}", torch.cat(ch, -1), cfg.n_hidden)
        outs.append(_mlp(p, "obs", ev(u), cfg.n_hidden)[..., 0])
    return torch.cat(outs, 1)

def ref_sharedcell(p, cfg):
    E = p["type_emb.weight"]; M = cfg.n_members; outs = []
    for pi, term in enumerate(C.PROTOCOL_TERMS):
        u = PM.parse_term(term); pts = D.points[pi]; it = iter(range(pts.shape[1]))
        def ev(u):
            if len(u) == 1:
                k = next(it); x = torch.as_tensor(C.WX[pts[:, k]], dtype=torch.float32)[None, :, None].expand(M, -1, -1)
                ins = [_lin(p, "embed", x)]
            else:
                ins = [ev(c) for c in u[1:]]
            if len(ins) == 1: ins.append(torch.zeros_like(ins[0]))
            e = E[:, NT.index(u[0])][:, None, :].expand(M, ins[0].shape[1], E.shape[-1])
            return _mlp(p, "cell", torch.cat(ins + [e], -1), cfg.n_hidden)
        outs.append(_mlp(p, "obs", ev(u), cfg.n_hidden)[..., 0])
    return torch.cat(outs, 1)

def ref_dagnn_cat(p, cfg):
    # per protocol graph: one input node per leaf (no sharing), one node per subterm occurrence, R
    L = PM.dagnn_dims(cfg)[0]; E = p["emb.weight"]; M = cfg.n_members; d = E.shape[-1]; outs = []
    for pi, term in enumerate(C.PROTOCOL_TERMS):
        u0 = PM.parse_term(term); pts = D.points[pi]; Dp = len(pts)
        nodes = []  # (id, type, parents, x)
        cnt = iter(range(pts.shape[1]))
        def build(u):
            if len(u) == 1:
                k = next(cnt); i_in = len(nodes); nodes.append(("in", (), k)); i = len(nodes); nodes.append((u[0], (i_in,), None)); return i
            ps = tuple(build(c) for c in u[1:]); i = len(nodes); nodes.append((u[0], ps, None)); return i
        root = build(u0); r = len(nodes); nodes.append(("R", (root,), None))
        def h0(n):
            t, ps, k = n
            if t == "in":
                x = torch.as_tensor(C.WX[pts[:, k]], dtype=torch.float32)[None, :, None].expand(M, -1, -1)
                return _lin(p, "inp", x)
            return E[:, PM.DAGNN_VOCAB.index(t)][:, None, :].expand(M, Dp, d)
        hp = [h0(n) for n in nodes]; per = [hp[r]]
        for l in range(L):
            hc = [None] * len(nodes)
            for i, (t, ps, k) in enumerate(nodes):  # topological by construction
                if not ps: m = torch.zeros(M, Dp, d)
                else:
                    hs = [hc[q] for q in ps]
                    if len(hs) == 1: hs.append(torch.zeros_like(hs[0]))
                    m = _lin(p, f"msg.{l}", torch.cat(hs, -1))
                hc[i] = _gru(p, l, hp[i], m)
            per.append(hc[r]); hp = hc
        z = torch.cat(per, -1)
        outs.append(_lin(p, "read2", torch.relu(_lin(p, "read1", z)))[..., 0])
    return torch.cat(outs, 1)

def ref_shared(p, cfg):
    outs = []
    for pi, term in enumerate(C.PROTOCOL_TERMS):
        pts = D.points[pi]; Lp = pts.shape[1]; u = PM.parse_term(term); cnt = PM.type_counts(u)
        f = np.zeros((len(pts), 11), np.float32); f[:, :Lp] = C.WX[pts]; f[:, 3:3 + Lp] = 1; f[:, 6:] = [cnt[t] for t in NT]
        outs.append(PM2.f_shared(p, torch.as_tensor(f)[None].expand(cfg.n_members, -1, -1), cfg))
    return torch.cat(outs, 1)

ok = True
refs = dict(ofml=ref_ofml, sharedcell=ref_sharedcell, dagnn_cat=ref_dagnn_cat, shared=ref_shared)
for meth, rf in refs.items():
    e = PM2.P2Ensemble(meth, cfg, D, seed_base=prob.seed)
    with torch.no_grad():
        a = e.fwd(e.init_params); b = rf(e.init_params, cfg)
    err, scale = float((a - b).abs().max()), float(b.abs().max())
    good = err < 1e-6 * max(1.0, scale)
    print(f"  {'OK  ' if good else 'FAIL'} {meth} forward vs reference: max|diff| {err:.1e} (scale {scale:.2f})")
    ok &= good
    # loss: dense vs per-row
    rng = np.random.default_rng(1)
    tg = D.tgt_flat_cells()
    cells = np.concatenate([prob.src_cells, tg[rng.integers(0, len(tg), 50)], tg[[3, 3, 3]]])
    ys = rng.standard_normal(len(cells))
    w = torch.as_tensor(np.bincount(cells, minlength=e.S.n_cand) / len(cells), dtype=torch.float32)
    s = torch.as_tensor(np.bincount(cells, weights=ys, minlength=e.S.n_cand) / len(cells), dtype=torch.float32)
    q = torch.tensor(float(np.mean(ys ** 2)), dtype=torch.float32)
    with torch.no_grad():
        l1 = float(e.loss_fn(e.init_params, w, s, q))
        f = e.fwd(e.init_params)
        l2 = float(((f[:, torch.as_tensor(cells)] - torch.as_tensor(ys, dtype=torch.float32)) ** 2).mean(1).sum())
    good = abs(l1 - l2) < 1e-6 * abs(l2)
    print(f"  {'OK  ' if good else 'FAIL'} {meth} dense loss {l1:.7f} == per-row MSE {l2:.7f}")
    ok &= good
# nrmse_by_target relation and group NRMSE
w_all = C.group_weights(prob, "all"); f = prob.truth_tgt
pred = f + np.random.default_rng(0).standard_normal(len(f)) * 0.3
den = float(np.sqrt(w_all @ (f - w_all @ f) ** 2))
bt = [np.sqrt(((pred - f)[prob.tgt_protocol == p] ** 2).mean()) / den for p in C.TARGETS]
good = abs(C.nrmse(pred, prob) - np.sqrt(np.mean(np.square(bt)))) < 1e-12
print(f"  {'OK  ' if good else 'FAIL'} NRMSE(all) == RMS of the 7 per-target values")
ok &= good
print("ALL_OK" if ok else "FAILED")
