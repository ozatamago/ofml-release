"""Neural baselines of the Section 6.2 redo (p2 design: every leaf has its own external input), 2026-11-28.

The nets, their initialisation, the trainer and the loss are those of p1_models (seed-only ensembles, full-batch
Adam with L2 weight decay, cold refit from the same initialisation, dense form of the row loss); only the inputs
change.  Protocol p is evaluated at its D_p design points (p2_common.Design); leaf k of the term (left to right)
receives x = WX[points[:, k]].

Evaluation (exact): the value of a node depends only on its subterm and on the inputs of the leaves of that
subterm.  A node is therefore identified by the key (subterm, ids of its leaves' input columns) and evaluated once
on its rows; nodes with the same key in several protocols (for example A(x) on the 64 grid points in every serial
protocol) are evaluated once.  Nodes are visited in the order of p1_models.Structure.build (protocols in order,
post-order within a term), grouped by depth.  On the "diag" design (every leaf of a design point receives the same
grid index) the keys are the distinct subterms of p1_models, in the same order, so every tensor operation is that
of p1_models and the trajectories are equal bit for bit (tests/check_p2_diag.py).

Inputs of the four compared ensembles (REPORTS/artifacts/exp62_redo_2026-11-20/DESIGN_DECISIONS.md, items 6, 7):
* OFML-Ens (``ofml``) and SharedCell-DAG-Ens (``sharedcell``): the input of every leaf node is the shared input
  embedding Linear(1 -> d) of that leaf's x.
* DAGNN-Cat-Ens (``dagnn_cat``; also ``dagnn``): one input node per leaf, h0 = W_in x with W_in shared by all
  input nodes.  Leaves whose input column is the same share one input node; this is exact, because the states of
  an input node depend only on its x.
* Shared-Ens (``shared``): one MLP on [x_1, x_2, x_3, u_1, u_2, u_3, #A, #B, #C1, #C2, #M]: the leaf inputs of the
  term from left to right in 3 slots (0 when the protocol has fewer leaves), u_k = 1 when slot k is used and 0
  otherwise, and the use counts of the types (as p1_models).
"""
from __future__ import annotations

import dataclasses
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import p1_models as PM  # noqa: E402  (puts ofplang/ofml/src and gpn_graph on sys.path)
import p2_common as C  # noqa: E402
from ofml.models.ofml.operation_models import _OperationMLP  # noqa: E402

METHODS, METHOD_LABEL, NetConfig = PM.METHODS, PM.METHOD_LABEL, PM.NetConfig
NODE_TYPES, ARITY, DAGNN_VOCAB = PM.NODE_TYPES, PM.ARITY, PM.DAGNN_VOCAB
N_SLOTS = 3
_lin, _mlp, _gru = PM._lin, PM._mlp, PM._gru


# --------------------------------------------------------------------------- structure on a design
@dataclasses.dataclass(frozen=True)
class DesignStructure:
    cols: tuple             # distinct leaf-input columns (int arrays of grid indices), column id = position
    levels: tuple           # level 1..max: tuple of node keys (subterm, leaf column ids)
    children: dict          # node key -> tuple of child node keys
    leaf_col: dict          # leaf node key -> column id
    rows: dict              # node key / ("in", c) / ("R", p) -> number of rows
    roots: tuple            # protocol p -> node key of its term
    n_cand: int             # sum_p D_p (candidate cells, protocol-major, design order)
    dag_levels: tuple       # DAGNN node levels: input nodes, subterm levels, R nodes
    parents: dict           # DAGNN node -> tuple of parent nodes
    shared_feat: np.ndarray  # (n_cand, 11) Shared-Ens features, float32

    @staticmethod
    def build(design: C.Design) -> "DesignStructure":
        cols, colid = [], {}

        def cid(a: np.ndarray) -> int:
            a = np.ascontiguousarray(a, dtype=np.int64)
            k = (a.shape[0], a.tobytes())
            if k not in colid:
                colid[k] = len(cols)
                cols.append(a)
            return colid[k]

        seen: dict = {}
        children: dict = {}
        leaf_col: dict = {}
        rows: dict = {}

        def visit(u, it, D: int):
            if len(u) == 1:
                c = next(it)
                key = (u, (c,))
                leaf_col[key] = c
                kids = ()
            else:
                kids = tuple(visit(ch, it, D) for ch in u[1:])
                key = (u, tuple(c for k in kids for c in k[1]))
            children.setdefault(key, kids)
            rows.setdefault(key, D)
            seen.setdefault(key, PM.depth(u))
            return key

        roots, feats = [], []
        for p, term in enumerate(C.PROTOCOL_TERMS):
            u = PM.parse_term(term)
            pts = design.points[p]
            D, L = pts.shape
            assert L == C.n_leaves_of(term) <= N_SLOTS, (term, pts.shape)
            ids = [cid(pts[:, k]) for k in range(L)]
            it = iter(ids)
            roots.append(visit(u, it, D))
            assert next(it, None) is None
            f = np.zeros((D, 2 * N_SLOTS + len(NODE_TYPES)), dtype=np.float32)
            f[:, :L] = C.WX[pts]
            f[:, N_SLOTS:N_SLOTS + L] = 1.0
            cnt = PM.type_counts(u)
            f[:, 2 * N_SLOTS:] = [cnt[t] for t in NODE_TYPES]
            feats.append(f)
        Dmax = max(seen.values())
        levels = tuple(tuple(k for k in seen if seen[k] == lv) for lv in range(1, Dmax + 1))
        for k, kids in children.items():
            assert ARITY[k[0][0]] == len(kids)
        in_nodes = [("in", c) for c in range(len(cols))]
        r_nodes = [("R", p) for p in range(len(roots))]
        for n in in_nodes:
            rows[n] = len(cols[n[1]])
        for n in r_nodes:
            rows[n] = rows[roots[n[1]]]
        parents = {n: () for n in in_nodes}
        for k in seen:
            parents[k] = (("in", leaf_col[k]),) if not children[k] else children[k]
        for n in r_nodes:
            parents[n] = (roots[n[1]],)
        dag_levels = (tuple(in_nodes),) + levels + (tuple(r_nodes),)
        n_cand = int(sum(len(x) for x in design.points))
        assert n_cand == design.n_candidates
        return DesignStructure(tuple(cols), levels, children, leaf_col, rows, tuple(roots), n_cand, dag_levels,
                               parents, np.concatenate(feats, 0))


def _split_rows(out, keys, S: DesignStructure, vals: dict) -> None:
    o = 0
    for k in keys:
        n = S.rows[k]
        vals[k] = out[:, o:o + n]
        o += n


# --------------------------------------------------------------------------- member-batched forwards
# x: list over the distinct columns of [M, D_c, 1] tensors; output [M, n_cand] on the standardised scale.
def f_ofml(p, xs, cfg: NetConfig, S: DesignStructure):
    s0 = [_lin(p, "embed", x) for x in xs]
    vals: dict = {}
    for lev in S.levels:
        for t in NODE_TYPES:
            us = [u for u in lev if u[0][0] == t]
            if not us:
                continue
            if ARITY[t] == 0:
                inp = torch.cat([s0[S.leaf_col[u]] for u in us], 1)
            else:
                inp = torch.cat([torch.cat([vals[c] for c in S.children[u]], -1) for u in us], 1)
            _split_rows(_mlp(p, f"ops.{t}", inp, cfg.n_hidden), us, S, vals)
    z = torch.cat([vals[r] for r in S.roots], 1)
    return _mlp(p, "obs", z, cfg.n_hidden)[..., 0]


def f_sharedcell(p, xs, cfg: NetConfig, S: DesignStructure):
    M = xs[0].shape[0]
    s0 = [_lin(p, "embed", x) for x in xs]
    E = p["type_emb.weight"]                                   # [M, 5, k]
    vals: dict = {}
    for lev in S.levels:
        rows = []
        for u in lev:
            t = u[0][0]
            ins = [s0[S.leaf_col[u]]] if ARITY[t] == 0 else [vals[c] for c in S.children[u]]
            if len(ins) == 1:
                ins.append(torch.zeros_like(ins[0]))
            e = E[:, NODE_TYPES.index(t)][:, None, :].expand(M, S.rows[u], E.shape[-1])
            rows.append(torch.cat(ins + [e], -1))
        _split_rows(_mlp(p, "cell", torch.cat(rows, 1), cfg.n_hidden), lev, S, vals)
    z = torch.cat([vals[r] for r in S.roots], 1)
    return _mlp(p, "obs", z, cfg.n_hidden)[..., 0]


def _vocab(u) -> int:
    return DAGNN_VOCAB.index("R" if u[0] == "R" else u[0][0])


def f_dagnn(p, xs, cfg: NetConfig, aggregate: str, S: DesignStructure):
    M = xs[0].shape[0]
    L = PM.dagnn_dims(cfg)[0]
    E = p["emb.weight"]                                        # [M, 6, d]
    d = E.shape[-1]
    h_prev = {}
    for u in S.dag_levels[0]:
        h_prev[u] = _lin(p, "inp", xs[u[1]])
    for lev in S.dag_levels[1:]:
        for u in lev:
            h_prev[u] = E[:, _vocab(u)][:, None, :].expand(M, S.rows[u], d)
    R_nodes = S.dag_levels[-1]
    per_layer = [torch.cat([h_prev[u] for u in R_nodes], 1)]
    for l in range(L):
        h_cur: dict = {}
        for lev in S.dag_levels:
            pars = [S.parents[u] for u in lev]
            if aggregate == "concat":
                if not pars[0]:
                    m = xs[0].new_zeros(M, sum(S.rows[u] for u in lev), d)
                else:
                    rows = []
                    for ps in pars:
                        hs = [h_cur[q] for q in ps]
                        if len(hs) == 1:
                            hs.append(torch.zeros_like(hs[0]))
                        rows.append(torch.cat(hs, -1))
                    m = _lin(p, f"msg.{l}", torch.cat(rows, 1))
            else:
                ms = []
                w1, w2 = p["att_w1"][:, l], p["att_w2"][:, l]         # [M, d]
                for u, ps in zip(lev, pars):
                    if not ps:
                        ms.append(xs[0].new_zeros(M, S.rows[u], d))
                    elif len(ps) == 1:
                        ms.append(h_cur[ps[0]])
                    else:
                        hu = torch.stack([h_cur[q] for q in ps], 2)                      # [M,N,P,d]
                        logits = torch.einsum("mgd,md->mg", h_prev[u], w1)[..., None] \
                            + torch.einsum("mgpd,md->mgp", hu, w2)
                        a = torch.softmax(logits, dim=2)
                        ms.append((a[..., None] * hu).sum(2))
                m = torch.cat(ms, 1)
            hp = torch.cat([h_prev[u] for u in lev], 1)
            _split_rows(_gru(p, l, hp, m), lev, S, h_cur)
        per_layer.append(torch.cat([h_cur[u] for u in R_nodes], 1))
        h_prev = h_cur
    z = torch.cat(per_layer, -1)
    return _lin(p, "read2", torch.relu(_lin(p, "read1", z)))[..., 0]


def f_shared(p, feat, cfg: NetConfig):
    """feat: [M, n_cand, 11] (constant)."""
    return _mlp(p, "mlp", feat, cfg.n_hidden)[..., 0]


class SharedNet2(torch.nn.Module):
    def __init__(self, cfg: NetConfig):
        super().__init__()
        self.mlp = _OperationMLP(2 * N_SLOTS + len(NODE_TYPES), 1, cfg.width, 0.0, cfg.n_hidden)


def build_net(method: str, cfg: NetConfig) -> torch.nn.Module:
    """The p1_models nets (same parameters and initialisation); Shared-Ens takes the 11 features above."""
    return SharedNet2(cfg) if method == "shared" else PM.build_net(method, cfg)


def n_params(method: str, cfg: NetConfig) -> int:
    return int(sum(p.numel() for p in build_net(method, cfg).parameters()))


# --------------------------------------------------------------------------- ensemble
class P2Ensemble:
    """Seed-only ensemble on a design (p1_models.FastEnsemble with the p2 forwards); ``fit`` = cold refit."""

    N_WARMUP = 3

    def __init__(self, method: str, cfg: NetConfig, design: C.Design, seed_base: int, device="cpu",
                 y_mean: float = 0.0, y_std: float = 1.0, compile: bool = False, cuda_graph: bool = True,
                 S: DesignStructure | None = None):
        from torch.func import stack_module_state
        self.method, self.cfg, self.seed_base = method, cfg, int(seed_base)
        self.design = design
        self.S = DesignStructure.build(design) if S is None else S
        self.device = torch.device(device)
        self.cuda_graph = cuda_graph
        self.y_mean, self.y_std = float(y_mean), float(y_std)
        nets = []
        for m in range(cfg.n_members):
            torch.manual_seed(self.seed_base + m)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(self.seed_base + m)
            nets.append(build_net(method, cfg).to(self.device).eval())
        p0, _ = stack_module_state(nets)
        self.init_params = {k: v.detach().clone() for k, v in p0.items()}
        M = cfg.n_members
        S_ = self.S
        if method == "shared":
            feat = torch.as_tensor(S_.shared_feat, dtype=torch.float32, device=self.device)
            feat = feat[None].expand(M, -1, -1).contiguous()
            self.fwd = lambda prm: f_shared(prm, feat, cfg)
        else:
            xs = [torch.as_tensor(C.WX[c], dtype=torch.float32, device=self.device)[:, None][None]
                  .expand(M, -1, -1).contiguous() for c in S_.cols]
            if method == "ofml":
                self.fwd = lambda prm: f_ofml(prm, xs, cfg, S_)
            elif method == "sharedcell":
                self.fwd = lambda prm: f_sharedcell(prm, xs, cfg, S_)
            elif method in ("dagnn", "dagnn_cat"):
                agg = "attention" if method == "dagnn" else "concat"
                self.fwd = lambda prm: f_dagnn(prm, xs, cfg, agg, S_)
            else:
                raise ValueError(method)

        def loss_fn(params, w, s, q):
            f = self.fwd(params).reshape(M, -1)                         # [M, n_cand]
            return (w * f * f - 2.0 * s * f).sum() + q * M              # sum of the member MSEs
        self.loss_fn = torch.compile(loss_fn, dynamic=False) if compile else loss_fn
        self.params = None

    def fit(self, cells, y) -> "P2Ensemble":
        """Same as p1_models.FastEnsemble.fit with n_cand candidate cells."""
        cfg, dev = self.cfg, self.device
        n = len(cells)
        NC = self.S.n_cand
        ys_ = (np.asarray(y, float) - self.y_mean) / self.y_std
        cells = np.asarray(cells, dtype=np.int64)
        w = np.bincount(cells, minlength=NC) / n
        s_ = np.bincount(cells, weights=ys_, minlength=NC) / n
        assert len(w) == NC
        wt = torch.as_tensor(w, dtype=torch.float32, device=dev)
        st = torch.as_tensor(s_, dtype=torch.float32, device=dev)
        qt = torch.tensor(float(np.mean(ys_ ** 2)), dtype=torch.float32, device=dev)
        params = {k: v.clone().requires_grad_(True) for k, v in self.init_params.items()}
        use_graph = self.cuda_graph and dev.type == "cuda" and cfg.steps > self.N_WARMUP
        opt = torch.optim.Adam(list(params.values()), lr=cfg.lr, weight_decay=cfg.wd, capturable=use_graph)

        def step():
            self.loss_fn(params, wt, st, qt).backward()
            opt.step()
        if not use_graph:
            for _ in range(cfg.steps):
                opt.zero_grad(set_to_none=True)
                step()
        else:
            side = torch.cuda.Stream(device=dev)
            side.wait_stream(torch.cuda.current_stream(dev))
            with torch.cuda.stream(side):
                for _ in range(self.N_WARMUP):
                    opt.zero_grad(set_to_none=True)
                    step()
            torch.cuda.current_stream(dev).wait_stream(side)
            graph = torch.cuda.CUDAGraph()
            opt.zero_grad(set_to_none=True)
            with torch.cuda.graph(graph):
                step()
            for _ in range(cfg.steps - self.N_WARMUP):
                graph.replay()
            torch.cuda.synchronize(dev)
            del graph
        self.params = {k: v.detach() for k, v in params.items()}
        return self

    def member_table(self) -> np.ndarray:
        """[M, n_cand] member predictions at every candidate cell on the ORIGINAL scale (float64)."""
        with torch.no_grad():
            tab = self.fwd(self.params)
        return tab.double().cpu().numpy() * self.y_std + self.y_mean

    def member_targets(self) -> np.ndarray:
        """[M, n_tgt_cells] member predictions at the target candidates (candidate order of p2_common)."""
        return self.member_table()[:, self.design.tgt_flat_cells()]
