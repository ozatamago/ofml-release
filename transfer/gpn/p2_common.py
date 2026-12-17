"""Section 6.2 redo (2026-11-20), benchmark with independent leaf inputs: data and metrics shared by every method.

Brief: REPORTS/artifacts/exp62_redo_2026-11-20/BRIEF_STAGE12.md; decisions: .../DESIGN_DECISIONS.md.
numpy only at import time (``make_problem`` / ``design_library`` import ofml_gpn, which is numpy-only too).
p1_common.py is not changed; its constants (grid, kernels, noise, seeds, protocol terms, source / target split)
are reused.

* Leaf inputs: every leaf of a protocol term receives its own index on the 64-point grid WX = linspace(0, 4, 64).
* Design (``make_design``):
  - "p2" (the new benchmark): the 12 serial protocols (1 leaf) have the 64 grid points as design points; the
    merge sources M(A,B), M(B,A) (2 leaves) have 8 design points each = a 2-dimensional Latin hypercube on the
    levels SOURCE_GRID (4, 12, ..., 59; each level once per coordinate), and each merge target (3 leaves) has
    128 design points = a 3-dimensional Latin hypercube on the 64 grid indices (each index twice per
    coordinate).  Each Latin hypercube is the one with the largest minimum pairwise distance (index units)
    among N_LHS_CAND = 1000 random ones drawn from ONE default_rng(DESIGN_SEED) in the order M(A,B) source,
    M(B,A) source, M(M(A,B),A), M(M(B,A),B), M(A,M(A,B)); the points of a design are sorted lexicographically.
    Candidates: 4 x 64 + 3 x 128 = 640 target cells.
  - "diag" (check only): every leaf receives the same index, design point k = (k, ..., k), k = 0..63 for every
    protocol = the p1 benchmark (p1_common), 448 target cells.
* Measured source points: serial sources at SOURCE_GRID (design positions 4, 12, ..., 59); merge sources at their
  8 design points ("p2") or at (g, g) for g in SOURCE_GRID ("diag").  80 rows, point-major (k-th point of
  every source in protocol order, k = 0..7), one noisy observation each (rng seed + 2), as p1_common.
* True functions: ofml_gpn.design_library.draw_design_teacher (same GP, same block order and RNG order as
  p1_common; teacher seed MAIN_BASE + 1000 rep or TUNE_BASE + 1000 u).
* Target noise: table (target candidate c, visit k) = NOISE_SD * default_rng(seed + 3).standard_normal(
  (n_target_candidates, T_ADAPT + 1)), target candidates in candidate order (target-major, design order).  For
  "diag" this is p1_common's (7, 64, 201) table reshaped to (448, 201), bit for bit.
* Metrics: NRMSE of a group of target protocols with lambda_p = uniform on the design points of p:
  RMSE(g) = (|P|^-1 sum_p mean_x (g - f_p)^2)^(1/2), normalised by RMSE of the constant group mean
  |P|^-1 sum_p mean_x f_p.  Groups: "all" (7 targets), "serial" (4), "merge" (3).  IVR: p1_common.ivr_scores on
  the covariance over ALL target candidates (equal weights).
* Design file: ``save_design`` writes JSON (protocol terms, roles, design points, measured positions); its md5
  identifies the design (``Problem.design_md5``).

usage: python p2_common.py design OUT.json [p2|diag]      write a design file and print its md5
       python p2_common.py dump DESIGN.json OUT_DIR       write rep_XX.npz / tune_XX.npz problems
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
os.environ.setdefault("OFML_GPN_ALLOW_ANY_GRID", "1")
import p1_common as P1  # noqa: E402

G, WX, NOISE_SD, JIT, T_ADAPT = P1.G, P1.WX, P1.NOISE_SD, P1.JIT, P1.T_ADAPT
SOURCE_GRID = P1.SOURCE_GRID
PROTOCOL_TERMS, SOURCES, TARGETS = P1.PROTOCOL_TERMS, P1.SOURCES, P1.TARGETS
N_PROTOCOLS = P1.N_PROTOCOLS
N_REPS, N_TUNE = P1.N_REPS, P1.N_TUNE
teacher_seed = P1.teacher_seed
DESIGN_SEED = 20261120
N_LHS_CAND = 1000
N_MERGE_TARGET = 128
GROUPS = {"all": TARGETS, "serial": tuple(p for p in TARGETS if PROTOCOL_TERMS[p].count("M") == 0),
          "merge": tuple(p for p in TARGETS if PROTOCOL_TERMS[p].count("M") > 0)}
assert GROUPS["serial"] == (10, 11, 12, 13) and GROUPS["merge"] == (14, 15, 16)


def n_leaves_of(term: str) -> int:
    return sum(term.count(x) for x in ("A", "B"))


def lhs_on_levels(levels, n, d, rng, n_cand=N_LHS_CAND):
    """Latin hypercube on a finite set of levels (each level n / len(levels) times per coordinate); the
    candidate with the largest minimum pairwise distance (index units) among n_cand random ones (candidates
    with a repeated point are skipped).  Same procedure as merge_distance_sim.lhs_on_levels."""
    levels = np.asarray(levels, dtype=np.int64)
    reps = n // len(levels)
    assert reps * len(levels) == n
    best, best_d = None, -1.0
    for _ in range(n_cand):
        pts = np.stack([rng.permutation(np.repeat(levels, reps)) for _ in range(d)], axis=1)
        if len({tuple(p) for p in pts}) < n:
            continue
        D = np.sqrt(((pts[:, None, :] - pts[None, :, :]) ** 2).sum(-1).astype(float))
        np.fill_diagonal(D, np.inf)
        if D.min() > best_d:
            best, best_d = pts, D.min()
    return best, float(best_d)


def _sorted_points(a: np.ndarray) -> np.ndarray:
    return a[np.lexsort(a.T[::-1])]


def make_design(kind: str = "p2") -> dict:
    """Design dict: ``kind``, ``protocols`` (term, role, points (D_p, L_p) list, measured positions for sources),
    ``info`` (generation parameters, minimum distances)."""
    protos = []
    info: dict = {"kind": kind, "G": G, "source_grid": list(SOURCE_GRID)}
    if kind == "diag":
        for p, term in enumerate(PROTOCOL_TERMS):
            L = n_leaves_of(term)
            pts = np.repeat(np.arange(G)[:, None], L, axis=1)
            protos.append(dict(term=term, role="source" if p in SOURCES else "target", points=pts.tolist(),
                               measured=list(SOURCE_GRID) if p in SOURCES else None))
    elif kind == "p2":
        rng = np.random.default_rng(DESIGN_SEED)
        info.update(design_seed=DESIGN_SEED, n_lhs_candidates=N_LHS_CAND, n_merge_target=N_MERGE_TARGET,
                    min_distance={})
        lhs = {}
        merge_src = [p for p in SOURCES if n_leaves_of(PROTOCOL_TERMS[p]) > 1]
        merge_tgt = [p for p in TARGETS if n_leaves_of(PROTOCOL_TERMS[p]) > 1]
        for p in merge_src:
            pts, dmin = lhs_on_levels(SOURCE_GRID, len(SOURCE_GRID), n_leaves_of(PROTOCOL_TERMS[p]), rng)
            lhs[p] = _sorted_points(pts)
            info["min_distance"][PROTOCOL_TERMS[p]] = dmin
        for p in merge_tgt:
            pts, dmin = lhs_on_levels(np.arange(G), N_MERGE_TARGET, n_leaves_of(PROTOCOL_TERMS[p]), rng)
            lhs[p] = _sorted_points(pts)
            info["min_distance"][PROTOCOL_TERMS[p]] = dmin
        for p, term in enumerate(PROTOCOL_TERMS):
            L = n_leaves_of(term)
            if L == 1:
                pts = np.arange(G)[:, None]
                meas = list(SOURCE_GRID) if p in SOURCES else None
            else:
                pts = lhs[p]
                meas = list(range(len(pts))) if p in SOURCES else None
            protos.append(dict(term=term, role="source" if p in SOURCES else "target",
                               points=np.asarray(pts).tolist(), measured=meas))
    else:
        raise ValueError(f"unknown design kind {kind!r}")
    return dict(kind=kind, protocols=protos, info=info)


def save_design(design: dict, path) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    txt = json.dumps(design, indent=None, separators=(",", ":"), sort_keys=True) + "\n"
    path.write_text(txt)
    return hashlib.md5(txt.encode()).hexdigest()


def file_md5(path) -> str:
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


@dataclass(frozen=True)
class Design:
    kind: str
    md5: str
    points: tuple            # per protocol: (D_p, L_p) int array
    measured: tuple          # per source protocol index: positions (8,), else None
    info: dict

    @property
    def counts(self) -> tuple[int, ...]:
        return tuple(len(p) for p in self.points)

    @property
    def cand_offset(self) -> tuple[int, ...]:
        return tuple(int(v) for v in np.concatenate([[0], np.cumsum(self.counts)[:-1]]))

    @property
    def n_candidates(self) -> int:
        return int(sum(self.counts))

    def tgt_flat_cells(self) -> np.ndarray:
        """Flat candidate cells of the target candidates (target-major, design order)."""
        off = self.cand_offset
        return np.concatenate([off[p] + np.arange(self.counts[p]) for p in TARGETS]).astype(np.int64)

    def tgt_protocol(self) -> np.ndarray:
        return np.concatenate([np.full(self.counts[p], p) for p in TARGETS]).astype(np.int64)

    @property
    def n_tgt_cells(self) -> int:
        return int(sum(self.counts[p] for p in TARGETS))

    def src_cells(self) -> np.ndarray:
        off = self.cand_offset
        n_meas = len(self.measured[SOURCES[0]])
        return np.array([off[p] + self.measured[p][k] for k in range(n_meas) for p in SOURCES], dtype=np.int64)


def design_from_dict(d: dict, md5: str = "") -> Design:
    protos = d["protocols"]
    assert tuple(x["term"] for x in protos) == PROTOCOL_TERMS
    pts = tuple(np.asarray(x["points"], dtype=np.int64).reshape(len(x["points"]), -1) for x in protos)
    meas = tuple(None if x["measured"] is None else tuple(int(v) for v in x["measured"]) for x in protos)
    return Design(d["kind"], md5, pts, meas, d.get("info", {}))


def load_design(path) -> Design:
    return design_from_dict(json.loads(Path(path).read_text()), file_md5(path))


def design_library(design: Design):
    """ofml_gpn DesignGraphLibrary of the benchmark library on this design."""
    from ofml_gpn.design_library import build_design_library
    return build_design_library(P1.library(), list(design.points), G)


@dataclass(frozen=True)
class Problem:
    seed: int
    design_md5: str
    truth: np.ndarray          # (n_candidates,) noise-free f at every candidate cell (protocol-major)
    src_cells: np.ndarray      # (80,) flat candidate cells
    src_y: np.ndarray          # (80,)
    tgt_noise: np.ndarray      # (n_tgt_cells, T_ADAPT + 1): noise of the k-th visit of target candidate c
    tgt_cells: np.ndarray      # (n_tgt_cells,) flat cells of the target candidates
    tgt_protocol: np.ndarray   # (n_tgt_cells,) protocol index of each target candidate

    @property
    def truth_tgt(self) -> np.ndarray:
        return self.truth[self.tgt_cells]


def make_problem(design: Design, rep: int, tune: bool = False, dlib=None) -> Problem:
    from ofml_gpn.design_library import draw_design_teacher
    dlib = design_library(design) if dlib is None else dlib
    seed = teacher_seed(rep, tune)
    truth, _ = draw_design_teacher(dlib, WX, JIT, seed, seed + 1, NOISE_SD)
    rng = np.random.default_rng(seed + 2)
    src_cells = design.src_cells()
    src_y = truth[src_cells] + NOISE_SD * rng.standard_normal(len(src_cells))
    tgt_noise = NOISE_SD * np.random.default_rng(seed + 3).standard_normal((design.n_tgt_cells, T_ADAPT + 1))
    return Problem(seed, design.md5, np.asarray(truth, float), src_cells, src_y, tgt_noise,
                   design.tgt_flat_cells(), design.tgt_protocol())


def observe(prob: Problem, c: int, visits: np.ndarray) -> float:
    """Noisy observation of target candidate c; ``visits`` (n_tgt_cells,) counts earlier visits (incremented)."""
    k = int(visits[c])
    visits[c] += 1
    return float(prob.truth[prob.tgt_cells[c]] + prob.tgt_noise[c, k])


ivr_scores = P1.ivr_scores
choose_ivr = P1.choose_ivr
aulc = P1.aulc


def group_weights(prob: Problem, group: str) -> np.ndarray:
    """Weights (n_tgt_cells,) of lambda_p / |P| for the protocols of the group (0 outside the group)."""
    ps = GROUPS[group]
    w = np.zeros(len(prob.tgt_cells))
    for p in ps:
        m = prob.tgt_protocol == p
        w[m] = 1.0 / (len(ps) * m.sum())
    return w


def nrmse(pred_tgt: np.ndarray, prob: Problem, group: str = "all") -> float:
    w = group_weights(prob, group)
    f = prob.truth_tgt
    fbar = float(w @ f)
    return float(np.sqrt(w @ (pred_tgt - f) ** 2) / np.sqrt(w @ (f - fbar) ** 2))


def nrmse_all_groups(pred_tgt: np.ndarray, prob: Problem) -> dict:
    return {g: nrmse(pred_tgt, prob, g) for g in GROUPS}


def save_problem(prob: Problem, path) -> None:
    np.savez(path, seed=prob.seed, design_md5=prob.design_md5, truth=prob.truth, src_cells=prob.src_cells,
             src_y=prob.src_y, tgt_noise=prob.tgt_noise, tgt_cells=prob.tgt_cells, tgt_protocol=prob.tgt_protocol)


def load_problem(path) -> Problem:
    d = np.load(path)
    return Problem(int(d["seed"]), str(d["design_md5"]), d["truth"], d["src_cells"], d["src_y"], d["tgt_noise"],
                   d["tgt_cells"], d["tgt_protocol"])


def problem_path(root, rep: int, tune: bool = False) -> Path:
    return Path(root) / f"{'tune' if tune else 'rep'}_{int(rep):02d}.npz"


if __name__ == "__main__" and len(sys.argv) >= 3 and sys.argv[1] == "design":
    dz = make_design(sys.argv[3] if len(sys.argv) > 3 else "p2")
    print(json.dumps(dz["info"]))
    print("md5", save_design(dz, sys.argv[2]))
elif __name__ == "__main__" and len(sys.argv) == 4 and sys.argv[1] == "dump":
    des = load_design(sys.argv[2])
    dl = design_library(des)
    out = Path(sys.argv[3])
    out.mkdir(parents=True, exist_ok=True)
    for tune, n in ((False, N_REPS), (True, N_TUNE)):
        for r in range(n):
            save_problem(make_problem(des, r, tune, dl), problem_path(out, r, tune))
    print(f"wrote {N_REPS} production + {N_TUNE} tuning problems ({des.kind}, design md5 {des.md5}) to {out}")
