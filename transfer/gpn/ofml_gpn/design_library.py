"""ofml_gpn.design_library -- library graphs whose nodes hold their outputs on node-specific point sets
(ofml_gpn, 2026-11-20; stage 1 of REPORTS/artifacts/exp62_redo_2026-11-20/BRIEF_STAGE12.md).  Numpy-only.

In ``graph_library`` every node output is a length-G vector on the common grid (all leaves receive the same x).
Here every leaf of a protocol term receives its OWN grid index.  A protocol p with L_p leaves has D_p design
points, each a tuple (i_1, ..., i_{L_p}) of grid indices (leaves in left-to-right order of the term).

* Point set of a node: a node is a sub-term (equal sub-terms are ONE node, as in ``term_library``); a POINT of
  the node is the tuple of grid indices of the leaves of that sub-term.  The point set of a non-layer-1 node is
  the union, over every occurrence of the sub-term in every protocol and over every design point of that
  protocol, of the restriction of the design point to the occurrence's leaves; it is sorted lexicographically.
  A layer-1 node always holds all G grid points (0..G-1), so its Cholesky factor does not depend on the
  particle (as in ``graph_backends``).
* Parent index map: for node i, parent d and point tau of i, ``parent_index[i][d][k]`` = position, in the
  parent's point list, of the restriction of tau to the leaves of argument d.
* Protocol design positions: ``protocol_points[p][k]`` = position of design point k of protocol p in the point
  list of p's penultimate node.  Candidate cells: protocol-major, flat index ``cand_offset[p] + k``.
* GP of a type: ONE function drawn jointly at all inputs of all its nodes; the inputs of node i at its points
  are the parent outputs gathered by the parent index maps.  Evaluation blocks, Cholesky order and the
  RNG order are those of ``graph_library`` (``GraphLibrary.schedule``); only the block widths change from
  ``n_nodes_b * G`` to the number of points of the block's nodes.
* Latent layout: whitened blocks in TYPE order; block t has width = sum of the point counts of t's nodes and is
  ordered by t's Cholesky order (node slot-major, point minor).  Node-output layout (``node_offset``): node
  order, point minor (flat vector of width ``n_node_points``).

With the DIAGONAL design (every leaf of every design point receives the same index g, D_p = G, design point k
= (k, ..., k)) every point set is ((g, ..., g) for g in 0..G-1), every map is the identity and every width,
order and RNG draw equals the ``graph_library`` one, so ``draw_design_teacher`` reproduces
``graph_library.draw_graph_teacher`` bit for bit (checked by ``gates/gate_p2_diag.py``).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from typing import Any

import numpy as np

from .graph_library import EvalBlock, GraphLibrary, rbf_kernel_nd, stable_cholesky
from .term_library import TermLibrary, parse_term, term_str


def n_leaves(t) -> int:
    _name, args = t
    return 1 if not args else sum(n_leaves(a) for a in args)


@dataclass(frozen=True, eq=False)
class DesignGraphLibrary(GraphLibrary):
    """``GraphLibrary`` plus per-node point sets (module docstring).  ``latent_dim``, ``block_bounds`` and
    ``n_candidates`` count POINTS (their argument G must equal ``self.G``); ``eval_key`` also contains the
    parent index maps of the prefix nodes (equal keys <=> equal prefix kernel matrices in every particle)."""

    G: int = 64
    node_points: tuple = ()        # per node: tuple of point tuples (sorted)
    parent_index: tuple = ()       # per node: per parent d: tuple of positions in the parent's point list
    protocol_design: tuple = ()    # per protocol: tuple of design-point tuples (leaf grid indices)
    protocol_points: tuple = ()    # per protocol: positions of the design points in the penultimate node's list

    # ------------------------------------------------------------------ sizes and offsets
    @cached_property
    def node_n(self) -> tuple[int, ...]:
        return tuple(len(p) for p in self.node_points)

    @cached_property
    def node_offset(self) -> tuple[int, ...]:
        """Start of node i in the flat node-output vector (node order, point minor)."""
        return tuple(int(v) for v in np.concatenate([[0], np.cumsum(self.node_n)[:-1]]))

    @property
    def n_node_points(self) -> int:
        return int(sum(self.node_n))

    @cached_property
    def type_offset_of_node(self) -> tuple[int, ...]:
        """Start of node i inside its type's whitened block / full Cholesky factor (Cholesky order)."""
        out = [0] * self.n_nodes
        for order in self.type_chol_order:
            s = 0
            for i in order:
                out[i] = s
                s += self.node_n[i]
        return tuple(out)

    def type_width(self, t: int) -> int:
        return int(sum(self.node_n[i] for i in self.type_nodes[t]))

    def block_offset_pts(self, e: EvalBlock) -> int:
        """Number of points of the type's nodes before block e (Cholesky order)."""
        return int(sum(self.node_n[i] for i in e.prefix[:len(e.prefix) - len(e.nodes)]))

    def block_width_pts(self, e: EvalBlock) -> int:
        return int(sum(self.node_n[i] for i in e.nodes))

    def prefix_width_pts(self, e: EvalBlock) -> int:
        return int(sum(self.node_n[i] for i in e.prefix))

    @cached_property
    def cand_counts(self) -> tuple[int, ...]:
        return tuple(len(d) for d in self.protocol_design)

    @cached_property
    def cand_offset(self) -> tuple[int, ...]:
        return tuple(int(v) for v in np.concatenate([[0], np.cumsum(self.cand_counts)[:-1]]))

    @cached_property
    def cand_flat_index(self) -> np.ndarray:
        """(n_candidates,) flat node-output index of every candidate cell (protocol-major)."""
        out = []
        for p, node in enumerate(self.protocols):
            out.append(self.node_offset[node] + np.asarray(self.protocol_points[p], dtype=np.int64))
        return np.concatenate(out).astype(np.int32)

    @cached_property
    def cand_protocol(self) -> np.ndarray:
        return np.concatenate([np.full(n, p, dtype=np.int32) for p, n in enumerate(self.cand_counts)])

    @cached_property
    def cand_type_row(self) -> np.ndarray:
        """(n_candidates,) row of every candidate in the FULL Cholesky factor of its penultimate node's type."""
        out = []
        for p, node in enumerate(self.protocols):
            out.append(self.type_offset_of_node[node] + np.asarray(self.protocol_points[p], dtype=np.int64))
        return np.concatenate(out).astype(np.int32)

    # ------------------------------------------------------------------ GraphLibrary overrides (point counts)
    def _check_g(self, G: int) -> None:
        if int(G) != self.G:
            raise ValueError(f"{self.name}: grid size {G} != design grid {self.G}")

    def n_candidates(self, G: int) -> int:
        self._check_g(G)
        return int(sum(self.cand_counts))

    def latent_dim(self, G: int) -> int:
        self._check_g(G)
        return self.n_node_points

    def block_bounds(self, G: int) -> tuple[tuple[int, int], ...]:
        self._check_g(G)
        bounds, start = [], 0
        for t in range(self.n_types):
            end = start + self.type_width(t)
            bounds.append((start, end))
            start = end
        return tuple(bounds)

    def eval_key(self, e: EvalBlock) -> tuple:
        ty = self.types[e.type_idx]
        return (ty.arity, ty.lengthscale, ty.amplitude, tuple(self.nodes[i].parents for i in e.prefix),
                tuple(self.parent_index[i] for i in e.prefix))

    # ------------------------------------------------------------------ inputs of a set of nodes (numpy)
    def is_identity_map(self, i: int, d: int) -> bool:
        q = self.nodes[i].parents[d]
        m = self.parent_index[i][d]
        return len(m) == self.node_n[q] and all(int(v) == k for k, v in enumerate(m))


def build_design_library(tlib: TermLibrary, designs: list, G: int) -> DesignGraphLibrary:
    """``designs[p]``: (D_p, L_p) integer array of grid indices (protocol p's design points, L_p = leaves of its
    term).  Returns the DesignGraphLibrary of ``tlib.library`` with the point sets of the module docstring."""
    lib = tlib.library
    if len(designs) != lib.n_protocols:
        raise ValueError("one design per protocol")
    node_of = {s: i for i, s in enumerate(tlib.node_terms)}
    pts: list[set] = [set() for _ in lib.nodes]

    def walk(t, d: np.ndarray):
        i = node_of[term_str(t)]
        pts[i].update(tuple(int(v) for v in row) for row in d)
        off = 0
        for a in t[1]:
            k = n_leaves(a)
            walk(a, d[:, off:off + k])
            off += k

    parsed = [parse_term(s) for s in tlib.protocol_terms]
    for p, (t, d) in enumerate(zip(parsed, designs)):
        d = np.asarray(d, dtype=np.int64)
        if d.ndim != 2 or d.shape[1] != n_leaves(t):
            raise ValueError(f"design of {tlib.protocol_terms[p]} must have {n_leaves(t)} columns, got {d.shape}")
        if d.min() < 0 or d.max() >= G:
            raise ValueError(f"design of {tlib.protocol_terms[p]} outside 0..{G - 1}")
        if len({tuple(r) for r in d}) != len(d):
            raise ValueError(f"design of {tlib.protocol_terms[p]} has duplicate points")
        walk(t, d)
    node_points = []
    for i, nd in enumerate(lib.nodes):
        if not nd.parents:
            node_points.append(tuple((g,) for g in range(G)))  # layer-1: all grid points
        else:
            node_points.append(tuple(sorted(pts[i])))
    pos = [{tau: k for k, tau in enumerate(node_points[i])} for i in range(lib.n_nodes)]
    # leaf slices of every parent: argument d covers leaves [start_d, start_d + n_leaves(arg d))
    terms = [parse_term(s) for s in tlib.node_terms]
    parent_index = []
    for i, nd in enumerate(lib.nodes):
        maps = []
        off = 0
        for d, q in enumerate(nd.parents):
            k = n_leaves(terms[q])
            maps.append(tuple(pos[q][tau[off:off + k]] for tau in node_points[i]))
            off += k
        parent_index.append(tuple(maps))
    protocol_design = tuple(tuple(tuple(int(v) for v in row) for row in np.asarray(d)) for d in designs)
    protocol_points = tuple(tuple(pos[node][tau] for tau in protocol_design[p])
                            for p, node in enumerate(lib.protocols))
    dlib = DesignGraphLibrary(lib.name + "+design", lib.types, lib.nodes, lib.protocols,
                              terminal_lengthscale=lib.terminal_lengthscale,
                              terminal_amplitude=lib.terminal_amplitude, stage_policy=lib.stage_policy,
                              G=int(G), node_points=tuple(node_points), parent_index=tuple(parent_index),
                              protocol_design=protocol_design, protocol_points=protocol_points)
    dlib.validate()
    assert dlib.schedule == lib.schedule  # the schedule depends on the node graph only
    return dlib


# ---------------------------------------------------------------------------
# teacher (numpy)
# ---------------------------------------------------------------------------
def design_nodes_inputs(dlib: DesignGraphLibrary, node_ids, node_out: dict[int, np.ndarray],
                        warped_x: np.ndarray) -> np.ndarray:
    """Kernel inputs of the given nodes of ONE type at their points, stacked in the given order."""
    rows = []
    wx = np.asarray(warped_x, dtype=np.float64)
    for i in node_ids:
        parents = dlib.nodes[i].parents
        if not parents:
            rows.append(wx[np.asarray([tau[0] for tau in dlib.node_points[i]])][:, None])
        else:
            rows.append(np.stack([node_out[q][np.asarray(dlib.parent_index[i][d], dtype=np.int64)]
                                  for d, q in enumerate(parents)], axis=1))
    return np.concatenate(rows, axis=0)


def draw_design_teacher(dlib: DesignGraphLibrary, warped_x: np.ndarray, kernel_jitter: float, teacher_seed: int,
                        noise_seed: int, noise_std: float, *, return_details: bool = False):
    """``graph_library.draw_graph_teacher`` with node-specific point sets (same RNG order: per evaluation block
    in schedule order ``xi_b = rng.normal(size=width_b)``, ``f_b = L_prefix[b rows] xi_{<=b}``; then the terminal
    R jointly at the penultimate outputs of every candidate cell, protocol-major).  Returns ``(truth, noise)``
    (each (n_candidates,)) or, with ``return_details``, a third dict (``node_out``, ``joint_penultimate``,
    ``latent`` (the whitened latent in the backend layout), ``jitter_blocks``)."""
    rng = np.random.default_rng(teacher_seed)
    node_out: dict[int, np.ndarray] = {}
    chol_cache: dict[Any, np.ndarray] = {}
    xi_of_type: dict[int, list[np.ndarray]] = {t: [] for t in range(dlib.n_types)}
    jit_of_type: dict[int, float] = {}
    jit_blocks: list[float] = []
    for e in dlib.schedule:
        t = e.type_idx
        ty = dlib.types[t]
        z = design_nodes_inputs(dlib, e.prefix, node_out, warped_x)
        key = (z.tobytes(), z.shape, ty.lengthscale, ty.amplitude)
        chol = chol_cache.get(key)
        if chol is None:
            chol, jit = stable_cholesky(rbf_kernel_nd(z, ty.amplitude, ty.lengthscale),
                                        max(kernel_jitter, jit_of_type.get(t, kernel_jitter)))
            jit_of_type[t] = jit
            chol_cache[key] = chol
        jit_blocks.append(jit_of_type.get(t, kernel_jitter))
        xi_b = rng.normal(size=dlib.block_width_pts(e))
        xi_of_type[t].append(xi_b)
        if e.single:
            f_t = chol @ xi_b
        else:
            f_t = chol[dlib.block_offset_pts(e):, :] @ np.concatenate(xi_of_type[t])
        s = 0
        for i in e.nodes:
            node_out[i] = f_t[s:s + dlib.node_n[i]]
            s += dlib.node_n[i]
    joint = np.concatenate([node_out[node][np.asarray(dlib.protocol_points[p], dtype=np.int64)]
                            for p, node in enumerate(dlib.protocols)])
    k_r = rbf_kernel_nd(joint, dlib.terminal_amplitude, dlib.terminal_lengthscale)
    l_r, _ = stable_cholesky(k_r, kernel_jitter)
    n_c = dlib.n_candidates(dlib.G)
    truth = l_r @ rng.normal(size=n_c)
    noise = np.random.default_rng(noise_seed).normal(scale=noise_std, size=n_c)
    if return_details:
        latent = np.concatenate([np.concatenate(xi_of_type[t]) for t in range(dlib.n_types)])
        return truth, noise, {"node_out": node_out, "joint_penultimate": joint, "latent": latent,
                              "jitter_blocks": jit_blocks}
    return truth, noise
