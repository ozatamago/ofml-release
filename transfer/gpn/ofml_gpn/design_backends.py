"""ofml_gpn.design_backends -- the shared OFML-GPN backend on a ``design_library.DesignGraphLibrary`` (node outputs on
node-specific point sets; ofml_gpn 2026-11-20, stage 1 of REPORTS/artifacts/exp62_redo_2026-11-20/BRIEF_STAGE12.md).

``DesignSharedGpnBackend`` subclasses ``graph_backends.GraphSharedGpnBackend`` and replaces only the parts that
assume "every node output is a length-G vector":

* ``_build_forward``: node outputs are carried as ONE flat array of shape (c, 1, n_node_points) (node order,
  point minor; the singleton axis keeps the parent's ``jnp.where(accepted[:, None, None], ...)`` valid).  The
  kernel inputs of an evaluation block are the parent outputs gathered by the parent index maps (identity maps
  are not gathered); widths and offsets are point counts.  Penultimate vector = node outputs at the candidate
  cells (``DesignGraphLibrary.cand_flat_index``, protocol-major).
* ``_refresh_structure_general`` / ``_general_prep`` / ``_general_factor`` / ``_make_refresh_general``: the general
  null refresh of the leaf evaluation blocks with point-count widths and the candidate -> factor-row table
  ``cand_type_row``.  Every leaf type is its own class with the Gram A A^T from the exact factor rows (the
  purpose-1 library has exactly three multi-block ones: C1, C2, M); a single-block leaf type (2026-11-27, the
  one-protocol libraries of Independent-GPN) is the case offset 0, prefix = the whole type.

Everything else -- the segment-blocked pCN kernel, per-block beta adaptation, the incremental forward pass with
the same dirty sets, ``fast_chol``, ``l2_null_refresh``, the exact Rao-Blackwellised terminal R on the candidate
cells, initialisation, resampling interface, diagnostics -- is the parent's code, unchanged (``_build_bundle``,
``rejuvenate``, ``loglik``, ...).  The latent layout and RNG streams are the parent's, so with the DIAGONAL design
the latent, every node output, the log-likelihood and the moments equal the parent's on the purpose-1 library
up to roundoff (``gates/gate_p2_diag.py``).  Not supported (raise): inner collapsed moves, low-rank terminal.
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from .design_library import DesignGraphLibrary
from .graph_backends import GraphSharedGpnBackend, _sq_dist_terms
from .numerics import compute_chunk_size


class DesignSharedGpnBackend(GraphSharedGpnBackend):
    """Shared-model SMC backend of a ``DesignGraphLibrary`` (module docstring)."""

    def __init__(self, warped_x, library_spec, graph: DesignGraphLibrary, noise_variance, kernel_jitter,
                 n_particles, pcn_steps, **kw):
        if not isinstance(graph, DesignGraphLibrary):
            raise TypeError("DesignSharedGpnBackend needs a DesignGraphLibrary")
        if int(np.asarray(warped_x).shape[0]) != graph.G:
            raise ValueError("warped_x length differs from the design grid")
        if int(kw.get("inner_collapsed_sweeps", 0)) > 0:
            raise NotImplementedError("inner collapsed moves are not implemented for design libraries")
        if int(kw.get("terminal_lowrank", 0)) > 0:
            raise NotImplementedError("the low-rank terminal is not implemented for design libraries")
        if graph.resolved_stage_policy == "old":
            raise NotImplementedError("design libraries are run on the general (non-legacy) path only")
        super().__init__(warped_x, library_spec, graph, noise_variance, kernel_jitter, n_particles, pcn_steps, **kw)
        assert not self._legacy

    # ------------------------------------------------------------------ helpers
    def _block_input_fn(self):
        """inputs(get, prefix, arity) -> [z_d (c, width)]: parent outputs of the prefix nodes at their points."""
        dl: DesignGraphLibrary = self.graph
        maps = {}
        for i, nd in enumerate(dl.nodes):
            for d in range(len(nd.parents)):
                maps[(i, d)] = None if dl.is_identity_map(i, d) else np.asarray(dl.parent_index[i][d], np.int32)

        def inputs(get, pre, arity):
            zs = []
            for d in range(arity):
                parts = []
                for i in pre:
                    v = get(dl.nodes[i].parents[d])
                    m = maps[(i, d)]
                    parts.append(v if m is None else v[:, m])
                zs.append(jnp.concatenate(parts, axis=1))
            return zs

        return inputs

    # ------------------------------------------------------------------ forward pass
    def _build_forward(self) -> None:
        dl: DesignGraphLibrary = self.graph
        jitter = self._jitter_const
        bounds = self.block_bounds
        n_nodes = dl.n_nodes
        n_flat = dl.n_node_points
        noff, nn = dl.node_offset, dl.node_n
        layer1_chol_T = self._layer1_chol_T
        cand_flat = np.asarray(dl.cand_flat_index, dtype=np.int32)
        max_w = max(dl.type_width(t) for t in range(dl.n_types) if not dl.is_layer1(t))
        # parent: compute_chunk_size(local, max_t n_nodes_t * G, bytes); here the widths are point counts
        self.chunk_size_local = compute_chunk_size(self.local_particles, max_w, self._chunk_target_bytes)
        eye_cache: dict[int, np.ndarray] = {}

        def eye(n: int) -> np.ndarray:
            if n not in eye_cache:
                eye_cache[n] = np.eye(n, dtype=np.float64)
            return eye_cache[n]

        if self.fast_chol:
            def chol_fn(cov):
                return jax.lax.linalg.cholesky(cov, symmetrize_input=False)
        else:
            chol_fn = jnp.linalg.cholesky
        self._chol_fn = chol_fn
        sched = self._sched
        eval_key = self._eval_key
        inputs = self._block_input_fn()
        self._inputs = inputs
        blk_off = [dl.block_offset_pts(e) for e in sched]
        pre_w = [dl.prefix_width_pts(e) for e in sched]

        def forward_chunk(state_chunk, cache, dirty, reuse=None, want=None):
            nodes: list[Any] = [None] * n_nodes
            chols: dict[int, jax.Array] = {}
            if reuse is not None:
                chols[reuse[0]] = reuse[1]
            for j, e in enumerate(sched):
                t = e.type_idx
                ids = e.nodes
                if dirty is not None and j not in dirty:
                    for i in ids:
                        nodes[i] = cache[:, 0, noff[i]:noff[i] + nn[i]]
                    continue
                start, end = bounds[t]
                if dl.is_layer1(t):
                    xi = state_chunk[:, start:end]
                    f = xi @ layer1_chol_T[t]
                else:
                    gi = eval_key[j]
                    if gi not in chols:
                        ty = dl.types[t]
                        zs = inputs(lambda q: nodes[q], e.prefix, ty.arity)
                        cov = (ty.amplitude**2 * jnp.exp(-0.5 * _sq_dist_terms(zs, ty.lengthscale))
                               + jitter * eye(pre_w[j])[None, :, :])
                        chols[gi] = chol_fn(cov)
                    if e.single:
                        xi = state_chunk[:, start:end]
                        f = jnp.einsum("pij,pj->pi", chols[gi], xi)
                    else:
                        xi = state_chunk[:, start:start + pre_w[j]]
                        f = jnp.einsum("pij,pj->pi", chols[gi][:, blk_off[j]:, :], xi)
                s = 0
                for i in ids:
                    nodes[i] = f[:, s:s + nn[i]]
                    s += nn[i]
            out = jnp.concatenate(nodes, axis=1)[:, None, :]  # (c, 1, n_flat)
            if want is None:
                return out
            return out, chols.get(want)

        chunk = self.chunk_size_local

        def forward(state, cache=None, dirty=None, reuse=None, want=None):
            total = state.shape[0]
            if chunk >= total:
                return forward_chunk(state, cache, dirty, reuse, want)
            n_chunks = total // chunk
            st = state.reshape(n_chunks, chunk, state.shape[-1])
            ca = None if cache is None else cache.reshape(n_chunks, chunk, 1, n_flat)
            ru = None if reuse is None else reuse[1].reshape(n_chunks, chunk, *reuse[1].shape[1:])
            gi_r = None if reuse is None else reuse[0]

            def body(t):
                s_c, c_c, r_c = t
                return forward_chunk(s_c, c_c, dirty, None if r_c is None else (gi_r, r_c), want)

            out = jax.lax.map(body, (st, ca, ru))
            if want is None:
                return out.reshape(total, 1, n_flat)
            nodes_o, chol_o = out
            nodes_o = nodes_o.reshape(total, 1, n_flat)
            return nodes_o, (None if chol_o is None else chol_o.reshape(total, *chol_o.shape[2:]))

        def penult(nodes):
            return nodes[:, 0, cand_flat]

        def pushforward(state):
            return penult(forward(state))

        self._forward = forward
        self._penult = penult
        self._pushforward = pushforward

    def node_outputs(self, flat: np.ndarray) -> list[np.ndarray]:
        """Split a host array (..., 1, n_node_points) of forward outputs into per-node arrays (..., n_i)."""
        dl: DesignGraphLibrary = self.graph
        a = np.asarray(flat)[..., 0, :]
        return [a[..., o:o + n] for o, n in zip(dl.node_offset, dl.node_n)]

    # ------------------------------------------------------------------ general null refresh (point widths)
    def _refresh_structure_general(self) -> dict:
        dl: DesignGraphLibrary = self.graph
        sched = self._sched
        classes: list[dict] = []
        for j in self._rblocks:
            e = sched[j]
            t = e.type_idx
            ty = dl.types[t]
            # 2026-11-27 (Independent-GPN on p2): a single-block leaf type is the special case offset 0, prefix =
            # the whole type (c_b = 0, L_bb = L) of the multi-block formula, so it runs as its own class with the
            # Gram A A^T from the exact rows (graph_backends groups such types and uses the kernel-formula Gram,
            # equal up to rounding).  Before this change the branch raised NotImplementedError; the OFML-GPN
            # library has no single-block leaf type, so its computation is unchanged.
            if e.single:
                assert dl.block_offset_pts(e) == 0 and dl.prefix_width_pts(e) == dl.block_width_pts(e)
            classes.append({"kind": "multi", "eids": (j,), "types": (t,), "arity": ty.arity, "ls": ty.lengthscale,
                            "amp": ty.amplitude, "width": dl.block_width_pts(e), "off": dl.block_offset_pts(e),
                            "full": dl.prefix_width_pts(e), "groups": ((self._eval_key[j], (0,)),)})
        n_cand = self.n_candidates
        tabs = {k: np.zeros(n_cand, dtype=np.int32) for k in ("isr", "cls", "rw")}
        cls_of_eid = {c["eids"][0]: ci for ci, c in enumerate(classes)}
        rows = dl.cand_type_row
        for p, node in enumerate(dl.protocols):
            sl = slice(dl.cand_offset[p], dl.cand_offset[p] + dl.cand_counts[p])
            j = self._eval_of_node[node]
            if j in cls_of_eid:
                tabs["isr"][sl] = 1
                tabs["cls"][sl] = cls_of_eid[j]
                tabs["rw"][sl] = rows[sl]  # row of the type's full factor (Cholesky order, point minor)
        return {"types": tuple(sched[j].type_idx for j in self._rblocks), "eids": self._rblocks,
                "classes": tuple(classes), "tables": tabs, "general": True}

    def _general_prep(self, n_max: int):
        rs = self._refresh
        tabs = {k: jnp.asarray(v) for k, v in rs["tables"].items()}
        tril_strict = np.tril(np.ones((n_max, n_max), dtype=bool), k=-1)
        n_cls = len(rs["classes"])

        def prep(obs_indices, active):
            same_cell = obs_indices[:, None] == obs_indices[None, :]
            act_b = active > 0.5
            dup_earlier = jnp.any(same_cell & tril_strict & act_b[None, :], axis=1)
            uact = (act_b & ~dup_earlier).astype(jnp.float64)
            isr = tabs["isr"][obs_indices] > 0
            cls = tabs["cls"][obs_indices]
            return {"uact": uact, "isr": isr,
                    "in_cls": [(isr & (cls == ci)).astype(jnp.float64) for ci in range(n_cls)],
                    "rw": tabs["rw"][obs_indices]}

        return prep

    def _general_factor(self, nodes_c, eid, cache):
        key = self._eval_key[eid]
        if key in cache:
            return cache[key]
        dl: DesignGraphLibrary = self.graph
        e = self._sched[eid]
        ty = dl.types[e.type_idx]
        noff, nn = dl.node_offset, dl.node_n
        zs = self._inputs(lambda q: nodes_c[:, 0, noff[q]:noff[q] + nn[q]], e.prefix, ty.arity)
        n_t = dl.prefix_width_pts(e)
        cov = ty.amplitude**2 * jnp.exp(-0.5 * _sq_dist_terms(zs, ty.lengthscale)) \
            + self._jitter_const * np.eye(n_t, dtype=np.float64)[None, :, :]
        cache[key] = self._chol_fn(cov)
        return cache[key]

    def _make_refresh_general(self, n_max: int):
        """The parent's general refresh (multi-block classes) with point-count widths; same draws (one class:
        ``normal(key, (n, 1, width))``, else ``fold_in(key, class)``), Gram, ``1e-10`` diagonal, refinement."""
        from .backends import REFINE_STEPS

        rs = self._refresh
        dl: DesignGraphLibrary = self.graph
        sched = self._sched
        bounds = self.block_bounds
        classes = rs["classes"]
        prep_fn = self._general_prep(n_max)
        eye_m = np.eye(n_max, dtype=np.float64)
        side_sq = 0
        for c in classes:
            n_full = c.get("full", c["width"])
            side_sq += (len(c["groups"]) + 1) * n_full * n_full + 3 * n_max * n_full + 3 * n_max * n_max
        side = int(np.ceil(np.sqrt(side_sq)))
        target = 2 * self._chunk_target_bytes
        noff, nn = dl.node_offset, dl.node_n

        def solve(lc, rhs):
            return jax.scipy.linalg.cho_solve((lc, True), rhs[..., None])[..., 0]

        def chunk_fn(st_c, nodes_c, etas, prep):
            uact = prep["uact"]
            out_x, out_f = [], []
            cache: dict = {}
            for ci, c in enumerate(classes):
                ua = uact * prep["in_cls"][ci]
                eta_c = etas[ci]
                j = c["eids"][0]
                t = c["types"][0]
                off, full = c["off"], c["full"]
                s0 = bounds[t][0]
                L = self._general_factor(nodes_c, j, cache)
                rows = L[:, prep["rw"], :]  # (c, n_max, full)
                xi_t = st_c[:, s0:s0 + full]
                a = rows[:, :, off:]
                eta = eta_c[:, 0]
                u = jnp.sum(a * (xi_t[:, off:] - eta)[:, None, :], axis=-1) * ua[None, :]
                pair = ua[:, None] * ua[None, :]
                gram = jnp.einsum("pik,pjk->pij", a, a) * pair[None] \
                    + eye_m[None] * ((1.0 - ua) + 1e-10 * ua)[None, :, None]
                lc = jnp.linalg.cholesky(gram)
                w = solve(lc, u)
                for _it in range(REFINE_STEPS + 1):
                    s_b = jnp.einsum("pok,po->pk", a, w * ua[None, :])
                    if _it == REFINE_STEPS:
                        break
                    r = (u - jnp.sum(a * s_b[:, None, :], axis=-1)) * ua[None, :]
                    w = w + solve(lc, r)
                xi_b = eta + s_b
                out_x.append(xi_b)
                out_f.append(jnp.einsum("pij,pj->pi", L[:, off:, :], jnp.concatenate([xi_t[:, :off], xi_b], axis=1)))
            return tuple(out_x), tuple(out_f)

        eids_flat = [j for c in classes for j in c["eids"]]

        def refresh(current, current_nodes, key, obs_indices, active, h_target=None):
            if h_target is not None:
                raise NotImplementedError("targeted refresh (collapsed moves) is not implemented")
            prep = prep_fn(obs_indices, active)
            n_p = current.shape[0]
            if len(classes) == 1:
                etas = (jax.random.normal(key, (n_p, len(classes[0]["types"]), classes[0]["width"]),
                                          dtype=jnp.float64),)
            else:
                etas = tuple(jax.random.normal(jax.random.fold_in(key, ci), (n_p, len(c["types"]), c["width"]),
                                               dtype=jnp.float64) for ci, c in enumerate(classes))
            ch = compute_chunk_size(n_p, side, target)
            if ch >= n_p:
                nx, nf = chunk_fn(current, current_nodes, etas, prep)
            else:
                nc = n_p // ch
                resh = lambda a_: a_.reshape(nc, ch, *a_.shape[1:])  # noqa: E731
                nx, nf = jax.lax.map(lambda t_: chunk_fn(t_[0], t_[1], t_[2], prep),
                                     (resh(current), resh(current_nodes), tuple(resh(e_) for e_ in etas)))
                nx = tuple(v.reshape(n_p, v.shape[-1]) for v in nx)
                nf = tuple(v.reshape(n_p, v.shape[-1]) for v in nf)
            for r, j in enumerate(eids_flat):
                e = sched[j]
                s0 = bounds[e.type_idx][0] + dl.block_offset_pts(e)
                current = current.at[:, s0:s0 + dl.block_width_pts(e)].set(nx[r])
                s = 0
                for i in e.nodes:
                    current_nodes = current_nodes.at[:, 0, noff[i]:noff[i] + nn[i]].set(nf[r][:, s:s + nn[i]])
                    s += nn[i]
            return current, current_nodes

        return refresh
