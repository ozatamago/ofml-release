"""P2 の等重み粒子島。公開座標はバックエンドの全体粒子順に従う。"""
from __future__ import annotations

import math
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
from scipy.special import logsumexp

import p2_common as C
from ofml_gpn import padded_observations_u15
from ofml_gpn.numerics import (
    derive_stream_seed,
    normalize_logweights,
    systematic_resample,
)
from ofml_gpn.pcn import _segment_beta_update


def add_arguments(parser):
    parser.add_argument("--islands", type=int, default=1)
    parser.add_argument("--island-beta", choices=("per-island", "shared"),
                        default="per-island")
    parser.add_argument("--seed-offset", type=int, default=0)
    parser.add_argument("--fixed-island-kernel", action="store_true",
                        help="Use beta=0.30 and move every island every round.")


def target_cells(b):
    return np.flatnonzero(np.isin(b.graph.cand_protocol, C.TARGETS))


def _cached(b, key, build):
    cache = getattr(b, "_o19_functions", None)
    if cache is None:
        cache = {}
        b._o19_functions = cache
    if key not in cache:
        cache[key] = build()
    return cache[key]


def _row_islands(b, p):
    offset = jax.lax.axis_index("device") * b.local_particles
    return (offset + jnp.arange(b.local_particles)) // p


def _move_fn(b, k_count, capacity, fixed):
    p = b.n_particles // k_count
    ll_from_h = b._bundle(capacity)["loglik_from_h"]
    refresh = b._make_refresh_general(capacity) if b.l2_null_refresh else None
    seglen = b.pcn_segment_length

    def local(x, ll, rng, idx, ys, active, beta, moving):
        island = _row_islands(b, p)
        enabled = moving[island]
        nodes = b._forward(x)

        def segment(carry, unused):
            x, nodes, ll, rng, beta = carry
            counts = jnp.zeros_like(beta)

            def sweep(state, sweep_index):
                x, nodes, ll, rng, counts = state
                for block, (start, stop) in enumerate(b.block_bounds):
                    if block in b.frozen_blocks:
                        continue
                    rng, normal_key, uniform_key = jax.random.split(rng, 3)
                    old = x[:, start:stop]
                    step = beta[island, block, None]
                    white = jax.random.normal(normal_key, old.shape, dtype=x.dtype)
                    proposed = jnp.sqrt(1.0 - step * step) * old + step * white
                    trial = x.at[:, start:stop].set(proposed)
                    if b.incremental:
                        trial_nodes = b._forward(trial, nodes, b._dirty[block])
                    else:
                        trial_nodes = b._forward(trial)
                    trial_ll = ll_from_h(b._penult(trial_nodes), idx, ys, active)
                    u = jax.random.uniform(uniform_key, ll.shape, dtype=ll.dtype)
                    take = enabled & (jnp.log(u) < trial_ll - ll)
                    x = x.at[:, start:stop].set(jnp.where(take[:, None], proposed, old))
                    nodes = jnp.where(take[:, None, None], trial_nodes, nodes)
                    ll = jnp.where(take, trial_ll, ll)
                    counts = counts.at[island, block].add(take.astype(beta.dtype))

                if refresh is not None:
                    def apply(pair):
                        before, old_nodes = pair
                        new, new_nodes = refresh(
                            before, old_nodes, jax.random.fold_in(rng, 0x53),
                            idx, active,
                        )
                        return (jnp.where(enabled[:, None], new, before),
                                jnp.where(enabled[:, None, None], new_nodes, old_nodes))

                    x, nodes = jax.lax.cond(
                        (sweep_index + 1) % b.l2_null_refresh == 0,
                        apply, lambda pair: pair, (x, nodes),
                    )
                return (x, nodes, ll, rng, counts), None

            (x, nodes, ll, rng, counts), _ = jax.lax.scan(
                sweep, (x, nodes, ll, rng, counts), jnp.arange(seglen)
            )
            acceptance = jax.lax.psum(counts, "device") / (p * seglen)
            if b.adapt_beta and not fixed:
                updated = _segment_beta_update(beta, acceptance)
                beta = jnp.where(moving[:, None], updated, beta)
            return (x, nodes, ll, rng, beta), acceptance

        (x, _, ll, _, beta), acceptance = jax.lax.scan(
            segment, (x, nodes, ll, rng, beta), None, length=b.n_pcn_segments
        )
        return x, ll, beta, acceptance[-1]

    return jax.pmap(local, devices=b.devices, axis_name="device",
                    in_axes=(0, 0, 0, None, None, None, None, None))


def _moments_fn(b, k_count, capacity, cells):
    p = b.n_particles // k_count
    conditional = b._bundle(capacity)["moments_from_h"].conditional_mean_variance
    targets = jnp.asarray(cells, dtype=jnp.int32)

    def local(x, w, idx, ys, active):
        island = _row_islands(b, p)
        mean, var = conditional(b._pushforward(x), idx, ys, active)
        mean, var = mean[:, targets], var[:, targets]
        zeros = jnp.zeros((k_count, len(cells)), dtype=mean.dtype)
        first = zeros.at[island].add(w[:, None] * mean)
        second = zeros.at[island].add(w[:, None] * (var + mean * mean))
        return first, second

    return jax.pmap(local, devices=b.devices, axis_name="device",
                    in_axes=(0, 0, None, None, None))


def record_moments(system, rec, k_count, cells):
    n = len(system.observed)
    if cells is None or (n not in (20, 40, 80) and n < system.n_initial):
        return
    started = perf_counter()
    b = system.b
    obs = system.padded()
    capacity = len(obs[0])
    key = ("moments", k_count, capacity, tuple(map(int, cells)))
    fn = _cached(b, key, lambda: _moments_fn(b, k_count, capacity, cells))
    public, _ = system.weights()
    w = (k_count * public).reshape(b.n_devices, b.local_particles)
    first, second = fn(system.latent, w, *obs)
    mean = np.asarray(first).sum(axis=0)
    second = np.asarray(second).sum(axis=0)
    var = second - mean * mean
    tol = 128 * np.finfo(float).eps * np.maximum(1.0, np.abs(second))
    if not (np.isfinite(mean).all() and np.isfinite(var).all()) or np.any(var < -tol):
        raise FloatingPointError("invalid island target moments")
    rec["island_target_mean"] = mean.tolist()
    rec["island_target_variance"] = np.maximum(var, 0.0).tolist()
    rec["island_target_cells"] = np.asarray(cells).tolist()
    rec["island_moments_seconds"] = perf_counter() - started


class IslandSystem:
    def __init__(self, b, seed, n_initial, ess_fraction, options, cells=None):
        k = int(options.islands)
        if k < 1 or b.n_particles % k:
            raise ValueError("--particles must be a positive multiple of --islands")
        self.mode = options.island_beta
        self.fixed = bool(getattr(options, "fixed_island_kernel", False))
        if self.mode not in ("per-island", "shared"):
            raise ValueError("invalid --island-beta")
        if self.fixed and self.mode != "per-island":
            raise ValueError("--fixed-island-kernel uses --island-beta per-island")
        if b.terminal_lowrank or b.inner_collapsed_sweeps:
            raise ValueError("island_smc requires the exact terminal and ordinary pCN")
        if not 0 < ess_fraction <= 1:
            raise ValueError("invalid ess_fraction")
        self.b = b
        self.k = k
        self.p = b.n_particles // k
        self.cells = cells
        self.seed = int(seed) + 1000003 * int(options.seed_offset)
        if not 0 <= self.seed < 2**32:
            raise ValueError("effective inference seed must fit uint32")
        self.n_initial = int(n_initial)
        self.ess_fraction = float(ess_fraction)
        self.latent = b.initialise(self.seed)
        self.ll = np.zeros(b.n_particles)
        self._raw = np.full((k, self.p), -math.log(self.p))
        self.logw = np.full(b.n_particles, -math.log(b.n_particles))
        self.group_move = self.fixed or (k > 1 and self.mode == "per-island")
        shape = (k, b.n_pcn_blocks) if self.group_move else (b.n_pcn_blocks,)
        self.beta = np.full(shape, 0.30)
        self.observed = []
        self.ys = []
        self.n_rej = 0
        self.lineage0 = np.arange(b.n_particles)
        self.lineage_src = None

    def weights(self):
        return normalize_logweights(self.logw)

    def padded(self):
        return self._pad(self.observed, self.ys)

    def _pad(self, cells, ys):
        return padded_observations_u15(
            cells, np.zeros(self.b.n_candidates), n_max=self.b.n_max_for(len(cells)),
            observed_y=np.asarray(ys, dtype=np.float64),
        )

    def assimilate(self, cell, y):
        tick = perf_counter()
        b, k, p = self.b, self.k, self.p
        cell, y = int(cell), float(y)
        if not 0 <= cell < b.n_candidates or not np.isfinite(y):
            raise ValueError("invalid observation")
        observed = self.observed + [cell]
        ys = self.ys + [y]
        n = len(observed)
        obs = self._pad(observed, ys)
        x = self.latent
        ll_device = b.loglik(x, *obs)
        ll = np.asarray(ll_device).reshape(k, p)
        raw = self._raw + ll - self.ll.reshape(k, p)
        if not np.isfinite(raw).all():
            raise FloatingPointError("nonfinite island log weight")
        increments = logsumexp(raw, axis=1) - logsumexp(self._raw, axis=1)
        parents = np.arange(k * p).reshape(k, p)
        ess = np.empty(k)
        for j in range(k):
            w, ess[j] = normalize_logweights(raw[j])
            if ess[j] < self.ess_fraction * p:
                purpose = 0 if j == 0 else 100 + j
                rng = derive_stream_seed(self.seed, self.n_initial, n, purpose)
                parents[j] = j * p + systematic_resample(w, rng)
                raw[j] = -math.log(p)
        resampled = ess < self.ess_fraction * p
        count = int(resampled.sum())
        moving = resampled.copy()
        if self.fixed or (self.mode == "shared" and count):
            moving[:] = True
        rec = dict(n=n, cell=cell, resampled=bool(count),
                   n_resampled_islands=count, n_moved_islands=int(moving.sum()),
                   island_resampled=resampled.tolist(),
                   island_moved=moving.tolist(), ess_pre_over_P=float(ess.min() / p),
                   island_ess_pre_over_P=(ess / p).tolist(),
                   island_log_evidence_increment=increments.tolist(),
                   effective_inference_seed=self.seed)
        if k == 1:
            rec["log_evidence_increment"] = float(increments[0])

        indices = parents.ravel()
        if count:
            x = b.shard_particles(b.host_particles(x)[indices])
            # 基準経路と同じ形状・演算順で移動開始時の尤度を計算する。
            ll_device = b.loglik(x, *obs)
        beta = self.beta
        if moving.any():
            t_move = perf_counter()
            seed = derive_stream_seed(self.seed, self.n_initial, n, purpose=1)
            if self.group_move:
                capacity = len(obs[0])
                key = ("move", k, capacity, self.fixed)
                fn = _cached(b, key, lambda: _move_fn(b, k, capacity, self.fixed))
                keys = jax.random.split(jax.random.PRNGKey(seed), b.n_devices)
                x, ll_device, steps, acc = fn(x, ll_device, keys, *obs, beta, moving)
                beta = np.asarray(steps)[0].copy()
                last = np.asarray(acc)[0]
                rec["island_last_acceptance"] = [
                    last[j].tolist() if moving[j] else None for j in range(k)
                ]
            else:
                x, ll_device, info = b.rejuvenate(x, ll_device, seed, *obs, beta)
                beta = np.asarray(info.beta_next).copy()
                rec["beta_trace"] = np.asarray(info.beta_trace).tolist()
                rec["acc_trace"] = np.asarray(info.acceptance_trace).tolist()
            jax.block_until_ready(ll_device)
            rec["rejuv_seconds"] = perf_counter() - t_move

        ll = np.asarray(ll_device).reshape(k * p)
        if not (np.isfinite(ll).all() and np.isfinite(beta).all()):
            raise FloatingPointError("nonfinite island move")
        logw = (raw - logsumexp(raw, axis=1, keepdims=True) - math.log(k)).ravel()
        lineage = self.lineage0[indices]
        source = None if self.lineage_src is None else self.lineage_src[indices]
        if n == self.n_initial:
            source = np.arange(k * p)
        rec["island_lineages0"] = [
            int(np.unique(row).size) for row in lineage.reshape(k, p)
        ]

        # 失敗した診断が観測列だけを進めることを防ぐ。
        from copy import copy
        pending = copy(self)
        pending.observed, pending.ys = observed, ys
        pending.latent, pending.ll = x, ll
        pending._raw, pending.logw, pending.beta = raw, logw, beta
        pending.lineage0, pending.lineage_src = lineage, source
        pending.n_rej += int(bool(count))
        record_moments(pending, rec, k, self.cells)
        self.__dict__.update(vars(pending))
        rec["assim_seconds"] = perf_counter() - tick
        return rec


def make_system(backend, inference_seed, n_initial, ess_fraction, options):
    return IslandSystem(backend, inference_seed, n_initial, ess_fraction, options,
                        cells=target_cells(backend))
