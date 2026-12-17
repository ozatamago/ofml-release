"""評価ブロック別の固定容量を複数の物理設計で共有する縮約推論。"""
from __future__ import annotations

from copy import copy
import os
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.linalg import solve_triangular

from ofml_gpn import padded_observations_u15
from ofml_gpn.terminal_rb import build_loglik_from_hobs
from . import island_smc as islands
from . import reduced_device as rd


PAIR_BUDGET = float(np.log1p(1e-4) / 4)
CARRY_BUDGET = 1e-7
MOVE_INTERNAL_BUDGET = 1e-4
FINITE_DISCREPANCY_POLICY = "record"
RECORDABLE_COMPARISONS = frozenset(("prefix", "full", "carried", "move_internal"))


def finite_discrepancy_policy():
    policy = FINITE_DISCREPANCY_POLICY
    if policy not in ("stop", "record"):
        raise ValueError(f"有限差の方針が不正: {policy!r}")
    return policy


def comparison_failed(name, check):
    policy = finite_discrepancy_policy()
    return bool(check["nonfinite"] or
                (check["exceeded"] and
                 (policy == "stop" or name not in RECORDABLE_COMPARISONS)))


def add_arguments(parser):
    islands.add_arguments(parser)
    parser.add_argument("--slot-width", type=rd.ref._positive, default=16)
    parser.add_argument("--stop-on-nonfinite-proposal", action="store_true")


class NumericalError(FloatingPointError):
    def __init__(self, category, message):
        self.category = category
        super().__init__(message)


def _flat(array, base):
    a = np.asarray(array)
    shapes = ((base.n_particles,), (base.n_devices, base.local_particles))
    if a.shape not in shapes or a.dtype != np.float64:
        raise ValueError(f"対数尤度の配置または型が不正: {a.shape}, {a.dtype}")
    return a.reshape(-1)


def particle_values(array, base):
    a = _flat(array, base)
    if not np.isfinite(a).all():
        raise NumericalError("nonfinite_state", "対数尤度が非有限")
    return a


def number(x):
    """非有限値も厳密な JSON で識別できる表現にする。"""
    x = float(x)
    return x if np.isfinite(x) else str(x)


def _difference(base, a, b, budget):
    left, right = _flat(a, base), _flat(b, base)
    with np.errstate(invalid="ignore", over="ignore"):
        diff = np.abs(left - right)
        legacy = 2e-6 + 2e-8 * np.abs(right)
        valid = np.isfinite(left) & np.isfinite(right) & np.isfinite(diff)
        ratios = np.where(valid, diff / legacy, -1.0)

    def sample(i):
        return dict(particle=int(i), left=number(left[i]), right=number(right[i]),
                    abs_error=number(diff[i]), old_limit=number(legacy[i]))

    finite = diff[valid]
    bad = np.flatnonzero(~valid)
    i = int(bad[0]) if bad.size else int(np.argmax(diff))
    j = int(np.argmax(ratios))
    return dict(particles=int(diff.size), budget=float(budget),
                nonfinite=int(bad.size),
                max_abs=float(finite.max()) if finite.size else None,
                median=float(np.median(finite)) if finite.size else None,
                q999=float(np.quantile(finite, 0.999)) if finite.size else None,
                old_exceeded=int(np.count_nonzero(valid & (diff > legacy))),
                exceeded=int(np.count_nonzero(valid & (diff > budget))),
                worst_abs=sample(i), worst_old_ratio=sample(j),
                multiprecision_reference=False)


def likelihood_difference(base, a, b, budget):
    check = _difference(base, a, b, budget)
    if check["nonfinite"]:
        raise FloatingPointError(f"対数尤度の照合で非有限値を検出: {check}")
    return check


def witness(entry, state, particle):
    """一方の照合経路で使用した白色座標と物理点順を保持する。"""
    device, row = divmod(particle, entry.backend.local_particles)
    if isinstance(entry, Entry):
        ids = entry.ids
        widths = entry.form.widths
    else:
        ids = entry.layout.ids
        widths = entry.layout.counts
    return dict(device=device, row=row, cells=list(map(int, entry.cells)),
                physical_ids=list(map(int, ids)), widths=list(map(int, widths)),
                white=[number(x) for x in np.asarray(state[device, row])])


class LikelihoodError(NumericalError):
    def __init__(self, name, check, states, k):
        self.name = name
        self.check = check
        particle = check["worst_abs"]["particle"]
        self.island = particle // (check["particles"] // k)
        self.states = {side: witness(entry, x, particle)
                       for side, (entry, x) in states.items()}
        super().__init__(name, f"{name} の数値違反: island={self.island}, "
                         f"sample={check['worst_abs']}, budget={check['budget']}")


class MoveLikelihoodError(LikelihoodError):
    def __init__(self, entry, state, check, k=1):
        self.entry = entry
        self.state = state
        super().__init__("move_internal", check, {"returned": (entry, state)}, k)


def checked_pair(name, base, left, right, budget, states, k):
    check = _difference(base, left, right, budget)
    if comparison_failed(name, check):
        raise LikelihoodError(name, check, states, k)
    return check


def batches(local, chunk, one, *arrays):
    width = min(local, chunk)
    blocks = (local + width - 1) // width
    offsets = jnp.arange(width)

    def run(i):
        rows = jnp.minimum(i * width + offsets, local - 1)
        return jax.vmap(one)(*(a[rows] for a in arrays))

    result = jax.lax.map(run, jnp.arange(blocks))

    def trim(a):
        return a.reshape(blocks * width, *a.shape[2:])[:local]

    return jax.tree_util.tree_map(trim, result)


class Form:
    """個別設計の点番号を含まないコンパイル用の構造。"""

    def __init__(self, engine, widths):
        self.engine = engine
        self.widths = tuple(widths)
        stages = engine.base.graph.schedule
        self.sections = []
        self.prefix = []
        self.by_type = [[] for _ in engine.base.graph.types]
        start = 0
        for j, width in enumerate(widths):
            t = stages[j % len(stages)].type_idx
            stop = start + width
            self.sections.append(slice(start, stop))
            self.by_type[t].extend(range(start, stop))
            self.prefix.append(np.array(self.by_type[t], dtype=np.int32))
            start = stop
        self.by_type = tuple(np.array(v, np.int32) for v in self.by_type)
        self.size = start
        self.max_type = max(map(len, self.by_type))

    def lower(self, t, cols, values, data):
        eng = self.engine
        if t in eng.roots:
            return jnp.asarray(eng.roots[t])[:len(cols), :len(cols)]
        parents, valid = data
        ty = eng.base.graph.types[t]
        distance = 0.0
        for d in range(ty.arity):
            z = values[parents[cols, d]]
            distance = distance + ((z[:, None] - z[None, :]) / ty.lengthscale) ** 2
        live = valid[cols]
        gram = jnp.where(live[:, None] & live[None, :],
                         ty.amplitude ** 2 * jnp.exp(-0.5 * distance), 0.0)
        gram = gram + jnp.diag(jnp.where(live, eng.base._jitter_const, 1.0))
        return jax.lax.linalg.cholesky(gram, symmetrize_input=False)

    def forward(self, x, data, previous=None, dirty=None):
        values = jnp.zeros_like(x) if previous is None else previous
        stages = self.engine.base.graph.schedule
        for j, width in enumerate(self.widths):
            if not width or (dirty is not None and j not in dirty):
                continue
            t = stages[j % len(stages)].type_idx
            cols = self.prefix[j]
            lower = self.lower(t, cols, values, data)
            values = values.at[self.sections[j]].set(lower[-width:] @ x[cols])
        return values

    def encode(self, values, data, dummy):
        x = jnp.zeros_like(values)
        for t, cols in enumerate(self.by_type):
            if len(cols):
                lower = self.lower(t, cols, values, data)
                x = x.at[cols].set(solve_triangular(lower, values[cols], lower=True))
        return jnp.where(data[1], x, dummy)

    def refresh(self, x, values, data, key, idx, unique):
        for j in self.engine.base._rblocks:
            width = self.widths[j]
            sl = self.sections[j]
            t = self.engine.base.graph.schedule[j].type_idx
            cols = self.prefix[j]
            lower = self.lower(t, cols, values, data)
            used = unique & (idx >= sl.start) & (idx < sl.stop)
            row = jnp.clip(idx - sl.start, 0, width - 1)
            a = jnp.where(used[:, None], lower[-width:, -width:][row], 0.0)
            gram = a @ a.T + jnp.diag((~used).astype(x.dtype))
            chol = jnp.linalg.cholesky(gram)
            eta = jax.random.normal(jax.random.fold_in(key, j), (width,), dtype=x.dtype)

            def solve(r):
                v = solve_triangular(chol, r, lower=True)
                return solve_triangular(chol.T, v, lower=False)

            old = x[sl]
            proposed = eta + a.T @ solve(a @ (old - eta))
            proposed = proposed + a.T @ solve(a @ (old - proposed))
            x = x.at[sl].set(proposed)
            values = values.at[sl].set(lower[-width:] @ x[cols])
        return x, values


class Entry:
    def __init__(self, engine, cells, groups, widths):
        self.cells = cells
        self.groups = tuple(groups)
        self.form = engine.form(widths)
        ids = []
        for rows, width in zip(groups, widths, strict=True):
            if len(rows) > width:
                raise ValueError("評価ブロックの容量不足")
            ids.extend(rows)
            ids.extend([-1] * (width - len(rows)))
        self.ids = np.asarray(ids, dtype=np.int32)
        pos = self.position = {q: i for i, q in enumerate(ids) if q >= 0}
        if len(pos) != sum(map(len, groups)):
            raise ValueError("物理点の重複")
        parents = np.zeros((len(ids), engine.arity), dtype=np.int32)
        for q, i in pos.items():
            pp = engine.geo.parents[q]
            parents[i, :len(pp)] = [pos[p] for p in pp]
        self.data = (parents, self.ids >= 0)
        g = engine.base.graph
        self.local = {c: pos[int(g.cand_flat_index[c])] for c in cells}
        self.backend = View(engine, self)


class Engine:
    def __init__(self, base, quantum, catalog=None):
        if not jax.config.jax_enable_x64 or int(quantum) < 1:
            raise ValueError("JAX x64 と正の容量刻みを要する")
        if base.inner_collapsed_sweeps or base.terminal_lowrank or base.l2_null_refresh != 1:
            raise ValueError("厳密な終端尤度と毎スイープの零空間更新を要する")
        requested = os.environ.get("OFML_SLOTS_AUDIT_N", "").strip()
        self.audit_rounds = frozenset(int(s) for s in requested.split(",")) if requested else frozenset()
        if any(n < 1 for n in self.audit_rounds):
            raise ValueError("監査の観測番号は正でなければならない")
        self.base = base
        self.quantum = int(quantum)
        self.cat = rd.Catalog(base) if catalog is None else catalog
        self.geo = self.cat.geometry
        if self.geo.b is not base:
            raise ValueError("カタログの全幅バックエンドが異なる")
        self.roots = self.geo.root_factor
        g = base.graph
        self.arity = max(t.arity for t in g.types)
        self.groups = tuple(tuple(
            g.node_offset[i] + k for i in e.nodes for k in range(g.node_n[i])
        ) for e in g.schedule)
        for t in range(g.n_types):
            ids = tuple(q for e, rows in zip(g.schedule, self.groups, strict=True)
                        if e.type_idx == t for q in rows)
            expected = tuple(self.geo.original.ids[i] for i in self.geo.original.columns[t])
            if ids != expected:
                raise ValueError("評価ブロック内の物理点順が全幅設計と異なる")
        self.forms = {}
        self.programs = {}
        self.full = Entry(self, self.cat.full.cells, self.groups, tuple(map(len, self.groups)))
        self.public_order = np.asarray(
            [self.full.position[q] for q in self.geo.original.ids], np.int32
        )

    def form(self, widths):
        key = tuple(widths)
        if key not in self.forms:
            self.forms[key] = Form(self, key)
        return self.forms[key]

    def compiled(self, key, build):
        if key not in self.programs:
            self.programs[key] = build()
        return self.programs[key]

    def widths(self, groups, *, extra=False, completion=False):
        out = []
        for e, full, rows in zip(self.base.graph.schedule, self.groups, groups, strict=True):
            if e.type_idx in self.roots:
                out.append(0 if extra else len(full))
            elif completion:
                out.append(len(full))
            else:
                blocks = max(1, (len(rows) + self.quantum - 1) // self.quantum)
                out.append(min(len(full), blocks * self.quantum))
        return tuple(out)

    def completion_widths(self, src):
        tail = []
        for e, full, w in zip(self.base.graph.schedule, self.groups,
                              src.form.widths, strict=True):
            if e.type_idx in self.roots:
                tail.append(0)
                continue
            least = 0 if w <= self.quantum else ((w - 1) // self.quantum) * self.quantum + 1
            tail.append(len(full) - least)
        return tuple(tail)

    def entry(self, cells):
        wanted = set(self.geo.initial.ids)
        pending = [int(self.base.graph.cand_flat_index[c]) for c in cells]
        while pending:
            q = pending.pop()
            if q not in wanted:
                wanted.add(q)
                pending.extend(self.geo.parents[q])
        groups = tuple(tuple(q for q in rows if q in wanted) for rows in self.groups)
        return Entry(self, cells, groups, self.widths(groups))

    def chunk(self, width, obs=0):
        elements = 10 * width * width + 8 * obs * obs + 4 * width * obs + 1
        return max(1, self.base._chunk_target_bytes // (8 * elements))

    def transfer(self, src, dst, *, public=False, supplied=False):
        if not src.position.keys() <= dst.position.keys():
            raise ValueError("移行先が旧物理点を欠く")
        if public and dst is not self.full:
            raise ValueError("公開座標への変換には全幅設計を要する")
        extra = tuple(tuple(q for q in rows if q not in src.position) for rows in dst.groups)
        tail = self.completion_widths(src) if public else self.widths(extra, extra=True)
        bridge = Entry(self, (), src.groups + extra, src.form.widths + tail)
        take = np.asarray([bridge.position[q] if q >= 0 else 0 for q in dst.ids], np.int32)
        order = self.public_order if public else np.arange(dst.form.size, dtype=np.int32)
        a, b, c = src.form, bridge.form, dst.form
        width = b.size - a.size
        chunk = self.chunk(max(b.max_type, c.max_type))
        base = self.base
        cache_key = ("transfer", a.widths, b.widths, c.widths, supplied, public)

        def build():
            def local(x, seed, bridge_data, dst_data, take, order, noise):
                device = jax.lax.axis_index("device")
                ids = device * base.local_particles + jnp.arange(base.local_particles)
                root = jax.random.key(seed, impl="threefry2x32")

                def one(old, particle, eps):
                    key = jax.random.fold_in(root, particle)
                    if not supplied:
                        eps = jax.random.normal(jax.random.fold_in(key, 0), (width,), old.dtype)
                    white = jnp.concatenate((old, eps))
                    values = b.forward(white, bridge_data)
                    ordered = jnp.where(dst_data[1], values[take], 0.0)
                    dummy = jax.random.normal(jax.random.fold_in(key, 1), (c.size,), old.dtype)
                    result = c.encode(ordered, dst_data, dummy)
                    for t in self.roots:
                        result = result.at[c.by_type[t]].set(old[a.by_type[t]])
                    return result[order], jnp.all(jnp.isfinite(values))

                out, valid = batches(base.local_particles, chunk, one, x, ids, noise)
                return out, jnp.all(valid) & jnp.all(jnp.isfinite(out))

            return jax.pmap(local, axis_name="device", devices=base.devices,
                            in_axes=(0, None, None, None, None, None, 0))

        fn = self.compiled(cache_key, build)
        empty = np.zeros((base.n_devices, base.local_particles, 0), np.float64)

        def apply(x, seed, noise=None):
            if supplied:
                expected = (base.n_devices, base.local_particles, width)
                if noise is None or noise.shape != expected or noise.dtype != np.float64:
                    raise ValueError("追加白色乱数の形状または型が不正")
            elif noise is not None:
                raise ValueError("外部乱数には supplied=True を要する")
            if x.shape != (base.n_devices, base.local_particles, a.size) or x.dtype != np.float64:
                raise ValueError("移行元の形状または型が不正")
            out, valid = fn(x, np.uint32(seed), bridge.data, dst.data, take, order,
                            noise if supplied else empty)
            if not np.asarray(valid).all():
                raise NumericalError("nonfinite_state",
                                     f"移行中に非有限値: seed={seed}, "
                                     f"src={src.cells}, dst={dst.cells}")
            return jax.device_put(out, base.particle_sharding).block_until_ready()

        apply.chunk = min(base.local_particles, chunk)
        apply.extra_ids = bridge.ids[a.size:]
        return apply

    def likelihood(self, capacity):
        b = self.base
        return build_loglik_from_hobs(
            capacity, b.library_spec.amplitude, b.library_spec.terminal_lengthscale,
            b._noise_variance, b._jitter_const,
        )

    def ll_program(self, form, capacity, *, trace=False):
        base = self.base
        ll = self.likelihood(capacity)
        chunk = self.chunk(form.max_type, capacity)

        def local(x, data, idx, y, active):
            def one(z):
                h = form.forward(z, data)
                value = ll(h[idx][None, :], y, active)[0]
                return (value, h) if trace else value
            return batches(base.local_particles, chunk, one, x)

        return jax.pmap(local, devices=base.devices, in_axes=(0, None, None, None, None))

    def move_program(self, form, k, capacity, *, trace=False,
                     previous_capacity=None, middle_sweeps=None):
        base = self.base
        p = base.n_particles // k
        chunk = self.chunk(form.max_type, capacity)
        ll = self.likelihood(capacity)
        nsteps = base.pcn_steps
        seglen = base.pcn_segment_length
        probe_widths = tuple(getattr(self, "probe_widths", ()))
        target_trial = getattr(self, "target_width_trial", False)
        previous_ll = None
        if previous_capacity is not None:
            if not target_trial or middle_sweeps is None or middle_sweeps < 1:
                raise ValueError("増分の中間移動には対象核と正のスイープ数を要する")
            previous_ll = self.likelihood(previous_capacity) if previous_capacity else None
            nsteps = seglen = middle_sweeps
            probe_widths = ()
        arms = len(probe_widths)
        nt = base.n_pcn_blocks
        if arms and nsteps <= arms:
            raise ValueError("幅の測定後に通常スイープを1回以上要する")

        def local(x, carried, key, idx, y, active, beta, moving, data):
            device = jax.lax.axis_index("device")
            ids = device * base.local_particles + jnp.arange(base.local_particles)
            island = ids // p
            live = active > 0.5
            equal = idx[:, None] == idx[None, :]
            prior = jnp.tril(jnp.ones((capacity, capacity), dtype=bool), -1)
            unique = live & ~jnp.any(equal & prior & live[None, :], axis=1)

            def evaluate(h):
                if previous_capacity is None:
                    return ll(h[idx][None, :], y, active)[0]
                new_y, gamma, old_obs = y
                full_value = ll(h[idx][None, :], new_y, active)[0]
                if previous_ll is None:
                    return gamma * full_value
                old_idx, old_y, old_active = old_obs
                old_value = previous_ll(h[old_idx][None, :], old_y, old_active)[0]
                return old_value + gamma * (full_value - old_value)

            def one(z, old_ll, particle, group):
                root = jax.random.fold_in(key, particle)
                zeros = jnp.zeros((1 + arms) * nt, z.dtype)
                zero_bad = jnp.int64(0)

                def run(_):
                    def step(i, state):
                        z, h, current_ll, counts, valid_state, bad = state
                        sk = jax.random.fold_in(root, i)
                        for t, cols in enumerate(form.by_type):
                            if t in base.frozen_blocks:
                                continue
                            nk = jax.random.fold_in(sk, 2 * t)
                            uk = jax.random.fold_in(sk, 2 * t + 1)
                            eps = jax.random.normal(nk, (len(cols),), z.dtype)
                            step_size = beta[group, t]
                            if arms:
                                arm = ((particle % p) + i) % arms
                                probe = jnp.asarray(probe_widths, dtype=z.dtype)[arm]
                                step_size = jnp.where(i < arms, probe, step_size)
                            new = jnp.sqrt(1.0 - step_size ** 2) * z[cols] + step_size * eps
                            proposal = z.at[cols].set(new)
                            hp = form.forward(proposal, data, h, base._dirty[t])
                            lp = evaluate(hp)
                            finite = jnp.isfinite(lp) & jnp.all(jnp.isfinite(hp))
                            if target_trial:
                                finite = (finite & jnp.all(jnp.isfinite(proposal))
                                          & jnp.isfinite(lp - current_ll))
                            bad = bad + (~finite).astype(bad.dtype)
                            take = jnp.log(jax.random.uniform(uk, (), dtype=z.dtype)) < lp - current_ll
                            take = finite & take
                            if arms:
                                def record_probe(accumulated):
                                    live_cols = data[1][cols]
                                    difference = jnp.where(live_cols, new - z[cols], 0.0)
                                    jump = jnp.sum(difference ** 2) / jnp.maximum(
                                        1, jnp.sum(live_cols))
                                    index = (1 + arm) * nt + t
                                    return accumulated.at[index].add(
                                        jnp.where(take, jump, 0.0))

                                counts = jax.lax.cond(i < arms, record_probe,
                                                      lambda value: value, counts)
                            z = jnp.where(take, proposal, z)
                            h = jnp.where(take, hp, h)
                            current_ll = jnp.where(take, lp, current_ll)
                            counts = counts.at[t].add(take & (i >= nsteps - seglen))
                        rk = jax.random.fold_in(sk, 2 * base.n_pcn_blocks)
                        z, _ = form.refresh(z, h, data, rk, idx, unique)
                        h = form.forward(z, data)
                        value = evaluate(h)
                        valid_state = valid_state & jnp.all(jnp.isfinite(h)) & jnp.isfinite(value)
                        if target_trial:
                            valid_state = valid_state & jnp.all(jnp.isfinite(z))
                        return z, h, value, counts, valid_state, bad

                    h0 = form.forward(z, data)
                    value = evaluate(h0)
                    valid = jnp.all(jnp.isfinite(h0)) & jnp.isfinite(value)
                    init = (z, h0, value, zeros, valid, zero_bad)
                    z1, h1, ll1, count, ok, bad = jax.lax.fori_loop(0, nsteps, step, init)
                    result = (z1, jnp.where(ok, ll1, jnp.nan), count, bad)
                    return (*result, h1) if trace else result

                def idle(_):
                    result = (z, old_ll, zeros, zero_bad)
                    return (*result, jnp.zeros_like(z)) if trace else result

                return jax.lax.cond(moving[group], run, idle, None)

            outputs = batches(base.local_particles, chunk, one, x, carried, ids, island)
            out, ll1, counts, bad = outputs[:4]
            agg = jnp.zeros_like(beta).at[island].add(counts[:, :nt])
            acc = jax.lax.psum(agg, "device") / (p * seglen)
            by_island = jnp.zeros(k, dtype=bad.dtype).at[island].add(bad)
            result = (out, ll1, beta, acc, jax.lax.psum(by_island, "device"))
            if arms:
                per_particle = counts[:, nt:].reshape(base.local_particles, arms, nt)
                sums = jnp.zeros((k, arms, nt), dtype=x.dtype).at[island].add(per_particle)
                result += (jax.lax.psum(sums, "device") / p,)
            return (*result, outputs[4]) if trace else result

        return jax.pmap(local, axis_name="device", devices=base.devices,
                        in_axes=(0, 0, 0, None, None, None, None, None, None))


ROOT_SLICE_LIMIT = 8


def slice_one(z, h, value, cols, key, evaluate, limit=ROOT_SLICE_LIMIT):
    """1 粒子・1 型。全棄却時には (z, h, value) の三つを保持する。"""
    normal, height, angle, search = jax.random.split(key, 4)
    direction = jax.random.normal(normal, (len(cols),), dtype=z.dtype)
    level = value - jax.random.exponential(height, (), dtype=z.dtype)
    period = 2.0 * jnp.pi
    first = period * jax.random.uniform(angle, (), dtype=z.dtype)
    start = (jnp.int32(0), first, first - period, first,
             jnp.bool_(False), jnp.int32(0), z, h, value)

    def pending(state):
        count, _, _, _, accepted, bad, *_ = state
        return (count < limit) & ~accepted & (bad == 0)

    def try_angle(state):
        count, theta, lo, hi, _, _, _, _, _ = state
        new = z[cols] * jnp.cos(theta) + direction * jnp.sin(theta)
        proposal = z.at[cols].set(new)
        hp, lp = evaluate(proposal)
        finite = (jnp.isfinite(level) & jnp.isfinite(lp)
                  & jnp.all(jnp.isfinite(proposal)) & jnp.all(jnp.isfinite(hp)))
        take = finite & (lp >= level)
        lo = jnp.where(theta < 0, theta, lo)
        hi = jnp.where(theta >= 0, theta, hi)
        u = jax.random.uniform(jax.random.fold_in(search, count), (), dtype=z.dtype)
        return (count + 1, lo + (hi - lo) * u, lo, hi, take,
                (~finite).astype(jnp.int32), jnp.where(take, proposal, z),
                jnp.where(take, hp, h), jnp.where(take, lp, value))

    count, _, _, _, take, bad, out, hp, lp = jax.lax.while_loop(
        pending, try_angle, start)
    return out, hp, lp, count, take, bad


def root_slice_pass(view, x, carried, keys, obs, moving):
    eng, entry = view.engine, view.entry
    form = entry.form
    base = eng.base
    k = len(moving)
    p = base.n_particles // k
    roots = tuple(sorted(eng.roots))
    cap = len(obs[0])
    chunk = eng.chunk(form.max_type, cap)
    cache_key = ("o45_root_slice", form.widths, k, cap, roots, ROOT_SLICE_LIMIT)

    def build():
        likelihood = eng.likelihood(cap)

        def local(states, old_values, device_key, idx, y, active, mask, data):
            offset = jax.lax.axis_index("device") * base.local_particles
            ids = offset + jnp.arange(base.local_particles)

            def one(z, old, particle):
                zeros = jnp.zeros((len(roots), 5), dtype=z.dtype)

                def move(_):
                    h = form.forward(z, data)
                    initial = likelihood(h[idx][None, :], y, active)[0]
                    value = initial
                    state = z
                    stats = zeros
                    key = jax.random.fold_in(
                        jax.random.fold_in(device_key, particle), 0x45350001)
                    for j, t in enumerate(roots):
                        cols = form.by_type[t]
                        previous = state[cols]

                        def evaluate(candidate):
                            hp = form.forward(candidate, data, h, base._dirty[t])
                            return hp, likelihood(hp[idx][None, :], y, active)[0]

                        state, h, value, tries, take, bad = slice_one(
                            state, h, value, cols, jax.random.fold_in(key, t), evaluate)
                        jump = jnp.mean((state[cols] - previous) ** 2)
                        stats = stats.at[j].set(jnp.stack(
                            (jnp.ones_like(jump), tries, take, bad, jump)))
                    return state, initial, value, stats

                return jax.lax.cond(mask[particle // p], move,
                                    lambda _: (z, old, old, zeros), None)

            out, first, last, stats = batches(
                base.local_particles, chunk, one, states, old_values, ids)
            sums = jnp.zeros((k, len(roots), 5), dtype=x.dtype)
            sums = sums.at[ids // p].add(stats)
            return out, first, last, jax.lax.psum(sums, "device")

        return jax.pmap(local, axis_name="device", devices=base.devices,
                        in_axes=(0, 0, 0, None, None, None, None, None))

    fn = eng.compiled(cache_key, build)
    out, first, last, sums = fn(x, carried, keys, *obs, moving, entry.data)
    sums = np.asarray(sums)[0]
    if not np.isfinite(sums).all():
        raise NumericalError("nonfinite_state", "根のスライス統計が非有限")
    bad = sums[:, :, 3].sum(axis=1).astype(np.int64)
    view.nonfinite_proposals = bad.tolist()
    if bad.any():
        raise NumericalError("nonfinite_proposal", f"根の非有限提案の島別件数 {bad.tolist()}")
    first_check = checked_pair("move_internal", view, first, carried,
                               MOVE_INTERNAL_BUDGET, {"input": (entry, x)}, k)
    saved = view.loglik(out, *obs)
    last_check = checked_pair("move_internal", view, saved, last,
                              MOVE_INTERNAL_BUDGET, {"returned": (entry, out)}, k)
    record = dict(type_index=list(roots), limit=ROOT_SLICE_LIMIT,
                  fields=["updates", "tries", "accepted", "nonfinite", "sum_msjd"],
                  sums=sums.tolist(), input_check=first_check, output_check=last_check)
    return out, saved, record


def host_terminal(base, h, y):
    spec = base.library_spec
    distance = (h[:, None] - h[None, :]) / spec.terminal_lengthscale
    cov = spec.amplitude ** 2 * np.exp(-0.5 * distance ** 2)
    cov.flat[::len(h) + 1] += base._noise_variance + base._jitter_const
    lower = np.linalg.cholesky(cov)
    solved = np.linalg.solve(lower, y)
    value = -0.5 * (solved @ solved + 2 * np.log(np.diag(lower)).sum()
                    + len(h) * np.log(2 * np.pi))
    if not np.isfinite(value):
        raise FloatingPointError("ホスト終端尤度が非有限")
    return float(value)


def block_motion(view, before, after, moving):
    left = view.host_particles(before)
    right = view.host_particles(after)
    p = view.n_particles // len(moving)
    groups = []
    for group in np.flatnonzero(moving):
        rows = slice(int(group) * p, (int(group) + 1) * p)
        blocks = []
        for t, cols in enumerate(view.entry.form.by_type):
            cols = cols[view.entry.ids[cols] >= 0]
            if not len(cols):
                continue
            delta = right[rows][:, cols] - left[rows][:, cols]
            msjd = float(np.mean(delta * delta))
            if not np.isfinite(msjd):
                raise FloatingPointError("平均二乗移動距離が非有限")
            blocks.append(dict(type_index=t, type_name=view.graph.types[t].name,
                               live_width=int(len(cols)), msjd=msjd,
                               changed_fraction=float(np.mean(np.any(delta != 0, axis=1)))))
        groups.append(dict(island=int(group), particles=p, blocks=blocks))
    return groups


class View:
    def __init__(self, engine, entry):
        self.engine = engine
        self.entry = entry
        self.grid_size = self.n_candidates = entry.form.size
        self._o19_functions = {}
        self._audit_call = None
        self._k = 1
        self.nonfinite_proposals = []
        self.stop_on_nonfinite_proposal = False

    def __getattr__(self, name):
        return getattr(self.engine.base, name)

    def initialise(self, seed):
        keys = jax.random.split(jax.random.PRNGKey(seed), self.n_devices)
        size = self.grid_size
        local = self.local_particles

        def build():
            return jax.pmap(lambda k: jax.random.normal(k, (local, size), jnp.float64),
                            devices=self.devices)

        fn = self.engine.compiled(("initial", size), build)
        return fn(keys).block_until_ready()

    def host_particles(self, x):
        return np.asarray(x).reshape(self.n_particles, self.grid_size)

    def shard_particles(self, x):
        return jax.device_put(
            np.asarray(x).reshape(self.n_devices, self.local_particles, self.grid_size),
            self.particle_sharding,
        )

    def loglik(self, x, idx, y, active):
        eng = self.engine
        f = self.entry.form
        cap = len(idx)
        fn = eng.compiled(("ll", f.widths, cap), lambda: eng.ll_program(f, cap))
        return fn(x, self.entry.data, idx, y, active).block_until_ready()

    def bind_move(self, k, cap, fixed):
        self._k = k
        key = ("move", k, cap, fixed)
        if key not in self._o19_functions:
            eng = self.engine
            f = self.entry.form
            fn = eng.compiled(("pcn", f.widths, k, cap), lambda: eng.move_program(f, k, cap))
            data = self.entry.data

            def call(x, carried, keys, idx, y, active, beta, moving):
                self.last_joint = None
                self.last_root_slice = None
                if getattr(eng, "o45_root_slice", False):
                    x, carried, self.last_root_slice = root_slice_pass(
                        self, x, carried, keys, (idx, y, active), moving)
                if getattr(eng, "o38", False):
                    from . import o38_move
                    x, carried, self.last_joint = o38_move.apply(
                        self, x, carried, keys, (idx, y, active), moving, 1.0)
                args = (x, carried, keys, idx, y, active, beta, moving)
                self._audit_call = None
                result = fn(*args, data)
                # psum の結果は全デバイスに複製される。
                self.nonfinite_proposals = np.asarray(result[4])[0].tolist()
                if not np.isfinite(np.asarray(result[1])).all():
                    saved = self.loglik(result[0], idx, y, active)
                    check = _difference(self, saved, result[1], MOVE_INTERNAL_BUDGET)
                    err = MoveLikelihoodError(self.entry, result[0], check, k)
                    err.category = "nonfinite_state"
                    particle = check["worst_abs"]["particle"]
                    err.states["move_input"] = witness(self.entry, x, particle)
                    err.check.update(keys=np.asarray(keys).tolist(),
                                     beta=np.asarray(beta).tolist(),
                                     moving=np.asarray(moving).tolist())
                    raise err
                if self.stop_on_nonfinite_proposal and any(self.nonfinite_proposals):
                    raise NumericalError("nonfinite_proposal",
                                         f"非有限提案の島別件数: {self.nonfinite_proposals}")
                if eng.audit_rounds and int(np.sum(active)) in eng.audit_rounds:
                    self._audit_call = (result[0], args)
                observer = getattr(eng, "move_observer", None)
                if observer is not None:
                    observer(self, x, result[0], moving)
                if getattr(eng, "target_width_trial", False):
                    from . import o41_target
                    selected, self.last_width_trial = o41_target.decide(
                        np.asarray(result[5])[0], beta, moving,
                        sweeps=eng.base.pcn_steps)
                    # IslandSystem.assimilate はデバイス軸の先頭を取り、
                    # この配列を次回の core.beta として確定する。
                    steps = np.broadcast_to(selected, result[2].shape).copy()
                    return result[0], result[1], steps, result[3]
                return result[:4]

            self._o19_functions[key] = call
        return self._o19_functions[key]

    def _path_audit(self, x, args, sample):
        before, carried, keys, idx, y, active, beta, moving = args
        eng, form = self.engine, self.entry.form
        particle = sample["particle"]
        k = len(moving)
        group = particle // (self.n_particles // k)
        result = dict(particle=particle, island=group)
        if not bool(moving[group]):
            return dict(result, status="island_did_not_move")
        device, row = divmod(particle, self.local_particles)
        cap = len(idx)
        move = eng.compiled(("audit_pcn", form.widths, k, cap),
                            lambda: eng.move_program(form, k, cap, trace=True))
        evaluate = eng.compiled(("audit_ll", form.widths, cap),
                                lambda: eng.ll_program(form, cap, trace=True))
        traced = move(*args, self.entry.data)
        # 幅測定を有効にした核では、物理値の直前に測定結果が1個入る。
        replay_x, replay_m, replay_hm = traced[0], traced[1], traced[-1]
        replay_c, replay_hc = evaluate(x, self.entry.data, idx, y, active)

        def same_bits(a, b):
            a, b = np.asarray(a), np.asarray(b)
            return (a.dtype == b.dtype == np.float64 and a.shape == b.shape
                    and a.tobytes() == b.tobytes())

        m, c = sample["right"], sample["left"]
        matches = dict(z=same_bits(replay_x[device, row], x[device, row]),
                       m=same_bits(replay_m[device, row], m),
                       c=same_bits(replay_c[device, row], c))
        result["bitwise_match"] = matches
        if not all(matches.values()):
            return dict(result, status="replay_mismatch")
        hm, hc = np.asarray(replay_hm[device, row]), np.asarray(replay_hc[device, row])
        live = self.entry.ids >= 0
        if not (np.isfinite(hm[live]).all() and np.isfinite(hc[live]).all()):
            raise FloatingPointError("再計算の物理点が非有限")
        active_rows = np.asarray(active) > 0.5
        obs_cols, obs_y = np.asarray(idx)[active_rows], np.asarray(y)[active_rows]
        tm = host_terminal(self, hm[obs_cols], obs_y)
        tc = host_terminal(self, hc[obs_cols], obs_y)
        sections = []
        for j, sl in enumerate(form.sections):
            cols = np.flatnonzero(live[sl]) + sl.start
            if not len(cols):
                continue
            pos = int(cols[np.argmax(np.abs(hm[cols] - hc[cols]))])
            t = self.graph.schedule[j].type_idx
            sections.append(dict(stage=j, type_index=t, type_name=self.graph.types[t].name,
                                 live_width=int(len(cols)), physical_id=int(self.entry.ids[pos]),
                                 max_abs_h=float(abs(hm[pos] - hc[pos]))))
        return dict(result, status="matched", active_rows=len(obs_cols),
                    chunk=min(self.local_particles, eng.chunk(form.max_type, cap)),
                    obs_capacity=cap, widths=list(form.widths),
                    m_minus_c=m-c, m_minus_host_at_hm=m-tm,
                    host_at_hm_minus_host_at_hc=tm-tc, host_at_hc_minus_c=tc-c,
                    host_at_hm=tm, host_at_hc=tc,
                    max_abs_h_obs=float(np.max(np.abs(hm[obs_cols] - hc[obs_cols]))),
                    h_move_obs=hm[obs_cols].tolist(), h_saved_obs=hc[obs_cols].tolist(),
                    sections=sections)

    def finish_move(self, x, internal, obs):
        pending, self._audit_call = self._audit_call, None
        saved = self.loglik(x, *obs)
        check = _difference(self, saved, internal, MOVE_INTERNAL_BUDGET)
        if comparison_failed("move_internal", check):
            raise MoveLikelihoodError(self.entry, x, check, self._k)
        if pending is not None:
            expected_x, args = pending
            if expected_x is not x:
                check["path_audit"] = dict(status="unmatched_call")
            else:
                try:
                    check["block_motion"] = block_motion(self, args[0], x, args[-1])
                    check["path_audit"] = self._path_audit(x, args, check["worst_abs"])
                except Exception as error:
                    check["path_audit"] = dict(status="audit_error",
                                               error_type=type(error).__name__,
                                               message=str(error))
        return saved, check


def _obs(backend, cells, ys):
    return padded_observations_u15(cells, np.zeros(backend.n_candidates),
                                   n_max=backend.n_max_for(len(cells)),
                                   observed_y=np.asarray(ys, np.float64))


class System(rd.ref.ReducedSystem):
    def __init__(self, base, seed, n_initial, ess_fraction, options, *,
                 engine=None, targets=None, production=False):
        if options.island_beta != "per-island":
            raise ValueError("島別の固定幅を要する")
        self.b = base
        self.observed = []
        self.targets = islands.target_cells(base) if targets is None else np.asarray(targets)
        self.production = production
        self.stop_on_nonfinite_proposal = getattr(options, "stop_on_nonfinite_proposal", False)
        self.engine = eng = Engine(base, options.slot_width) if engine is None else engine
        if eng.base is not base:
            raise ValueError("縮約エンジンと全幅設計が異なる")
        self.entry = eng.entry(eng.cat.initial_key(1))
        self.core = islands.IslandSystem(self.entry.backend, seed, n_initial, ess_fraction,
                                         options, cells=None)
        self.k = self.core.k
        self.core.group_move = True
        self.core.beta = np.full((self.k, base.n_pcn_blocks), 0.30)
        self.completion = eng.transfer(self.entry, eng.full, public=True)
        self.latent = self.completion(self.core.latent, self.seed_for(0, 22))

    def seed_for(self, n, purpose):
        return rd.ref.derive_stream_seed(self.core.seed, self.core.n_initial, n, purpose)

    def assimilate(self, cell, y, *, beta=None, proposal_counts=None):
        tick = perf_counter()
        eng = self.engine
        cell, y = int(cell), float(y)
        if not np.isfinite(y):
            raise NumericalError("nonfinite_state", "非有限の観測値")
        key = eng.cat.next_key(self.entry.cells, cell, 1)
        changed = key != self.entry.cells
        n = len(self.observed) + 1
        entry, core, complete = self.entry, copy(self.core), self.completion
        if beta is not None:
            beta = np.asarray(beta, np.float64)
            if (beta.shape != (self.b.n_pcn_blocks,) or not np.isfinite(beta).all()
                    or np.any(beta <= 0) or np.any(beta > 1)):
                raise ValueError("型別の pCN 幅が不正")
            core.beta = np.broadcast_to(beta, core.beta.shape).copy()
        beta_used = core.beta.copy()
        phases = {}
        checks = dict(prefix=None, full=None, carried=None, move_internal=None)
        if changed:
            entry, phases["build"] = rd.measured(eng.entry, key)

            def transport():
                return eng.transfer(self.entry, entry)(core.latent, self.seed_for(n, 21))

            core.latent, phases["transfer"] = rd.measured(transport)
            core.observed = [entry.local[c] for c in self.observed]
            core.b = entry.backend
            complete = None
            if self.production and self.observed:
                def prefix():
                    return checked_pair(
                        "prefix", self.b,
                        self.entry.backend.loglik(self.core.latent, *self.core.padded()),
                        entry.backend.loglik(core.latent, *core.padded()), PAIR_BUDGET,
                        dict(old=(self.entry, self.core.latent), new=(entry, core.latent)),
                        self.k)
                checks["prefix"], phases["prefix"] = rd.measured(prefix)
        cap = entry.backend.n_max_for(n)

        def update():
            view = entry.backend
            view.nonfinite_proposals = [0] * self.k
            view.stop_on_nonfinite_proposal = self.stop_on_nonfinite_proposal
            try:
                if getattr(eng, "increment_tempering", False):
                    from . import o43_increment
                    return o43_increment.assimilate(core, entry.local[cell], y)
                view.bind_move(self.k, cap, core.fixed)
                return core.assimilate(entry.local[cell], y)
            finally:
                if proposal_counts is not None:
                    proposal_counts[:] = view.nonfinite_proposals

        rec, phases["smc"] = rd.measured(update)
        rec["island_nonfinite_proposals"] = entry.backend.nonfinite_proposals.copy()
        increment_tempering = getattr(eng, "increment_tempering", False)
        if increment_tempering:
            checks["move_internal"] = rec.pop("o43_worst_check")
        elif getattr(eng, "target_width_trial", False):
            rec["width_trial"] = (entry.backend.last_width_trial
                                  if rec["n_moved_islands"] else None)
        if getattr(eng, "o45_root_slice", False):
            rec["root_slice"] = (entry.backend.last_root_slice
                                 if rec["n_moved_islands"] else None)
        if getattr(eng, "o38", False):
            rec["joint_move"] = (entry.backend.last_joint if rec["n_moved_islands"] else None)
        if rec["n_moved_islands"] and not increment_tempering:
            def finish():
                saved, check = entry.backend.finish_move(core.latent, core.ll, core.padded())
                core.ll = particle_values(saved, entry.backend)
                return check

            checks["move_internal"], phases["carry_recompute"] = rd.measured(finish)
            rec["rejuv_seconds"] += phases["carry_recompute"]["wall_seconds"]

        def predict():
            plan = complete if complete is not None else eng.transfer(entry, eng.full, public=True)
            return plan, plan(core.latent, self.seed_for(n, 22))

        (complete, full), phases["completion"] = rd.measured(predict)
        pending = copy(self)
        pending.entry, pending.core = entry, core
        pending.completion, pending.latent = complete, full
        pending.observed = self.observed + [cell]
        if self.production:
            def verify():
                reduced = entry.backend.loglik(core.latent, *core.padded())
                internal = (entry, core.latent)
                full_ll = self.b.loglik(full, *pending.padded())
                checks["full"] = checked_pair(
                    "full", self.b, full_ll, reduced, PAIR_BUDGET,
                    dict(public=(eng.cat.full, full), reduced=internal), self.k)
                checks["carried"] = checked_pair(
                    "carried", self.b, reduced, core.ll, CARRY_BUDGET,
                    dict(reduced=internal), self.k)
            _, phases["verify"] = rd.measured(verify)
        else:
            islands.record_moments(pending, rec, self.k, self.targets)

        rec.update(cell=cell, local_cell=entry.local[cell], library_changed=changed,
                   slot_widths=entry.form.widths, live_widths=tuple(map(len, entry.groups)),
                   timing_by_phase=phases, beta_used=beta_used.tolist(), checks=checks,
                   move_internal_check=checks["move_internal"],
                   fixed_step_size=(float(beta_used.flat[0])
                                    if np.all(beta_used == beta_used.flat[0]) else None))
        self.__dict__.update(vars(pending))
        rec["assim_seconds"] = perf_counter() - tick
        return rec


def make_system(backend, inference_seed, n_initial, ess_fraction, options):
    return System(backend, inference_seed, n_initial, ess_fraction, options)
