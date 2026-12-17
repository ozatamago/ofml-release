"""親閉包を持つ縮約設計間の条件付き移行をデバイス上で実行する。"""
from __future__ import annotations

import gc
from copy import copy
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.linalg import solve_triangular

from . import reduced_library as ref
from .observed_geometry import Layout, require_finite

measured = ref.measured
check_compile_clock = ref.check_compile_clock
transfer_numpy = ref.transfer


class Catalog(ref.Catalog):
    """一つの利用者が所有する、全幅と二つの縮約設計の保持領域。"""

    def reset(self):
        self.current = None
        self.previous = None
        self._retain()

    def _retain(self):
        self.entries = {
            e.cells: e for e in (self.full, self.previous, self.current)
            if e is not None
        }

    def prepare(self, key):
        if self.current is not None and self.current.cells == key:
            return self.current
        cached = self.entries.get(key)
        had_previous = self.previous is not None
        self.previous = None
        self._retain()
        if had_previous:
            gc.collect()
        if cached is not None:
            self.entries[key] = cached
            return cached
        return super().entry(key)

    def commit(self, entry):
        if entry is not self.current:
            self.previous, self.current = self.current, entry
        self._retain()

    def cancel(self):
        self._retain()

    def entry(self, key):
        """単独の設計取得。SMC 更新は prepare と commit の間で検査する。"""
        entry = self.prepare(key)
        self.commit(entry)
        return entry

    def __init__(self, base):
        super().__init__(base)
        self.reset()


def catalog_for(base):
    template = getattr(base, "_o12_geometry_catalog", None)
    if template is None:
        template = Catalog(base)
        base._o12_geometry_catalog = template
    catalog = copy(template)
    catalog.reset()
    return catalog


def particle_noise(seed, particle_ids, width):
    """各行は (32 bit の役割別 seed, 全体粒子番号) によって決まる。"""
    root = jax.random.key(seed, impl="threefry2x32")

    def draw(i):
        key = jax.random.fold_in(root, i)
        return jax.random.normal(key, (width,), dtype=jnp.float64)

    return jax.vmap(draw)(particle_ids)


def _cov(layout, values, t, left, right):
    parents = layout.inputs[t]
    ty = layout.geometry.graph.types[t]
    distance = None
    for d in range(ty.arity):
        a = values[parents[left, d]]
        b = values[parents[right, d]]
        term = ((a[:, None] - b[None, :]) / ty.lengthscale) ** 2
        distance = term if distance is None else distance + term
    return ty.amplitude ** 2 * jnp.exp(-0.5 * distance)


def _diagonal_block(layout, values, t, rows):
    k = _cov(layout, values, t, rows, rows)
    return k + layout.geometry.b._jitter_const * jnp.eye(k.shape[0], dtype=k.dtype)


def _lower(k):
    return jax.lax.linalg.cholesky(k, symmetrize_input=False)


def _particle_transform(src, dst):
    geo = src.geometry
    extra = tuple(q for q in geo.schedule if q in dst.position and q not in src.position)
    bridge = Layout(geo, (*src.ids, *extra))
    order = np.asarray([bridge.position[q] for q in dst.ids], dtype=np.int32)
    same = tuple(
        tuple(bridge.ids[j] for j in a) == tuple(dst.ids[j] for j in b)
        for a, b in zip(bridge.columns, dst.columns, strict=True)
    )
    for t in geo.root_factor:
        if not same[t]:
            raise ValueError("層 1 の点順が異なる")
    steps = src.steps(0) + bridge.steps(len(src.ids))

    def one(x, noise):
        white = jnp.concatenate((x, noise))
        ok = jnp.all(jnp.isfinite(white))
        if src.ids == dst.ids:
            return x, ok

        values = jnp.zeros_like(white)
        factors = {}
        for t, start, end in steps:
            cols = bridge.columns[t]
            rows = slice(start, end)
            if t in geo.root_factor:
                f = jnp.asarray(geo.root_factor[t][rows, :end]) @ white[cols[:end]]
            else:
                schur = _diagonal_block(bridge, values, t, rows)
                if start:
                    prev = factors[t]
                    cross = _cov(bridge, values, t, slice(0, start), rows)
                    v = solve_triangular(prev, cross, lower=True)
                    schur = schur - v.T @ v
                diag = _lower(schur)
                ok = ok & jnp.all(jnp.isfinite(schur)) & jnp.all(jnp.isfinite(diag))
                if start:
                    bottom = jnp.concatenate((v.T, diag), axis=1)
                    if end < bridge.counts[t]:
                        top = jnp.pad(prev, ((0, 0), (0, end - start)))
                        factors[t] = jnp.concatenate((top, bottom), axis=0)
                else:
                    bottom = diag
                    if end < bridge.counts[t]:
                        factors[t] = diag
                f = bottom @ white[cols[:end]]
            ok = ok & jnp.all(jnp.isfinite(f))
            values = values.at[cols[rows]].set(f)

        ordered = values[order]
        out = jnp.zeros_like(ordered)
        for t, cols in enumerate(dst.columns):
            if same[t]:
                xi = white[bridge.columns[t]]
            else:
                gram = _diagonal_block(dst, ordered, t, slice(None))
                lower = _lower(gram)
                ok = ok & jnp.all(jnp.isfinite(gram)) & jnp.all(jnp.isfinite(lower))
                xi = solve_triangular(lower, ordered[cols], lower=True)
            out = out.at[cols].set(xi)
        return out, ok & jnp.all(jnp.isfinite(out))

    return one, len(extra)


class DeviceTransfer:
    """一つの設計対に対する写像。seed は実行時引数である。"""

    def __init__(self, old, new, chunk=None, *, supplied_noise=False):
        a, b = old.backend, new.backend
        src, dst = old.layout, new.layout
        if not jax.config.jax_enable_x64:
            raise RuntimeError("移行には JAX x64 を要する")
        if src.geometry is not dst.geometry:
            raise ValueError("全幅設計が異なる")
        if not src.position.keys() <= dst.position.keys():
            raise ValueError("移行先が旧点を欠く")
        if tuple(a.devices) != tuple(b.devices) or a.n_particles != b.n_particles:
            raise ValueError("粒子配置が異なる")
        if a.n_particles > 2**32:
            raise ValueError("32 bit の全体粒子番号の範囲を超える")

        local = a.local_particles
        if chunk is None:
            chunk = next(dst.chunks(local)).stop
        if int(chunk) < 1:
            raise ValueError("チャンク幅は正でなければならない")
        self.chunk = width = min(local, int(chunk))
        self.in_shape = (a.n_devices, local, a.grid_size)
        self.sharding = b.particle_sharding
        self.supplied_noise = supplied_noise
        self.where = f"移行 {src.counts} -> {dst.counts}"
        one, self.extra = _particle_transform(src, dst)
        extra = self.extra
        count = (local + width - 1) // width

        def per_device(latent, seed, supplied):
            device_index = jax.lax.axis_index("device")
            offsets = jnp.arange(width, dtype=jnp.int32)

            def process(k):
                rows = jnp.minimum(k * width + offsets, local - 1)
                ids = device_index.astype(jnp.uint32) * np.uint32(local) + rows.astype(jnp.uint32)
                if supplied_noise:
                    eps = supplied[rows]
                else:
                    eps = particle_noise(seed, ids, extra)
                result, valid = jax.vmap(one)(latent[rows], eps)
                return result, jnp.all(valid)

            blocks, valid = jax.lax.map(process, jnp.arange(count, dtype=jnp.int32))
            return blocks.reshape(count * width, b.grid_size)[:local], jnp.all(valid)

        self.fn = jax.pmap(
            per_device, devices=b.devices, axis_name="device",
            in_axes=(0, None, 0 if supplied_noise else None),
        )

    def __call__(self, latent, seed, noise=None):
        if latent.shape != self.in_shape or latent.dtype != np.float64:
            raise ValueError("移行元の形状または dtype が異なる")
        if self.supplied_noise:
            if noise is None or noise.shape != (*self.in_shape[:2], self.extra):
                raise ValueError("指定した白色乱数の形状が異なる")
            if noise.dtype != np.float64:
                raise ValueError("白色乱数には float64 を要する")
        elif noise is not None:
            raise ValueError("通常の移行に外部乱数を指定した")
        out, valid = self.fn(latent, np.uint32(seed), noise)
        if not np.asarray(valid).all():
            raise FloatingPointError(f"{self.where}で非有限値を検出した")
        return jax.device_put(out, self.sharding).block_until_ready()


def transfer(old, new, latent, rng):
    """O11 テストの呼出し規約。通常の SMC は役割別 seed を直接渡す。"""
    seed = rng.integers(0, 2**32, dtype=np.uint32)
    return DeviceTransfer(old, new)(latent, seed)


class ReducedSystem(ref.ReducedSystem):
    def __init__(self, base, seed, n_initial, ess_fraction, pad=1, beta0=0.30):
        self.b = base
        self.pad = int(pad)
        self.catalog = catalog_for(base)
        self.observed = []

        def initialise():
            entry = self.catalog.entry(self.catalog.initial_key(self.pad))
            core = ref.TL.SmcSystem(entry.backend, seed, n_initial, ess_fraction, beta0)
            return entry, core

        (self.entry, self.core), setup = measured(initialise)
        (self.completion, self.latent), timing = measured(
            self._predict, self.entry, self.core, None
        )
        self.initial_timing = dict(setup=setup, completion=timing)

    @staticmethod
    def _seed(core, n, purpose):
        return ref.derive_stream_seed(core.seed, core.n_initial, n, purpose=purpose)

    def _predict(self, entry, core, plan):
        if plan is None:
            plan = DeviceTransfer(entry, self.catalog.full)
        seed = self._seed(core, len(core.observed), 22)
        return plan, plan(core.latent, seed)

    def assimilate(self, cell, y):
        start = perf_counter()
        cell, y = int(cell), float(y)
        if not np.isfinite(y):
            raise FloatingPointError("観測値が非有限である")
        cat = self.catalog
        key = cat.next_key(self.entry.cells, cell, self.pad)
        changed = key != self.entry.cells
        entry = self.entry
        core = copy(self.core)
        core.ys = core.ys.copy()
        core.observed = core.observed.copy()
        phases = {}
        saved_diag = (entry.backend.last_assim_diag, entry.backend.last_mixing_diag)
        try:
            if changed:
                entry, phases["build"] = measured(cat.prepare, key)

                def move():
                    plan = DeviceTransfer(self.entry, entry)
                    seed = self._seed(core, len(self.observed) + 1, 21)
                    return plan(core.latent, seed)

                core.latent, phases["transfer"] = measured(move)
                core.b = entry.backend
                core.observed = [entry.local[c] for c in self.observed]

            rec, phases["smc"] = measured(core.assimilate, entry.local[cell], y)
            require_finite(core.ll, "取り込み後の対数尤度")
            require_finite(core.logw, "取り込み後の対数重み")
            require_finite(core.beta, "取り込み後の beta")
            if core.b.mixing_diagnostics:
                require_finite(rec["ess_pre_over_P"], "再標本化前の ESS/P")
            (completion, full), phases["completion"] = measured(
                self._predict, entry, core, None if changed else self.completion
            )

            def exclusive(name):
                p = phases.get(name)
                return 0.0 if p is None else p["wall_seconds"] - p["jit_compile_seconds"]

            rec.update(
                cell=cell, local_cell=entry.local[cell], library_changed=changed,
                retained_targets=len(cat.target_set.intersection(key)),
                retained_points_by_type={
                    ty.name: n for ty, n in zip(
                        self.b.graph.types, entry.layout.counts, strict=True
                    )
                },
                jit_compile_seconds=sum(p["jit_compile_seconds"] for p in phases.values()),
                library_build_seconds=exclusive("build"),
                library_transfer_seconds=exclusive("transfer"),
                completion_reencode_seconds=exclusive("completion"),
                timing_by_phase=phases, assim_seconds=perf_counter() - start,
            )
            if not self.observed:
                rec["before_first_assimilation"] = self.initial_timing
        except Exception:
            cat.cancel()
            self.entry.backend.last_assim_diag, self.entry.backend.last_mixing_diag = saved_diag
            raise

        cat.commit(entry)
        self.entry, self.core, self.completion, self.latent = entry, core, completion, full
        self.observed.append(cell)
        return rec


def add_arguments(parser):
    parser.add_argument("--reduced-pad", type=ref._positive, default=1)


def make_system(backend, inference_seed, n_initial, ess_fraction, options):
    return ReducedSystem(
        backend, inference_seed, n_initial, ess_fraction, options.reduced_pad
    )
