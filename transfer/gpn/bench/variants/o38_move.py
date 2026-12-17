"""島内の相補的な半集団を使う、白色化全型座標の方向別 pCN。"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from . import reduced_slots as S


SCALES = (0.35, 0.90, 0.35, 0.90)


def line_step(z, direction, width, noise):
    old = jnp.dot(direction, z)
    new = jnp.sqrt(1.0 - width * width) * old + width * noise
    return z + (new - old) * direction


def program(engine, form, k, cap):
    base = engine.base
    if base.n_devices != 1 or base.n_particles % k:
        raise ValueError("O38 は単一デバイス上の等粒子数の島を要する")
    p = base.n_particles // k
    ll = engine.likelihood(cap)
    chunk = engine.chunk(form.max_type, cap)
    types = tuple(form.by_type)
    allowed = np.ones(form.size, dtype=bool)
    for t in base.frozen_blocks:
        allowed[types[t]] = False

    def local(x, current, key, idx, y, active, moving, power, data):
        initial = x
        stats = jnp.zeros((k, 4), dtype=jnp.int64)
        live = data[1] & jnp.asarray(allowed)
        scales = jnp.asarray(SCALES, dtype=x.dtype)
        root = jax.random.fold_in(key, 0x4F33384A)

        def sweep(step, state):
            x, current, stats = state
            step_key = jax.random.fold_in(root, step)
            for parity in (0, 1):
                own = np.arange(parity, p, 2, dtype=np.int32)
                other = np.arange(1 - parity, p, 2, dtype=np.int32)
                if not len(own):
                    continue
                rows = (np.arange(k, dtype=np.int32)[:, None] * p + own).ravel()
                donors = jnp.asarray(other)
                pool = x

                def one(row):
                    group = row // p
                    z = pool[row]
                    old_ll = current[row]

                    def propose(_):
                        key_row = jax.random.fold_in(step_key, row)
                        ka, kb, kd, kn, ku = jax.random.split(key_row, 5)
                        if len(other) >= 2:
                            a = jax.random.randint(ka, (), 0, len(other))
                            shift = jax.random.randint(kb, (), 1, len(other))
                            b = (a + shift) % len(other)
                            diff = pool[group * p + donors[a]] - pool[group * p + donors[b]]
                            diff = jnp.where(live, diff, 0.0)
                        else:
                            diff = jnp.zeros_like(z)
                        size = jnp.linalg.norm(diff)
                        fallback = size == 0.0
                        fresh = jnp.where(live, jax.random.normal(kd, z.shape, z.dtype), 0.0)
                        direction = jnp.where(fallback, fresh, diff)
                        direction = direction / jnp.linalg.norm(direction)
                        trial = line_step(z, direction, scales[step],
                                          jax.random.normal(kn, (), z.dtype))
                        h = form.forward(trial, data)
                        new_ll = ll(h[idx][None, :], y, active)[0]
                        ratio = power * (new_ll - old_ll)
                        finite = (jnp.isfinite(size) & jnp.all(jnp.isfinite(trial))
                                  & jnp.all(jnp.isfinite(h)) & jnp.isfinite(ratio))
                        take = finite & (jnp.log(jax.random.uniform(ku, (), z.dtype)) < ratio)
                        counts = jnp.stack((jnp.asarray(True), take, fallback, ~finite))
                        return (jnp.where(take, trial, z), jnp.where(take, new_ll, old_ll),
                                counts.astype(jnp.int64))

                    def idle(_):
                        return z, old_ll, jnp.zeros(4, jnp.int64)

                    return jax.lax.cond(moving[group] & jnp.any(live), propose, idle, None)

                znew, llnew, counts = S.batches(len(rows), chunk, one, jnp.asarray(rows))
                x = x.at[rows].set(znew)
                current = current.at[rows].set(llnew)
                stats = stats + counts.reshape(k, len(own), 4).sum(axis=1)
            return x, current, stats

        x, current, stats = jax.lax.fori_loop(0, len(SCALES), sweep, (x, current, stats))
        square = (x - initial) ** 2
        motion = []
        for cols in types:
            mask = live[cols]
            numerator = jnp.where(mask, square[:, cols], 0.0).sum(axis=1)
            motion.append(numerator.reshape(k, p).mean(axis=1) / jnp.maximum(1, mask.sum()))
        return x, current, stats, jnp.stack(motion, axis=1)

    return jax.pmap(local, devices=base.devices,
                    in_axes=(0, 0, 0, None, None, None, None, None, None))


def apply(view, x, raw, keys, obs, moving, power):
    """入出力の尤度は未累乗。power を掛ける箇所は MH 対数比だけ。"""
    idx, y, active = obs
    power = float(power)
    if not 0.0 < power <= 1.0:
        raise ValueError("O38 の温度が範囲外")
    eng = view.engine
    form = view.entry.form
    k = len(moving)
    fn = eng.compiled(("o38_joint", form.widths, k, len(idx)),
                      lambda: program(eng, form, k, len(idx)))
    raw = jnp.asarray(raw).reshape(view.n_devices, view.local_particles)
    out, internal, counts, motion = fn(x, raw, keys, idx, y, active, moving,
                                       np.float64(power), view.entry.data)
    counts = np.asarray(counts)[0]
    bad = counts[:, 3].tolist()
    view.nonfinite_proposals = bad
    if any(bad):
        raise S.NumericalError("nonfinite_proposal", f"O38 の島別非有限提案数 {bad}")
    saved = view.loglik(out, *obs)
    check = S.checked_pair("move_internal", view, saved, internal, S.MOVE_INTERNAL_BUDGET,
                           {"returned": (view.entry, out)}, k)
    msjd = np.asarray(motion)[0]
    if not np.isfinite(msjd).all():
        raise S.NumericalError("nonfinite_state", "O38 の移動距離が非有限")
    record = dict(attempts=counts[:, 0].tolist(), accepts=counts[:, 1].tolist(),
                  fallback=counts[:, 2].tolist(), nonfinite=bad,
                  net_msjd_by_type=msjd.tolist(), check=check)
    return out, saved, record

