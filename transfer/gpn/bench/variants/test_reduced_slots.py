"""物理値、移し替え、零空間更新、持ち越し尤度、XLA 再利用を検査する。"""
from __future__ import annotations

import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("OFML_GPN_ALLOW_CPU", "1")
os.environ.setdefault("OFML_GPN_ALLOW_ANY_GRID", "1")

from bench import calib_bench as cb
import jax
import jax.numpy as jnp
import numpy as np

from . import reduced_device as rd
from . import reduced_slots as slots
from . import reduced_slots_time as timing
from .reduced_slots_time import CARRY_BUDGET, MOVE_INTERNAL_BUDGET, PAIR_BUDGET, backend, compare_pair
from .reduced_time_g64 import padded


def options(k=2, width=16, every=False):
    return SimpleNamespace(islands=k, island_beta="per-island", seed_offset=0,
                           fixed_island_kernel=every, slot_width=width)


class Contracts(unittest.TestCase):
    def fixture(self, grid=4, rows=16, quantum=4):
        self.assertEqual(jax.default_backend(), "cpu")
        p = rows * len(jax.devices("cpu"))
        d, _, base = backend(grid, p, 1, 1, 32, buckets=(32,))
        eng = slots.Engine(base, quantum)
        cat = rd.Catalog(base)
        key = cat.initial_key(1)
        return d, base, eng, cat, eng.entry(key), cat.entry(key)

    @staticmethod
    def pack(ref, view, x, seed):
        p = ref.backend.n_particles
        out = np.random.default_rng(seed).normal(size=(p, view.form.size))
        ix = [view.position[q] for q in ref.layout.ids]
        out[:, ix] = ref.backend.host_particles(x)
        return view.backend.shard_particles(out)

    def test_padding_transport_completion_and_weights(self):
        _, base, eng, cat, a, ar = self.fixture()
        cell = next(c for c in cat.target_order if c not in ar.local)
        key = cat.next_key(ar.cells, cell, 1)
        b, br = eng.entry(key), cat.entry(key)
        xr = ar.backend.initialise(43)
        x = self.pack(ar, a, xr, 15)
        x_other = self.pack(ar, a, xr, 713)
        self.assertGreater(np.sum(~a.data[1]), 0)
        old_cells = [ar.cells[0], ar.cells[-1], ar.cells[0]]
        ys = [0.1, -0.2, 0.3]

        def ll(entry, state, cells, values):
            obs = padded(entry.backend, [entry.local[c] for c in cells], values)
            return np.asarray(entry.backend.loglik(state, *obs)).ravel()

        old = ll(ar, xr, old_cells, ys)
        np.testing.assert_allclose(ll(a, x, old_cells, ys), old, rtol=2e-8, atol=2e-7)
        np.testing.assert_array_equal(ll(a, x, old_cells, ys), ll(a, x_other, old_cells, ys))

        def physical(entry, state, ref):
            host = entry.backend.host_particles(state)
            cols = [entry.position[q] for q in ref.layout.ids]
            return np.stack([np.asarray(entry.form.forward(z, entry.data))[cols] for z in host])

        expected = ar.layout.decode(ar.backend.host_particles(xr))
        np.testing.assert_allclose(physical(a, x, ar), expected, atol=5e-8, rtol=2e-8)
        np.testing.assert_array_equal(physical(a, x, ar), physical(a, x_other, ar))

        for dst, ref, public in ((b, br, False), (eng.full, cat.full, True)):
            plan = eng.transfer(a, dst, public=public, supplied=True)
            reference = rd.DeviceTransfer(ar, ref, supplied_noise=True)
            extra = [q for q in cat.geometry.schedule
                     if q in ref.layout.position and q not in ar.layout.position]
            self.assertEqual(reference.extra, len(extra))
            shape = (base.n_devices, base.local_particles)
            rng = np.random.default_rng(831)
            common = rng.normal(size=(*shape, len(extra)))
            noise = rng.normal(size=(*shape, len(plan.extra_ids)))
            pos = {q: j for j, q in enumerate(plan.extra_ids) if q >= 0}
            self.assertEqual(set(pos), set(extra))
            if public:
                self.assertEqual(len(plan.extra_ids), sum(eng.completion_widths(a)))
                for rows, full, tail in zip(a.groups, eng.groups,
                                            eng.completion_widths(a), strict=True):
                    self.assertLessEqual(len(full) - len(rows), tail)
            for j, q in enumerate(extra):
                noise[..., pos[q]] = common[..., j]
            target = reference(xr, 79, common)
            got = plan(x, 79, noise)
            ref_values = ref.layout.decode(ref.backend.host_particles(target))
            if public:
                values = ref.layout.decode(base.host_particles(got))
                new_ll = ll(ref, got, old_cells + [cell], ys + [-0.31])
            else:
                values = physical(dst, got, ref)
                new_ll = ll(dst, got, old_cells + [cell], ys + [-0.31])
            np.testing.assert_allclose(values, ref_values, atol=1e-7, rtol=2e-8)
            expected_ll = ll(ref, target, old_cells + [cell], ys + [-0.31])
            np.testing.assert_allclose(new_ll, expected_ll, atol=2e-6, rtol=2e-8)
            w = rd.ref.TL.SmcSystem.weights
            prior = np.linspace(-1.0, 0.0, base.n_particles)
            left = w(SimpleNamespace(logw=prior + new_ll - old))[0]
            right = w(SimpleNamespace(logw=prior + expected_ll - old))[0]
            np.testing.assert_allclose(left, right, atol=2e-7, rtol=2e-7)

    def test_stationarity_with_nonconstant_likelihood(self):
        _, base, _, _, a, ar = self.fixture(rows=512)
        xr = ar.backend.initialise(529)
        x = self.pack(ar, a, xr, 240)
        cells = [ar.cells[0], ar.cells[-1]]
        y = [-0.35, 0.45]
        obs = padded(a.backend, [a.local[c] for c in cells], y)
        ref_obs = padded(ar.backend, [ar.local[c] for c in cells], y)
        ll = a.backend.loglik(x, *obs)
        lr = ar.backend.loglik(xr, *ref_obs)
        np.testing.assert_allclose(ll, lr, atol=2e-6, rtol=2e-8)
        weights = np.exp(np.asarray(ll).ravel() - np.max(np.asarray(ll)))
        self.assertGreater(np.ptp(weights), 0.01)
        beta = np.full(base.n_pcn_blocks, 0.30)
        key = jax.random.split(jax.random.PRNGKey(127), base.n_devices)
        move = a.backend.bind_move(1, len(obs[0]), True)
        z, internal, _, _ = move(x, ll, key, *obs, beta[None], np.array([True]))
        carried, raw_check = a.backend.finish_move(z, internal, obs)
        self.assertEqual(raw_check["exceeded"], 0)
        zr, ref_carried, _ = ar.backend.rejuvenate(xr, lr, 127, *ref_obs, beta)
        for b, before, before_ll, after, saved, data, col in (
            (a.backend, x, ll, z, carried, obs, a.position[ar.layout.ids[0]]),
            (ar.backend, xr, lr, zr, ref_carried, ref_obs, 0),
        ):
            lp = np.asarray(b.loglik(after, *data)).ravel()
            np.testing.assert_allclose(lp, np.asarray(saved).ravel(), atol=CARRY_BUDGET, rtol=0)
            u = b.host_particles(before)[:, col]
            v = b.host_particles(after)[:, col]
            self.assertGreater(np.mean((u-v)**2), 0.001)
            for diff in (v-u, v*v-u*u, lp-np.asarray(before_ll).ravel()):
                sample = weights * diff
                self.assertLessEqual(abs(sample.mean()),
                                     6 * sample.std(ddof=1)/np.sqrt(len(sample)) + 1e-8)

    def test_incremental_forward_and_refresh_constraints(self):
        _, base, eng, _, entry, _ = self.fixture()
        form = entry.form
        x = jnp.asarray(entry.backend.host_particles(entry.backend.initialise(31))[0])
        h = form.forward(x, entry.data)
        for t, cols in enumerate(form.by_type):
            trial = x.at[cols].add(0.125)
            inc = form.forward(trial, entry.data, h, base._dirty[t])
            direct = form.forward(trial, entry.data)
            np.testing.assert_allclose(inc, direct, atol=1e-10, rtol=1e-10)
        leaf = next(i for i in entry.local.values()
                    if any(form.sections[j].start <= i < form.sections[j].stop
                           for j in base._rblocks))
        second = next(i for i in entry.local.values() if i != leaf)
        obs = padded(entry.backend, [leaf, second, leaf], [-0.3, 0.2, 0.1])
        idx = jnp.asarray(obs[0])
        unique = np.zeros(len(idx), dtype=bool)
        unique[:2] = True
        new, cached = form.refresh(x, h, entry.data, jax.random.PRNGKey(517),
                                   idx, jnp.asarray(unique))
        rebuilt = form.forward(new, entry.data)
        self.assertGreater(float(np.max(np.abs(np.asarray(x - new)))), 1e-5)
        np.testing.assert_allclose(cached, rebuilt, atol=1e-9, rtol=1e-9)
        np.testing.assert_allclose(np.asarray(rebuilt)[[leaf, second]],
                                   np.asarray(h)[[leaf, second]], atol=1e-9, rtol=0)
        ll = eng.likelihood(len(idx))
        before = ll(h[idx][None, :], obs[1], obs[2])
        after = ll(rebuilt[idx][None, :], obs[1], obs[2])
        np.testing.assert_allclose(before, after, atol=CARRY_BUDGET, rtol=0)

    def test_loglik_warning_and_failure(self):
        _, base, _, _, entry, _ = self.fixture()
        x = entry.backend.initialise(39)
        cell = entry.cells[0]
        y = [0.125]
        obs = padded(entry.backend, [entry.local[cell]], y)
        left = np.asarray(entry.backend.loglik(x, *obs))
        rhs = left.copy().reshape(-1)
        rhs[0] += PAIR_BUDGET * 0.75
        pair = compare_pair(base, left, rhs, PAIR_BUDGET,
                            (entry, x), (entry, x), [cell], y)
        self.assertEqual(pair["old_exceeded"], 1)
        self.assertEqual(pair["exceeded"], 0)
        self.assertEqual(pair["audit"][0]["particle"], 0)
        carry = compare_pair(base, left, rhs, CARRY_BUDGET,
                             (entry, x), None, [cell], y)
        self.assertEqual(carry["exceeded"], 1)
        rhs[0] = np.nan
        with self.assertRaises(slots.MoveLikelihoodError) as failed:
            entry.backend.finish_move(x, rhs, obs)
        self.assertEqual(failed.exception.check["nonfinite"], 1)
        with self.assertRaises(FloatingPointError):
            compare_pair(base, left, rhs, PAIR_BUDGET, (entry, x), None, [cell], y)

    def test_saved_likelihood_and_failed_update(self):
        _, base, _, _, _, _ = self.fixture()
        s = slots.System(base, 44, 16, 0.65, options(width=4, every=True))
        cell = s.entry.cells[0]
        b = s.entry.backend
        offset = MOVE_INTERNAL_BUDGET * 0.75

        def move(x, ll, keys, idx, ys, active, beta, moving):
            raw = np.asarray(ll).copy()
            raw.flat[-1] += offset
            steps = np.broadcast_to(beta, (base.n_devices, *beta.shape))
            return x, jnp.asarray(raw), steps, np.zeros_like(steps)

        cache_key = ("move", s.k, b.n_max_for(1), True)
        with patch.dict(b._o19_functions, {cache_key: move}):
            rec = s.assimilate(cell, 0.125)
            check = rec["move_internal_check"]
            self.assertGreater(check["max_abs"], PAIR_BUDGET)
            self.assertEqual(check["exceeded"], 0)
            self.assertEqual(check["worst_abs"]["particle"], base.n_particles - 1)
            expected = np.asarray(b.loglik(s.core.latent, *s.core.padded())).ravel()
            np.testing.assert_array_equal(s.ll, expected)
            old_core, old_entry, old_latent = s.core, s.entry, s.latent
            old_ll, old_logw = s.ll.copy(), s.logw.copy()
            offset = 2 * MOVE_INTERNAL_BUDGET
            with self.assertRaises(slots.MoveLikelihoodError) as failed:
                s.assimilate(cell, -0.25)
            self.assertEqual(failed.exception.check["exceeded"], 1)
            self.assertIs(s.core, old_core)
            self.assertIs(s.entry, old_entry)
            self.assertIs(s.latent, old_latent)
            self.assertEqual(s.observed, [cell])
            self.assertEqual(s.ys, [0.125])
            np.testing.assert_array_equal(s.ll, old_ll)
            np.testing.assert_array_equal(s.logw, old_logw)

        s.core.fixed = False
        s.core.ess_fraction = 0.5 / s.core.p
        with patch.object(b, "finish_move", side_effect=AssertionError("移動なしで再計算した")):
            rec = s.assimilate(cell, -0.25)
        self.assertEqual(rec["n_moved_islands"], 0)
        self.assertIsNone(rec["move_internal_check"])
        self.assertNotIn("carry_recompute", rec["timing_by_phase"])
        expected = np.asarray(b.loglik(s.core.latent, *s.core.padded())).ravel()
        np.testing.assert_array_equal(s.ll, expected)

    def test_pilot_uses_both_budgets(self):
        design, base, _, _, _, _ = self.fixture()
        wx = np.linspace(0.0, 4.0, base.graph.G)
        args = SimpleNamespace(method="slots", islands=2, slot_width=4, seed_offset=0,
                               rep=0, pilot_stop=2)
        rows = []
        real_factory = slots.make_system

        def force_move(b, seed, n_initial, ess_fraction, opts):
            opts.fixed_island_kernel = True
            return real_factory(b, seed, n_initial, ess_fraction, opts)

        with patch.object(slots, "make_system", side_effect=force_move), \
             patch.object(timing, "emit", side_effect=lambda **row: rows.append(row)):
            self.assertEqual(timing.pilot(args, design, wx, base), 0)
        rounds = [row for row in rows if row["kind"] == "pilot_round"]
        self.assertEqual(len(rounds), 2)
        for row in rounds:
            self.assertTrue(all(row["moved"]))
            self.assertTrue(row["numerical_pass"])
            checks = row["checks"]
            self.assertEqual(checks["carried"]["budget"], CARRY_BUDGET)
            self.assertEqual(checks["move_internal"]["budget"], MOVE_INTERNAL_BUDGET)
            self.assertEqual(checks["full"]["budget"], PAIR_BUDGET)
            self.assertEqual(checks["move_internal"]["particles"], base.n_particles)

    def test_consecutive_unseen_designs_compile_count(self):
        _, b, _, _, _, _ = self.fixture(grid=8, rows=8, quantum=128)
        rd.check_compile_clock()
        s = slots.System(b, 44, 32, 0.65, options(width=4096, every=True))
        cells = [c for c in s.engine.cat.target_order if c not in s.entry.local][:10]
        self.assertEqual(len(cells), 10)
        expected_widths = s.entry.form.widths
        expected_tail = s.engine.completion_widths(s.entry)
        occurrences = {False: 0, True: 0}
        events = []
        for n, cell in enumerate(cells, 1):
            requested = n % 2 == 0
            s.core.ess_fraction = 1.0 if requested else 0.5 / s.core.p
            rec, measured = rd.measured(s.assimilate, cell, 0.04*n)
            path = bool(rec["resampled"])
            with self.subTest(n=n, path=path):
                self.assertEqual(path, requested)
                self.assertTrue(rec["library_changed"])
                self.assertEqual(tuple(rec["slot_widths"]), expected_widths)
                self.assertEqual(s.engine.completion_widths(s.entry), expected_tail)
                self.assertEqual(b.n_max_for(n), 32)
                self.assertEqual(rec["n_moved_islands"], 2)
                self.assertEqual(rec["move_internal_check"]["exceeded"], 0)
                weights = s.weights()[0].reshape(2, -1)
                np.testing.assert_allclose(weights.sum(axis=1), 0.5, atol=1e-13, rtol=0)
                count = measured["compile_events"]
                events.append(count)
                if occurrences[path]:
                    self.assertEqual(count, 0, f"既知経路の再コンパイル: {events}")
                occurrences[path] += 1
        self.assertEqual(occurrences, {False: 5, True: 5})
        print(dict(events=events, warm_events=sum(events[2:])), flush=True)
        expected = b.loglik(s.latent, *s.padded())
        np.testing.assert_allclose(np.asarray(expected).ravel(), s.ll, atol=2e-6, rtol=2e-8)


if __name__ == "__main__":
    unittest.main()
