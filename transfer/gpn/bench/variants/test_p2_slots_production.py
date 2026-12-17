"""O33・O34 の CPU 契約試験。ファイル出力は一時ディレクトリだけを使用する。"""
from __future__ import annotations

from copy import copy
from io import StringIO
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("OFML_GPN_ALLOW_CPU", "1")
os.environ.setdefault("OFML_GPN_ALLOW_ANY_GRID", "1")

from bench import calib_bench as cb
import jax
import jax.numpy as jnp
import numpy as np
from scipy.special import ndtr

from . import p2_slots_models as M
from . import p2_slots_production as P
from . import p2_slots_records as R
from . import reduced_device as rd
from . import reduced_slots as slots
from .observed_geometry import Layout


class Production(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.settings = M.Settings(grid=4, islands=2, per_island=4, sweeps=1,
                                  segment=1, slot_width=2, chunk_mb=8)
        cls.design = cb.make_design(4)
        from ofml_gpn.design_library import build_design_library
        graph = build_design_library(cb.P1.library(), list(cls.design.points), 4)
        cls.prob = cb.make_problem(cls.design, graph, np.linspace(0, 4, 4), 0, 200)
        P.validate_input(cls.design, cls.prob, 0, 4)
        cls.table = M.step_table({"target": {"A": 0.07, "B": 0.11}})
        cls.private = M.build_blocks("indep", cls.design, cls.prob, cls.settings)

    def test_prior_and_private_update(self):
        r = P.Run("indep", self.design, self.prob, self.settings, self.table)
        self.assertEqual(len(r.blocks), 7)
        original = [b.system for b in r.blocks]
        predictions = r.cache.copy()
        self.assertEqual([s.observed for s in original], [[] for _ in range(7)])
        for j, b in enumerate(r.blocks):
            q = r.cache[j]
            sf = b.system.b.library_spec.amplitude
            np.testing.assert_allclose(q.island_mean, 0, atol=1e-14)
            np.testing.assert_allclose(q.island_variance, sf**2, atol=1e-13)
            expected = ndtr(self.prob.truth_tgt[b.candidates] / sf)
            np.testing.assert_allclose(q.island_pit,
                                       np.broadcast_to(expected, q.island_pit.shape),
                                       atol=1e-13)
            for other in r.blocks[:j]:
                np.testing.assert_array_equal(r.cov[np.ix_(b.candidates, other.candidates)], 0)
        self.assertEqual(len(set(s.seed for s in original)), 7)
        j = 4
        c = int(r.blocks[j].candidates[-1])
        stream = StringIO()
        with patch.object(cb.C, "choose_ivr", return_value=c):
            for visit in (1, 2):
                row = r.round(stream)
                self.assertEqual(row["visit"], visit)
                self.assertEqual(row["local_n"], visit)
                self.assertEqual(row["candidate"], c)
                self.assertEqual(row["system"], j)
                self.assertEqual(row["problem_cell"], self.prob.tgt_cells[c])
                self.assertEqual(r.blocks[j].candidates[row["backend_cell"]], c)
                self.assertEqual(row["y"], self.prob.truth_tgt[c] + self.prob.tgt_noise[c, visit-1])
                self.assertEqual(row["beta_by_type"],
                                 r.blocks[j].widths(self.table, "target").tolist())
                for other in set(range(7)) - {j}:
                    self.assertIs(r.blocks[other].system, original[other])
                    self.assertIs(r.cache[other], predictions[other])
                    self.assertEqual(r.blocks[other].system.observed, [])
        self.assertEqual(len(stream.getvalue().splitlines()), 2)
        self.assertEqual([len(rows) for rows in r.history.rows], [1, 1, 1, 1, 3, 1, 1])
        self.assertEqual(r.counts_by_phase["source"], dict.fromkeys(P.RULES, 0))
        self.assertEqual(r.counts, r.counts_by_phase["target"])

    def test_private_full_reduced_and_leaf(self):
        for j in (2, 4):
            with self.subTest(private_system=j):
                s = self.private[j].system
                eng, a = s.engine, s.entry
                base, geo = s.b, eng.geo
                cell = base.n_candidates - 1
                dst = eng.entry(eng.cat.next_key(a.cells, cell, 1))
                x = s.core.latent
                keep = np.flatnonzero(a.ids >= 0)
                ids = tuple(map(int, a.ids[keep]))
                layout = Layout(geo, ids)
                ref_old = rd.ref.Entry(a.backend, layout, a.cells, a.local)
                old_backend = copy(a.backend.engine.base)
                old_backend.grid_size = len(ids)
                ref_old.backend = old_backend
                shape = (base.n_devices, base.local_particles)
                old_white = np.asarray(x)[..., keep].copy()
                old_values = layout.decode(old_white.reshape(base.n_particles, -1))
                for i, z in enumerate(np.asarray(x).reshape(base.n_particles, -1)):
                    got = np.asarray(a.form.forward(z, a.data))
                    np.testing.assert_allclose(got[keep], old_values[i], atol=1e-8)

                plan = eng.transfer(a, eng.full, public=True, supplied=True)
                reference = rd.DeviceTransfer(ref_old, eng.cat.full, supplied_noise=True)
                extra = [q for q in geo.schedule if q not in layout.position]
                rng = np.random.default_rng(40 + j)
                noise = rng.normal(size=(*shape, len(plan.extra_ids)))
                index = {q: i for i, q in enumerate(plan.extra_ids) if q >= 0}
                common = noise[..., [index[q] for q in extra]]
                ref_full = reference(old_white, 123, common)
                full = plan(x, 123, noise)
                ref_phys = geo.original.decode(base.host_particles(ref_full))
                phys = geo.original.decode(base.host_particles(full))
                np.testing.assert_allclose(phys, ref_phys, atol=2e-7, rtol=1e-7)
                cols = [geo.original.position[q] for q in ids]
                np.testing.assert_allclose(phys[:, cols], old_values, atol=2e-7)

                live = np.flatnonzero(dst.ids >= 0)
                ids_new = tuple(map(int, dst.ids[live]))
                compact = Layout(geo, ids_new)
                vals = phys[:, [geo.original.position[q] for q in ids_new]]
                white = rng.normal(size=(base.n_particles, dst.form.size))
                white[:, live] = compact.encode(vals)
                xr = dst.backend.shard_particles(white)
                for cells, ys in (([0], [0.13]), ([0, cell], [0.13, -0.2]),
                                  ([0, cell, cell], [0.13, -0.2, 0.10])):
                    obs = slots._obs(dst.backend, [dst.local[c] for c in cells], ys)
                    rr = dst.backend.loglik(xr, *obs)
                    ff = base.loglik(full, *slots._obs(base, cells, ys))
                    np.testing.assert_allclose(rr, ff, atol=2e-6, rtol=0)
                z = jnp.asarray(white[0])
                h = dst.form.forward(z, dst.data)
                unique = np.zeros(len(obs[0]), dtype=bool)
                unique[:2] = True
                z1, h1 = dst.form.refresh(z, h, dst.data, jax.random.PRNGKey(392),
                                          jnp.asarray(obs[0]), jnp.asarray(unique))
                rebuilt = dst.form.forward(z1, dst.data)
                np.testing.assert_allclose(rebuilt, h1, atol=1e-8)
                np.testing.assert_allclose(rebuilt[obs[0][:2]], h[obs[0][:2]], atol=1e-8)
                if j == 2:
                    self.assertTrue(any(base.graph.schedule[i].single for i in base._rblocks))

    def test_two_component_pit_and_covariance(self):
        s = copy(self.private[2].system)
        s.core = copy(s.core)
        s.b = copy(s.b)
        s.targets = np.array([1])
        s.observed = [0]
        s.core.ys = [0.4]
        h = np.zeros((1, 8, s.b.n_candidates))
        h[0, :, 1] = [0, 0, 1, 1, 0, 0, 1, 1]
        w = np.array([0.35, 0.35, 0.15, 0.15, 0.05, 0.05, 0.45, 0.45])
        s.core.logw = np.log(w / 2)
        truth = np.array([-0.12])
        with patch.object(s.b, "penultimate_outputs", return_value=jnp.asarray(h)):
            q = R.IslandSummary(s)(s, truth)
        sf2 = s.b.library_spec.amplitude**2
        ell = s.b.library_spec.terminal_lengthscale
        cross = sf2 * np.exp(-0.5 * (h[0, :, 1]/ell)**2)
        den = sf2 + s.b._noise_variance + s.b._jitter_const
        mu = cross * 0.4 / den
        var = sf2 - cross**2 / den
        cdf = ndtr((truth[0] - mu) / np.sqrt(var))
        direct = (w/2) @ cdf
        np.testing.assert_allclose(q.island_pit[:, 0],
                                   (w*cdf).reshape(2, 4).sum(axis=1), atol=2e-13)
        self.assertAlmostEqual(q.pit[0], direct, places=12)
        self.assertAlmostEqual(q.mean[0], (w/2) @ mu, places=12)
        self.assertAlmostEqual(q.variance[0],
                               (w/2) @ (var + (mu-q.mean[0])**2), places=12)

    def test_ess_from_known_weights(self):
        uniform = [0.25]*4
        spike = [1., 0., 0., 0.]
        counts = dict(A=0, B=0, both=0)
        for w, expected in (([uniform, uniform], (False, False)),
                            ([uniform, spike], (True, False)),
                            ([spike, spike], (True, True))):
            w = np.array(w)
            r = 1 / (4 * (w*w).sum(axis=1))
            rules = R.ess_rules(r, threshold=0.35)
            self.assertAlmostEqual(rules["harmonic"], 1 / (8 * ((w/2)**2).sum()))
            self.assertEqual((rules["A"], rules["B"]), expected)
            for key in counts:
                counts[key] += int(rules[key])
        self.assertEqual(counts, dict(A=2, B=1, both=1))
        self.assertFalse(R.ess_rules([0.001])["A"])

    def test_move_boundary_and_other_budgets(self):
        s = self.private[0].system
        b = s.entry.backend
        zero = np.zeros(b.n_particles)
        obs = slots._obs(b, [], [])
        self.assertEqual(slots.PAIR_BUDGET, np.log1p(1e-4)/4)
        self.assertEqual(slots.CARRY_BUDGET, 1e-7)
        for policy in ("stop", "record"):
            with patch.object(slots, "FINITE_DISCREPANCY_POLICY", policy):
                with patch.object(b, "loglik", return_value=zero):
                    for value in (np.nextafter(1e-4, 0), 1e-4,
                                  np.nextafter(1e-4, np.inf), np.nan, np.inf):
                        with self.subTest(policy=policy, check="move_internal", value=value):
                            finite = np.isfinite(value)
                            if not finite or (policy == "stop" and value > 1e-4):
                                with self.assertRaises(slots.MoveLikelihoodError) as caught:
                                    b.finish_move(s.core.latent, zero + value, obs)
                                failure = P.failure_record(caught.exception, None)
                                self.assertEqual(failure["category"], "move_internal")
                                self.assertEqual(failure["violation"],
                                                 "budget_exceeded" if finite else "nonfinite")
                            else:
                                _, check = b.finish_move(s.core.latent, zero + value, obs)
                                self.assertEqual(check["budget"], 1e-4)
                                self.assertEqual(check["nonfinite"], 0)
                                self.assertEqual(check["exceeded"],
                                                 b.n_particles if value > 1e-4 else 0)

                for name, budget in (("full", slots.PAIR_BUDGET),
                                     ("prefix", slots.PAIR_BUDGET),
                                     ("carried", slots.CARRY_BUDGET)):
                    for value in (budget * 1.1, np.nan):
                        with self.subTest(policy=policy, check=name, value=value):
                            args = (name, b, zero, zero + value, budget,
                                    dict(reduced=(s.entry, s.core.latent)), s.k)
                            if policy == "stop" or not np.isfinite(value):
                                with self.assertRaises(slots.LikelihoodError) as caught:
                                    slots.checked_pair(*args)
                                failure = P.failure_record(caught.exception, None)
                                self.assertEqual(failure["category"], name)
                                self.assertEqual(failure["violation"],
                                                 "budget_exceeded" if np.isfinite(value)
                                                 else "nonfinite")
                            else:
                                check = slots.checked_pair(*args)
                                self.assertEqual(check["budget"], budget)
                                self.assertEqual(check["nonfinite"], 0)
                                self.assertEqual(check["exceeded"], b.n_particles)

    def test_failure_keeps_last_committed_state(self):
        r = P.Run("indep", self.design, self.prob, self.settings, self.table)
        c = 1
        stream = StringIO()
        original = slots.checked_pair

        def fail_full(name, base, left, right, budget, states, k):
            if name == "full":
                right = np.asarray(left).copy()
                right.flat[0] += 2 * budget
            return original(name, base, left, right, budget, states, k)

        with patch.object(cb.C, "choose_ivr", return_value=c):
            r.round(stream)
            b = r.blocks[0]
            old = b.system
            before = (np.asarray(old.core.latent).copy(), old.ll.copy(), old.logw.copy(),
                      old.core._raw.copy(), old.core.lineage0.copy(), old.beta.copy())
            old_z, visits, history = r.logz.copy(), r.visits.copy(), stream.getvalue()
            with patch.object(slots, "FINITE_DISCREPANCY_POLICY", "stop"), \
                    patch.object(slots, "checked_pair", side_effect=fail_full):
                with self.assertRaises(slots.LikelihoodError) as failure:
                    r.round(stream)
        self.assertEqual(failure.exception.name, "full")
        self.assertIn("public", failure.exception.states)
        self.assertIs(r.blocks[0].system, old)
        self.assertEqual(r.n, 1)
        self.assertEqual(len(old.observed), 1)
        self.assertEqual(len(r.history.rows[0]), 2)
        self.assertEqual(stream.getvalue(), history)
        np.testing.assert_array_equal(r.visits, visits)
        np.testing.assert_array_equal(r.logz, old_z)
        for left, right in zip(before, (old.core.latent, old.ll, old.logw, old.core._raw,
                                       old.core.lineage0, old.beta), strict=True):
            np.testing.assert_array_equal(left, right)

        with patch.object(cb.C, "choose_ivr", return_value=c), \
                patch.object(slots, "FINITE_DISCREPANCY_POLICY", "record"), \
                patch.object(slots, "checked_pair", side_effect=fail_full):
            row = r.round(stream)
        self.assertEqual(r.n, 2)
        self.assertEqual(row["global_n"], 2)
        self.assertEqual(row["checks"]["full"]["nonfinite"], 0)
        self.assertEqual(row["checks"]["full"]["exceeded"], 1)
        lines = stream.getvalue().splitlines()
        self.assertEqual(lines[:-1], history.splitlines())
        self.assertEqual(json.loads(lines[-1])["checks"]["full"], row["checks"]["full"])

    def test_ofml_source_and_first_ivr(self):
        r = P.Run("ofml", self.design, self.prob, self.settings, M.step_table())
        stream = StringIO()
        # 数値計算は実経路を使い、規則だけを既知の入力に固定する。
        source_hit = R.ess_rules([0.00075, 1])
        no_hit = R.ess_rules([1, 1])
        for n in range(1, r.n0 + 1):
            with patch.object(R, "ess_rules", return_value=source_hit if n == r.n0 else no_hit):
                row = r.round(stream)
            self.assertEqual(row["problem_cell"], self.prob.src_cells[n-1])
            self.assertEqual(row["y"], self.prob.src_y[n-1])
            self.assertEqual(row["phase"], "source")
            self.assertEqual(len(r.history.rows[0]), n)
        self.assertEqual([s["t"] for s in r.steps], [0])
        chosen = cb.C.choose_ivr(r.cov)
        with patch.object(R, "ess_rules", return_value=no_hit):
            row = r.round(stream)
        self.assertEqual(row["candidate"], chosen)
        self.assertEqual(row["problem_cell"], self.prob.tgt_cells[chosen])
        self.assertEqual(row["visit"], 1)
        self.assertEqual(r.history.rows[0][-1]["island_pit"].shape,
                         (2, self.design.n_tgt_cells))
        partial = P.run_totals(r, False)
        self.assertIs(partial["excluded"]["A"], True)
        self.assertIsNone(partial["excluded_target"]["A"])
        complete = P.run_totals(r, True)
        self.assertIs(complete["excluded_target"]["A"], False)
        self.assertEqual(complete["hit_counts"], dict(A=1, B=0, both=0))
        self.assertEqual(complete["hit_counts_by_phase"]["source"], complete["hit_counts"])
        self.assertEqual(complete["hit_counts_by_phase"]["target"], dict(A=0, B=0, both=0))
        with patch.object(R, "ess_rules", return_value=R.ess_rules([0.0005, 0.0005])):
            r.round(stream)
        complete = P.run_totals(r, True)
        self.assertEqual(complete["hit_counts"], dict(A=2, B=1, both=1))
        self.assertEqual(complete["hit_counts_by_phase"]["target"], dict(A=1, B=1, both=1))
        self.assertEqual(complete["excluded_target"], dict.fromkeys(P.RULES, True))

    def test_cli_trial_archive_and_skip_integrity(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            d = self.design
            spec = dict(kind=d.kind, info=d.info, protocols=[
                dict(term=term, role="source" if p in cb.C.SOURCES else "target",
                     points=d.points[p].tolist(), measured=d.measured[p])
                for p, term in enumerate(cb.C.PROTOCOL_TERMS)])
            dp, pp = root/"design.json", root/"rep_00.npz"
            self.assertEqual(cb.C.save_design(spec, dp), d.md5)
            cb.C.save_problem(self.prob, pp)
            args = ["--platform", "cpu", "--model", "ofml", "--design", str(dp),
                    "--problem", str(pp), "--out", str(root/"runs"), "--grid", "4",
                    "--islands", "2", "--particles-per-island", "4", "--sweeps", "1",
                    "--segment-length", "1", "--slot-width", "2", "--chunk-mb", "8",
                    "--stop", "1"]
            self.assertEqual(P.main(args + ["--skip-existing"]), 0)
            directory = root/"runs"/"ofml"/"rep_00"
            result = json.loads((directory/"final.json").read_text())
            self.assertEqual((result["status"], result["reason"], result["last_committed"]),
                             ("partial", "trial_stop", 1))
            self.assertFalse(result["config"]["stop_on_nonfinite_proposal"])
            row = json.loads((directory/"rounds.jsonl").read_text())
            self.assertEqual(result["nonfinite_proposals_total"], sum(row["island_nonfinite_proposals"]))
            self.assertFalse(R.can_skip(directory, result["config"]))
            self.assertEqual(P.main(args + ["--skip-existing", "--stop-on-nonfinite-proposal"]), 0)
            self.assertEqual(len(list(directory.parent.glob("rep_00.previous.*"))), 1)
            with np.load(directory/"predictions.npz", allow_pickle=False) as z:
                self.assertEqual(z["s0_island_pit"].shape, (1, 2, d.n_tgt_cells))
                np.testing.assert_array_equal(z["s0_problem_cell"], self.prob.tgt_cells)
            result = json.loads((directory/"final.json").read_text())
            self.assertTrue(result["config"]["stop_on_nonfinite_proposal"])
            cfg = dict(result["config"], planned_observations=1, stop=None, target_steps=0)
            result.update(config=cfg, status="complete", steps=[{"t": 0}])
            result["sha256"] = {n: R.digest(directory/n)
                                for n in ("predictions.npz", "rounds.jsonl")}
            cb.TL.save_json_atomic(directory/"final.json", result)
            self.assertTrue(R.can_skip(directory, cfg))
            self.assertFalse(R.can_skip(directory, dict(cfg, version="changed")))
            before = {f.name: R.digest(f) for f in directory.iterdir()}
            for extra in ([], ["--skip-existing"]):
                with patch.object(P, "execute", side_effect=AssertionError("試運転を開始した")):
                    with self.assertRaises(SystemExit) as caught:
                        P.main(args[:-1] + ["0"] + extra)
                self.assertEqual(caught.exception.code, 2)
                self.assertEqual({f.name: R.digest(f) for f in directory.iterdir()}, before)
                self.assertEqual(len(list(directory.parent.glob("rep_00.previous.*"))), 1)
            with (directory/"rounds.jsonl").open("a") as f:
                f.write("{}\n")
            self.assertFalse(R.can_skip(directory, cfg))

    def test_kernel_rejects_and_counts_nonfinite_proposals(self):
        # 2 島 × 3 粒子。チャンク幅 2 により島境界はチャンク境界と一致しない。
        # 型 1 は凍結する。3 スイープ中、採択率が参照するのは最後の 1 回。
        devices = jax.devices("cpu")[:1]
        base = SimpleNamespace(devices=devices, n_devices=1, n_particles=6, local_particles=6,
                               n_pcn_blocks=2, frozen_blocks={1}, _dirty=[{0}, {1}],
                               pcn_steps=3, pcn_segment_length=1)
        x = jnp.zeros((1, 6, 2), jnp.float64)
        carried = jnp.zeros((1, 6), jnp.float64)
        keys = jax.random.split(jax.random.PRNGKey(79), 1)
        idx = np.array([0], np.int32)
        y, active = np.zeros(1), np.ones(1)
        beta = np.full((2, 2), 0.3)
        moving = np.array([False, True])

        for lp, hidden in ((np.inf, 0.), (-np.inf, 0.), (np.nan, 0.),
                           (0., np.nan), (np.nan, np.nan)):
            with self.subTest(lp=lp, hidden=hidden):
                eng = object.__new__(slots.Engine)
                eng.base, eng.programs, eng.audit_rounds = base, {}, ()
                eng.chunk = lambda width, capacity: 2

                def forward(z, data, previous=None, dirty=None):
                    if previous is None:
                        return jnp.zeros_like(z)
                    # マーカー 1 は提案だけに現れる。hidden は観測列外。
                    return jnp.array([1., hidden], dtype=z.dtype)

                def likelihood(cap):
                    def evaluate(h, y, active):
                        return jnp.where(h[:, 0] == 1., lp, 0.)
                    return evaluate

                eng.likelihood = likelihood
                form = SimpleNamespace(size=2, widths=(1, 1), max_type=1,
                                       by_type=(np.array([0]), np.array([1])),
                                       forward=forward,
                                       refresh=lambda z, h, data, key, idx, unique: (z, h))
                entry = SimpleNamespace(form=form, data=())
                view = slots.View(eng, entry)
                fn = view.bind_move(2, 1, False)
                out, ll, _, acc = fn(x, carried, keys, idx, y, active, beta, moving)
                np.testing.assert_array_equal(out, x)
                np.testing.assert_array_equal(ll, carried)
                np.testing.assert_array_equal(acc, np.zeros((1, 2, 2)))
                self.assertEqual(view.nonfinite_proposals, [0, 9])
                view.stop_on_nonfinite_proposal = True
                with self.assertRaises(slots.NumericalError) as caught:
                    fn(x, carried, keys, idx, y, active, beta, moving[::-1].copy())
                self.assertEqual(caught.exception.category, "nonfinite_proposal")
                self.assertEqual(view.nonfinite_proposals, [9, 0])
                fn(x, carried, keys, idx, y, active, beta, np.zeros(2, bool))
                self.assertEqual(view.nonfinite_proposals, [0, 0])

    def test_proposal_counts_through_execute(self):
        original_build = M.build_blocks
        original_forward = slots.Form.forward

        def force_move(*args):
            blocks = original_build(*args)
            for block in blocks:
                block.system.core.fixed = True
            return blocks

        def invalid_proposal(form, x, data, previous=None, dirty=None):
            if dirty is not None:
                return jnp.full_like(x, jnp.nan)
            return original_forward(form, x, data, previous, dirty)

        with patch.object(M, "build_blocks", side_effect=force_move), \
             patch.object(slots.Form, "forward", new=invalid_proposal):
            for strict in (False, True):
                with self.subTest(strict=strict), TemporaryDirectory() as tmp:
                    directory = Path(tmp)
                    config = dict(model="ofml", planned_observations=2, stop=2,
                                  stop_on_nonfinite_proposal=strict)
                    rc = P.execute(directory, config, self.design, self.prob,
                                   self.settings, self.table)
                    result = json.loads((directory/"final.json").read_text())
                    rows = [json.loads(line) for line in (directory/"rounds.jsonl").read_text().splitlines()]
                    per_island = self.settings.per_island * self.settings.sweeps * len(M.TYPES)
                    counts = [per_island] * self.settings.islands
                    if strict:
                        self.assertEqual(rc, 2)
                        self.assertEqual(rows, [])
                        self.assertEqual(result["last_committed"], 0)
                        self.assertEqual(result["nonfinite_proposals_committed"], 0)
                        self.assertEqual(result["nonfinite_proposals_total"], sum(counts))
                        failure = json.loads((directory/"failure.json").read_text())
                        self.assertEqual(failure["category"], "nonfinite_proposal")
                        self.assertEqual(failure["attempted"]["island_nonfinite_proposals"], counts)
                    else:
                        self.assertEqual(rc, 0)
                        self.assertEqual(result["last_committed"], 2)
                        self.assertEqual([r["island_nonfinite_proposals"] for r in rows],
                                         [counts, counts])
                        self.assertEqual(result["nonfinite_proposals_total"], 2 * sum(counts))
                        self.assertEqual(result["nonfinite_proposals_committed"], 2 * sum(counts))
                        self.assertEqual(result["nonfinite_proposals_by_system_island"],
                                         [[2 * x for x in counts]])

    def test_returned_nonfinite_state_stops_in_default_mode(self):
        s = self.private[0].system
        entry = s.entry
        view = slots.View(s.engine, entry)
        x = s.core.latent
        obs = slots._obs(view, [], [])
        saved = np.zeros((view.n_devices, view.local_particles))
        invalid = saved.copy()
        invalid.flat[0] = np.nan
        beta = np.full((s.k, view.n_pcn_blocks), 0.3)
        bad = np.ones((view.n_devices, s.k), np.int64)

        def result(*args):
            return x, invalid, beta[None], beta[None], bad

        with patch.object(s.engine, "compiled", return_value=result), \
             patch.object(view, "loglik", return_value=saved):
            fn = view.bind_move(s.k, len(obs[0]), False)
            keys = jax.random.split(jax.random.PRNGKey(19), view.n_devices)
            with self.assertRaises(slots.MoveLikelihoodError) as caught:
                fn(x, saved, keys, *obs, beta, np.ones(s.k, bool))
        failure = P.failure_record(caught.exception, None)
        self.assertEqual(failure["category"], "nonfinite_state")
        self.assertEqual(failure["violation"], "nonfinite")
        self.assertIn("move_input", failure["states"])

    def test_failure_categories_and_traceback_on_disk(self):
        def invalid_weights():
            R.ess_rules([np.nan])

        def invalid_prediction():
            R.combine([[0.]], [[[0.]]], [[0.5]])

        def invalid_json():
            R.require_json({"x": np.inf})

        def out_of_memory():
            raise MemoryError("O34 OOM")

        def interrupted():
            raise KeyboardInterrupt("O34 interrupt")

        for fn, category in ((invalid_weights, "weights"), (invalid_prediction, "prediction"),
                             (invalid_json, "json"), (out_of_memory, None), (interrupted, None)):
            with self.subTest(fn=fn.__name__), TemporaryDirectory() as tmp:
                directory = Path(tmp)
                with patch.object(P, "Run", side_effect=lambda *a, **kw: fn()):
                    rc = P.execute(directory, dict(model="indep", stop=1),
                                   self.design, self.prob, self.settings, self.table)
                result = json.loads((directory/"final.json").read_text())
                if category is None:
                    self.assertEqual(rc, 1)
                    self.assertEqual(result["status"], "partial")
                    self.assertIn("Traceback (most recent call last)", result["traceback"])
                    self.assertIn(fn.__name__, result["traceback"])
                    self.assertIn(result["reason"], result["traceback"])
                else:
                    self.assertEqual(rc, 2)
                    failure = json.loads((directory/"failure.json").read_text())
                    self.assertEqual(failure["category"], category)
                    self.assertEqual(result["status"], "numerical_failure")

    def test_interrupt_after_row_before_commit(self):
        class InterruptedStream(StringIO):
            def flush(self):
                super().flush()
                raise KeyboardInterrupt

        r = P.Run("ofml", self.design, self.prob, self.settings, self.table)
        stream = InterruptedStream()
        old = r.blocks[0].system
        with self.assertRaises(KeyboardInterrupt):
            r.round(stream)
        self.assertEqual(json.loads(stream.getvalue())["global_n"], 1)
        totals = P.run_totals(r, False)
        self.assertEqual(totals["last_committed"], 0)
        self.assertEqual(totals["uncommitted_attempt"]["global_n"], 1)
        self.assertEqual(totals["hit_counts"], dict.fromkeys(P.RULES, 0))
        self.assertIs(r.blocks[0].system, old)
        self.assertEqual(r.history.rows, [[]])


if __name__ == "__main__":
    unittest.main()
