"""O36-S: 80 行の同時尤度の温度 SMC と対応対照の t=0 集計。"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np

import p1_gpn_tools as TL
import p2_common as C
from . import p2_slots_production as prod


REPS = (0, 3, 32, 22)
ESS_FLOOR = 0.80
MAX_STAGES = 96
VERSION = "O36-S.1"


class PoweredMove:
    """Engine.move_program 用。温度は動的なスカラーで、温度ごとに再コンパイルしない。"""

    def __init__(self, engine):
        self.base = engine.base
        self.chunk = engine.chunk
        self.engine = engine

    def likelihood(self, capacity):
        ordinary = self.engine.likelihood(capacity)

        def evaluate(h, observation, active):
            y, power = observation
            return power * ordinary(h, y, active)

        return evaluate


def next_weights(ll, current):
    """毎段再標本化するため、各段の開始時の島内重みは一様。"""
    centered = ll - ll.max(axis=1, keepdims=True)
    p = ll.shape[1]

    def at(power):
        weight = np.exp((power - current) * centered)
        weight /= weight.sum(axis=1, keepdims=True)
        ess_ratio = 1.0 / (p * np.sum(weight * weight, axis=1))
        return weight, ess_ratio

    weight, ratio = at(1.0)
    if ratio.min() >= ESS_FLOOR:
        return 1.0, weight, ratio

    low, high = current, 1.0
    for _ in range(48):
        mid = (low + high) * 0.5
        if at(mid)[1].min() >= ESS_FLOOR:
            low = mid
        else:
            high = mid
    if low <= current:
        raise FloatingPointError("温度の正の増分を表現できない")
    weight, ratio = at(low)
    return low, weight, ratio


def trial(args, settings=None):
    # Orchestrator: settings is given only by the CPU contract test (test_o36_source.py); the H100 trial passes None.
    cpu = settings is not None
    TL.jax_setup("")
    xla_flags = os.environ.get("XLA_FLAGS")
    import jax
    import jaxlib
    jax.config.update("jax_enable_compilation_cache", False)
    from ofml_gpn.numerics import systematic_resample
    from . import p2_slots_models as M
    from . import p2_slots_records as R
    from . import reduced_slots as slots

    devices = jax.local_devices()
    if cpu:
        if (os.environ.get("OFML_GPN_ALLOW_CPU") != "1" or len(devices) != 1
                or devices[0].platform != "cpu" or not jax.config.jax_enable_x64):
            raise ValueError("CPU の契約試験の条件を満たさない")
        rep = 0
    else:
        if (len(devices) != 1 or devices[0].platform != "gpu"
                or "H100" not in devices[0].device_kind or not jax.config.jax_enable_x64):
            raise ValueError("単一 H100 と FP64 が必要")
        names = {f"rep_{r:02d}.npz": r for r in range(40)}
        rep = names[args.problem.name]
    problem_hash = R.digest(args.problem)
    design = C.load_design(args.design)
    prob = C.load_problem(args.problem)
    if not cpu:
        kernel = getattr(args, "kernel", "block")
        settings = (M.Settings(sweeps=8, segment=8, kernel=kernel)
                    if kernel == "o38" else M.Settings(
                        kernel=kernel, islands=getattr(args, "islands", 8),
                        per_island=getattr(args, "particles_per_island", 2048)))
        if kernel == "o38" and (getattr(args, "islands", 8),
                                getattr(args, "particles_per_island", 2048)) != (8, 2048):
            raise ValueError("O38 の転移元比較では既定の粒子配置を要する")
    table = M.o38_table() if settings.kernel == "o38" else M.step_table()
    prod.validate_input(design, prob, rep, settings.grid)
    n_src = len(prob.src_cells)          # 80 at grid 64 (validate_input)
    if R.digest(args.problem) != problem_hash:
        raise ValueError("読込み中に問題ファイルが変化した")
    requested_seed = getattr(args, "source_inference_seed", None)
    inference_seed = M.source_seed(prob.seed, requested_seed)
    config = dict(version=VERSION, model="ofml", rep=rep,
                  source_inference_seed=inference_seed,
                  sources=prod.source_hash(), trial_sha256=R.digest(__file__),
                  problem_sha256=problem_hash, design_md5=design.md5,
                  settings=asdict(settings), teacher_seed=prob.seed,
                  noise_sd=C.NOISE_SD, jitter=C.JIT, step_table=table,
                  ess_floor=ESS_FLOOR, max_stages=MAX_STAGES,
                  stop_on_nonfinite_proposal=True,
                  finite_discrepancy_policy=slots.finite_discrepancy_policy(),
                  move_internal_budget=slots.MOVE_INTERNAL_BUDGET,
                  pair_budget=slots.PAIR_BUDGET, carry_budget=slots.CARRY_BUDGET,
                  device=devices[0].device_kind, jax=jax.__version__,
                  jaxlib=jaxlib.__version__, numpy=np.__version__,
                  xla_flags=xla_flags)
    directory = args.out / "ofml" / args.problem.stem
    directory.mkdir(parents=True, exist_ok=False)
    path = directory / "final.json"
    final = dict(status="partial", reason="started", config=config, last_committed=0)
    TL.save_json_atomic(path, final)
    started = perf_counter()

    try:
        options = {} if requested_seed is None else {"source_inference_seed": inference_seed}
        block, = M.build_blocks("ofml", design, prob, settings, **options)
        if block.system.seed != inference_seed:
            raise ValueError("転移元の実効 seed と指定値が不一致")
        system = block.system
        eng = system.engine
        k, p = system.k, settings.per_island
        cells = list(map(int, prob.src_cells))
        ys = list(map(float, prob.src_y))
        entry = eng.entry(tuple(sorted(set(system.entry.cells).union(cells))))
        view = entry.backend
        local_cells = [entry.local[c] for c in cells]
        obs = slots._obs(view, local_cells, ys)
        public_obs = slots._obs(system.b, cells, ys)
        idx, y, active = obs
        if int(np.sum(active)) != n_src:
            raise ValueError("有効な転移元観測の行数が不正")
        x = eng.transfer(system.entry, entry)(system.core.latent, system.seed_for(n_src, 21))
        complete = eng.transfer(entry, eng.full, public=True)

        def reduced(state):
            return slots.particle_values(view.loglik(state, *obs), view).reshape(k, p)

        def full_check(state, ll):
            full = complete(state, system.seed_for(n_src, 22))
            check = slots.checked_pair(
                "full", system.b, system.b.loglik(full, *public_obs), ll.ravel(),
                slots.PAIR_BUDGET,
                dict(public=(eng.cat.full, full), reduced=(entry, state)), k)
            return full, check

        ll = reduced(x)
        initial_public, initial_check = full_check(x, ll)
        del initial_public
        powered = PoweredMove(eng)
        if settings.kernel == "o39":
            from . import o39_width
            powered.probe_widths = o39_width.WIDTHS
        move = slots.Engine.move_program(powered, entry.form, k, len(idx))
        widths = np.full((k, system.b.n_pcn_blocks), 0.30)
        moving = np.ones(k, dtype=bool)
        ancestors = np.arange(k * p).reshape(k, p)
        logz = np.zeros(k)
        power = 0.0
        final.update(effective_seed=system.seed, initial_full_check=initial_check)
        TL.save_json_atomic(path, final)
        with (directory / "stages.jsonl").open("x", encoding="utf-8") as stream:
            for stage in range(1, MAX_STAGES + 1):
                new_power, weights, ratios = next_weights(ll, power)
                delta = new_power - power
                scaled = delta * ll
                peak = scaled.max(axis=1)
                logz += peak + np.log(np.exp(scaled - peak[:, None]).mean(axis=1))
                parents = np.empty((k, p), dtype=np.int64)
                for j in range(k):
                    seed = system.seed_for(stage, 400 + j)
                    parents[j] = systematic_resample(weights[j], seed)
                ancestors = np.take_along_axis(ancestors, parents, axis=1)
                rows = (parents + p * np.arange(k)[:, None]).ravel()
                x = view.shard_particles(view.host_particles(x)[rows])
                inherited = np.take_along_axis(ll, parents, axis=1).ravel()
                before = reduced(x)
                carry = slots.checked_pair(
                    "carried", view, before.ravel(), inherited, slots.CARRY_BUDGET,
                    dict(reduced=(entry, x), carried=(entry, x)), k)
                keys = jax.random.split(jax.random.PRNGKey(system.seed_for(stage, 500)), 1)
                x0 = x
                block_input = x
                block_ll = before.reshape(1, k * p)
                joint = None
                if settings.kernel == "o38":
                    from . import o38_move
                    base_widths = block.widths(table, "source")
                    widths = np.broadcast_to(
                        np.minimum(0.30, base_widths / np.sqrt(new_power)),
                        (k, len(base_widths))).copy()
                    block_input, block_ll, joint = o38_move.apply(
                        view, x, block_ll, keys, obs, moving, new_power)
                output = move(
                    block_input, new_power * block_ll, keys,
                    idx, (y, np.float64(new_power)), active, widths, moving, entry.data)
                x, internal, _, acceptance, bad = output[:5]
                bad = np.asarray(bad)[0]
                if np.any(bad):
                    final.update(failed_stage=stage, nonfinite_by_island=bad.tolist())
                    raise FloatingPointError("非有限の移動提案")
                ll = reduced(x)
                unscaled = np.asarray(internal).reshape(-1) / new_power
                check = slots.checked_pair(
                    "move_internal", view, ll.ravel(), unscaled,
                    slots.MOVE_INTERNAL_BUDGET,
                    dict(recomputed=(entry, x), returned=(entry, x)), k)
                row = dict(stage=stage, previous_power=power, power=new_power,
                           ess_ratio=ratios.tolist(), island_logz=logz.tolist(),
                           island_lineages0=[int(np.unique(a).size) for a in ancestors],
                           acceptance_last_segment=np.asarray(acceptance)[0].tolist(),
                           carried_check=carry, move_internal_check=check)
                if settings.kernel == "o39":
                    scores = np.asarray(output[5])[0]
                    chosen = o39_width.select(scores, widths[0])
                    row["width_trial"] = dict(
                        type_names=list(block.original_names),
                        candidates=list(o39_width.WIDTHS),
                        sweeps=settings.sweeps,
                        applied=widths[0].tolist(),
                        island_esjd=scores.tolist(),
                        next_width=chosen.tolist())
                    widths = np.broadcast_to(chosen, widths.shape).copy()
                if joint is not None:
                    row.update(joint_move=joint, beta_used=widths.tolist())
                if new_power == 1.0:
                    row["last_move_motion"] = slots.block_motion(view, x0, x, moving)
                stream.write(R.require_json(row) + "\n")
                stream.flush()
                power = new_power
                if power == 1.0:
                    break
        if power != 1.0:
            raise TimeoutError("96 温度段で温度 1 に未到達")

        full, check = full_check(x, ll)
        uniform = np.full(k * p, 1.0 / (k * p))
        published = SimpleNamespace(b=system.b, latent=full,
                                    weights=lambda: (uniform, float(k * p)),
                                    padded=lambda: public_obs)
        q = R.IslandSummary(system)(published, prob.truth_tgt)
        metrics, _ = prod.evaluate([q], prob, 0)
        history = R.History([block], prob)
        history.append(0, n_src, n_src, 0, q)
        history.save(directory / "predictions.npz")
        final.update(status="complete", reason="source_trial_finished",
                     last_committed=n_src, power=power, stages=stage, full_check=check,
                     steps=[metrics], nonfinite_proposals_total=0,
                     sha256={name: R.digest(directory / name)
                             for name in ("stages.jsonl", "predictions.npz")})
        if getattr(args, "save_endpoint", False):
            endpoint = directory / "source_endpoint.npz"
            TL.save_npz_atomic(
                endpoint, latent=view.host_particles(x), ll=ll.ravel(),
                weights=uniform, lineage0=ancestors.ravel(), logz=logz,
                cells=np.asarray(cells, np.int64), ys=np.asarray(ys, np.float64),
                entry_cells=np.asarray(entry.cells, np.int64), ids=entry.ids,
            )
            final["sha256"][endpoint.name] = R.digest(endpoint)
    except Exception as error:
        final.update(status="failed", reason=str(error), error_type=type(error).__name__)
        if hasattr(error, "check"):
            final.update(check=error.check, states=error.states)
        raise
    finally:
        final["total_seconds"] = perf_counter() - started
        TL.save_json_atomic(path, final)


def read_endpoint(directory, arm, rep):
    import hashlib

    final = json.loads((directory / "final.json").read_text())
    config = final["config"]
    if arm == "control":
        expected = ("partial", "trial_stop")
        if config["stop"] != 80:
            raise ValueError("対照の停止時点が異なる")
        trace = "rounds.jsonl"
    else:
        expected = ("complete", "source_trial_finished")
        if config["version"] != VERSION or final.get("power") != 1.0:
            raise ValueError("処置の版または最終温度が異なる")
        trace = "stages.jsonl"
    if ((final["status"], final["reason"]) != expected
            or final["last_committed"] != 80 or final["nonfinite_proposals_total"] != 0
            or config["model"] != "ofml" or config["rep"] != rep
            or not config["stop_on_nonfinite_proposal"]):
        raise ValueError(f"{arm}/rep_{rep:02d} の終点または設定が不正")
    for name in (trace, "predictions.npz"):
        with (directory / name).open("rb") as stream:
            h = hashlib.sha256()
            for part in iter(lambda: stream.read(1 << 20), b""):
                h.update(part)
        if h.hexdigest() != final["sha256"][name]:
            raise ValueError(f"{directory}/{name} のハッシュ不一致")
    with np.load(directory / "predictions.npz", allow_pickle=False) as a:
        hit = np.flatnonzero((a["s0_global_n"] == 80) & (a["s0_t"] == 0))
        if len(hit) != 1:
            raise ValueError("n=80, t=0 の一意な予測がない")
        i = hit[0]
        f = a["truth_tgt"]
        mu = a["s0_island_mean"][i]
        v = a["s0_island_variance"][i]
        pit = a["s0_pit"][i]
        mixvar = a["s0_variance"][i]
        if (mu.shape != (8, 640) or v.shape != mu.shape or f.shape != (640,)
                or pit.shape != f.shape or mixvar.shape != f.shape
                or not all(np.isfinite(x).all() for x in (f, mu, v, pit, mixvar))
                or np.any(v <= 0) or np.any(mixvar <= 0)
                or np.any((pit < 0) | (pit > 1))):
            raise ValueError("予測配列の形状、分散または PIT が不正")
        z = np.mean((mu - f) ** 2 / v, axis=1)
        if np.any(z <= 0) or not np.isfinite(z).all():
            raise ValueError("島別 z² の対数を定義できない")
        levels = np.array([0.50, 0.80, 0.95])
        low = (1.0 - levels[:, None]) * 0.5
        cover = np.mean((pit >= low) & (pit <= 1.0 - low), axis=1)
        split = mu[:4].mean(axis=0) - mu[4:].mean(axis=0)
        split_rms = float(np.sqrt(np.mean(split ** 2 / mixvar)))
    with (directory / trace).open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    if arm == "control":
        if [r["global_n"] for r in rows] != list(range(1, 81)):
            raise ValueError("対照の確定観測列に不整合")
    elif (len(rows) != final["stages"]
          or [r["stage"] for r in rows] != list(range(1, len(rows) + 1))
          or rows[-1]["power"] != 1.0):
        raise ValueError("処置の温度段記録に不整合")
    endpoint, = final["steps"]
    nrmse = float(endpoint["nrmse"]["all"])
    if endpoint["t"] != 0 or not np.isfinite(nrmse):
        raise ValueError("t=0 の NRMSE が不正")
    result = dict(z2=z.tolist(), loss=float(np.median(np.abs(np.log(z)))),
                  coverage=cover.tolist(), coverage_error=float(max(abs(cover - levels))),
                  nrmse=nrmse, split_rms=split_rms,
                  lineages=rows[-1]["island_lineages0"],
                  seconds=final["total_seconds"])
    return config, result


def score(root):
    results = {}
    gains = {}
    guards = []
    matched = ("problem_sha256", "design_md5", "teacher_seed", "settings",
               "noise_sd", "jitter", "sources", "step_table", "device",
               "jax", "jaxlib", "numpy", "move_internal_budget",
               "pair_budget", "carry_budget")
    for rep in REPS:
        pair = {}
        configs = {}
        for arm in ("control", "treated"):
            directory = root / arm / "ofml" / f"rep_{rep:02d}"
            configs[arm], pair[arm] = read_endpoint(directory, arm, rep)
        policy_key = "finite_discrepancy_policy"
        if (policy_key in configs["control"] or policy_key in configs["treated"]):
            policies = [configs[arm].get(policy_key) for arm in ("control", "treated")]
            if policies[0] not in ("stop", "record") or policies[0] != policies[1]:
                raise ValueError(f"rep_{rep:02d} の有限差の方針が不一致")
        if any(configs["control"][key] != configs["treated"][key] for key in matched):
            raise ValueError(f"rep_{rep:02d} の対応条件が不一致")
        c, t = pair["control"], pair["treated"]
        gains[rep] = c["loss"] - t["loss"]
        guards.append(t["coverage_error"] <= c["coverage_error"] + 0.03
                      and t["nrmse"] <= 1.10 * c["nrmse"])
        results[f"rep_{rep:02d}"] = dict(**pair, gain=gains[rep])
    tol = np.log(1.25)
    passed = (min(gains[0], gains[3]) >= 0
              and (gains[0] + gains[3]) / 2 >= tol
              and min(gains[32], gains[22]) >= -tol and all(guards))
    print(json.dumps(dict(pass_accuracy=bool(passed), results=results),
                     ensure_ascii=False, allow_nan=False, indent=2))
    return 0 if passed else 3


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    sub = parser.add_subparsers(dest="command", required=True)
    trial_parser = sub.add_parser("trial", allow_abbrev=False)
    for key in ("design", "problem", "out"):
        trial_parser.add_argument("--" + key, type=Path, required=True)
    trial_parser.add_argument("--save-endpoint", action="store_true")
    trial_parser.add_argument("--source-inference-seed", type=int,
                              help="転移元の推論だけに使う絶対 seed")
    trial_parser.add_argument("--islands", type=int, default=8)
    trial_parser.add_argument("--particles-per-island", type=int, default=2048)
    trial_parser.add_argument("--kernel", choices=("block", "o38", "o39"), default="block")
    score_parser = sub.add_parser("score", allow_abbrev=False)
    score_parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "score":
        return score(args.out)
    trial(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
