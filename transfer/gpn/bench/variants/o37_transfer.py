"""温度1のO36-S終点を検証し、逐次対象更新の初期状態として確定する。"""
from copy import copy
import json
from pathlib import Path
import shutil

import numpy as np

from . import o36_source as O
from . import p2_slots_production as P
from . import p2_slots_records as R
from . import reduced_slots as S


def require(ok, message):
    if not ok:
        raise ValueError(message)


def verify_discrepancy_policy(src, config):
    policy = S.finite_discrepancy_policy()
    key = "finite_discrepancy_policy"
    require(src.get(key) == policy and config.get(key) == policy,
            "転移元、対象または実行コードの有限差の方針が不一致")


def valid_stage_check(name, check, particles, budget):
    count = check["exceeded"]
    maximum = check["max_abs"]
    return (check["particles"] == particles and check["budget"] == budget
            and type(count) is int and 0 <= count <= particles
            and type(maximum) in (float, int) and np.isfinite(maximum)
            and maximum >= 0 and ((count > 0) == (maximum > budget))
            and not S.comparison_failed(name, check))


def verify_stage_records(path, final, k, p):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    require(1 <= len(rows) == final["stages"] <= O.MAX_STAGES, "温度段数が不正")
    previous = 0.0
    for i, row in enumerate(rows, 1):
        power = row["power"]
        require(row["stage"] == i and row["previous_power"] == previous
                and previous < power <= 1.0, "温度列が不正")
        ess = np.asarray(row["ess_ratio"])
        require(ess.shape == (k,) and np.all(ess >= O.ESS_FLOOR - 1e-12)
                and np.all(ess <= 1.0 + 1e-12), "温度段のESSが不正")
        for key, budget in (("carried_check", S.CARRY_BUDGET),
                            ("move_internal_check", S.MOVE_INTERNAL_BUDGET)):
            check = row[key]
            name = key[:-len("_check")]
            require(valid_stage_check(name, check, k * p, budget),
                    "温度段の数値照合が不正")
        R.require_json(row)
        previous = power
    require(previous == final["power"] == 1.0, "最終温度が1でない")
    settings = final.get("config", {}).get("settings", {})
    if settings.get("kernel") == "o39":
        from . import o39_width
        o39_width.verify(rows, k, settings["sweeps"])
    return rows


def install(run, config, source, output):
    source, output = Path(source), Path(output)
    require(not run.private and run.n == 0 and not run.steps, "転移元の二重適用")
    manifest = source / "final.json"
    require(R.digest(manifest) == config["source_manifest_sha256"], "終点台帳が変化した")
    final = json.loads(manifest.read_text())
    src = final["config"]
    verify_discrepancy_policy(src, config)
    require("xla_flags" in src and "xla_flags" in config,
            "転移元または対象の XLA_FLAGS が未記録")
    for flags in (src["xla_flags"], config["xla_flags"]):
        require(flags is None or isinstance(flags, str),
                "XLA_FLAGS の記録形式が不正")
    require(src["xla_flags"] == config["xla_flags"],
            "転移元と対象の XLA_FLAGS が不一致")
    n = run.n0
    require(final["status"] == "complete" and final["reason"] == "source_trial_finished"
            and final["last_committed"] == n and final["nonfinite_proposals_total"] == 0,
            "転移元が正常終了していない")
    require(src["version"] == O.VERSION
            and src["trial_sha256"] == src["sources"]["o36_source.py"]
            and src["ess_floor"] == O.ESS_FLOOR and src["max_stages"] == O.MAX_STAGES,
            "転移元の実装または温度設定が不一致")
    from . import o41_target
    require(src["settings"] == o41_target.source_settings(config["settings"]),
            "転移元の核、スイープ数または計算設定が不一致")
    source_code_match = o41_target.verify_sources(src["sources"], config["sources"])
    replay = config.get("replay") or {}
    if ("o45_root_slice" in config or replay.get("donor_kernel") == "o41"
            or "source_inference_seed" in config):
        require(source_code_match == "current"
                and src["trial_sha256"] == R.digest(O.__file__),
                "固定列の比較には同じ作業木で生成した転移元終点を要する")
    for key in ("model", "rep", "problem_sha256", "design_md5", "teacher_seed",
                "noise_sd", "jitter", "device", "jax", "jaxlib", "numpy",
                "pair_budget", "move_internal_budget", "carry_budget",
                "stop_on_nonfinite_proposal"):
        require(src[key] == config[key], f"転移元と対象の {key} が不一致")
    from . import p2_slots_models as M
    expected_source = (M.o38_table() if config["settings"].get("kernel") == "o38"
                       else M.step_table())["source"]
    if config["settings"].get("kernel") == "o38":
        for row in verify_stage_records(source / "stages.jsonl", final,
                                        run.blocks[0].system.k,
                                        run.blocks[0].system.core.p):
            check = row["joint_move"]["check"]
            require(check["budget"] == S.MOVE_INTERNAL_BUDGET
                    and check["particles"] == run.blocks[0].system.b.n_particles
                    and check["nonfinite"] == check["exceeded"] == 0
                    and not any(row["joint_move"]["nonfinite"]),
                    "転移元の全型同時移動の照合が不正")
    require(src["stop_on_nonfinite_proposal"] is True
            and src["step_table"]["source"] == config["step_table"]["source"]
            and src["step_table"]["source"] == expected_source,
            "転移元の停止規則または幅表が不一致")
    names = ("stages.jsonl", "source_endpoint.npz", "predictions.npz")
    for name in names:
        require(R.digest(source / name) == final["sha256"][name], f"{name} が破損")

    block, = run.blocks
    system = copy(block.system)
    core = copy(system.core)
    eng = system.engine
    k, p = core.k, core.p
    target_seed = core.seed
    expected_seed = M.source_seed(run.prob.seed, config.get("source_inference_seed"))
    # 旧形式の終点で記録が省略された場合に許すのは、従来の既定値だけである。
    recorded_seed = src.get("source_inference_seed", run.prob.seed + 4)
    require(core.n_initial == n and target_seed == run.prob.seed + 4,
            "対象の初期観測数または推論 seed が不一致")
    require(type(recorded_seed) is int and type(final["effective_seed"]) is int
            and expected_seed == recorded_seed == final["effective_seed"],
            "転移元の推論 seed が不一致")
    cells = run.prob.src_cells.tolist()
    ys = run.prob.src_y.tolist()
    entry = eng.entry(tuple(sorted(set(system.entry.cells).union(cells))))
    view = entry.backend
    rows = verify_stage_records(source / "stages.jsonl", final, k, p)
    if config["settings"].get("kernel") in ("o41", "o43", "o44"):
        require(all("width_trial" not in row and "joint_move" not in row for row in rows),
                "対象核が要求する転移元段記録が block96 と不一致")
    with np.load(source / "source_endpoint.npz", allow_pickle=False) as data:
        for name, expected in (("cells", cells), ("ys", ys), ("entry_cells", entry.cells),
                               ("ids", entry.ids)):
            require(np.array_equal(data[name], expected), f"終点の {name} が不一致")
        white, ll, weights = data["latent"], data["ll"], data["weights"]
        ancestry, logz = data["lineage0"], data["logz"]
    require(white.shape == (k * p, entry.form.size) and white.dtype == np.float64
            and ll.shape == (k * p,) and ll.dtype == np.float64, "終点の粒子配置が不正")
    require(weights.shape == (k * p,) and weights.dtype == np.float64
            and np.all(weights == 1.0 / (k * p)), "最終再標本化後の重みが不正")
    require(ancestry.shape == (k * p,) and ancestry.dtype.kind in "iu"
            and np.array_equal(ancestry // p, np.arange(k * p) // p),
            "初期系統の島番号が不正")
    counts = [int(np.unique(row).size) for row in ancestry.reshape(k, p)]
    require(counts == rows[-1]["island_lineages0"], "初期系統数が不一致")
    require(logz.shape == (k,) and np.array_equal(logz, rows[-1]["island_logz"]),
            "終点の島別対数周辺尤度が不一致")
    for value in (white, ll, logz):
        R.finite(value, "転移元終点")

    core.b = view
    core.observed = [entry.local[c] for c in cells]
    core.ys = ys
    core.latent = view.shard_particles(white)
    reduced = S.particle_values(view.loglik(core.latent, *core.padded()), view)
    state = (entry, core.latent)
    carry = S.checked_pair("carried", view, reduced, ll, S.CARRY_BUDGET,
                           {"restored": state}, k)
    core.ll = reduced
    core._raw = np.full((k, p), -np.log(p))
    core.logw = np.log(weights)
    core.lineage0 = ancestry
    core.lineage_src = np.arange(k * p)
    core.n_rej = len(rows)
    system.core, system.entry, system.observed = core, entry, cells
    system.completion = eng.transfer(entry, eng.full, public=True)
    # core は未確定の複製。t=0 の公開補完に限り転移元と同じ鍵を使う。
    core.seed = expected_seed
    try:
        completion_seed = system.seed_for(n, 22)
    finally:
        core.seed = target_seed
    system.latent = system.completion(core.latent, completion_seed)
    full = S.checked_pair("full", system.b, system.b.loglik(system.latent, *system.padded()),
                          core.ll, S.PAIR_BUDGET,
                          {"public": (eng.cat.full, system.latent), "reduced": state}, k)

    q = run.predict(0, system)
    metrics, cov = P.evaluate([q], run.prob, 0)
    with np.load(source / "predictions.npz", allow_pickle=False) as saved:
        for name, value in (("s0_t", [0]), ("s0_global_n", [n]), ("s0_local_n", [n]),
                            ("truth_tgt", run.prob.truth_tgt),
                            ("target_cells", run.prob.tgt_cells)):
            require(np.array_equal(saved[name], value), f"転移元予測の {name} が不一致")
        # Orchestrator (2026-12-03): the first H100 run of rep 00 stopped here on island_pit although island_mean and
        # island_variance agreed within 1e-10.  A PIT is a steep function of the particle means where the terminal
        # conditional variance is small, so recomputation on a GPU can move it by more than 1e-10.  The moments keep
        # Astra's tolerance; the PIT fields use an absolute tolerance of 1e-6.  The largest differences are recorded.
        differences = {}
        for name in R.FIELDS:
            value = getattr(q, name)
            ref = saved["s0_" + name]
            if ref.shape != (1, *value.shape):
                raise S.NumericalError("prediction", f"引渡し時の {name} の形が不一致")
            differences[name] = float(np.max(np.abs(value - ref[0])))
            is_pit = name.endswith("pit")
            if not np.allclose(value, ref[0], rtol=0.0 if is_pit else 1e-10,
                               atol=1e-6 if is_pit else 1e-10):
                raise S.NumericalError(
                    "prediction", f"引渡し時の {name} が不一致（最大の差 {differences[name]:.3e}）")

    shutil.copyfile(source / "stages.jsonl", output / "stages.jsonl")
    require(R.digest(output / "stages.jsonl") == final["sha256"]["stages.jsonl"],
            "温度段記録の複写に失敗")
    require(R.digest(manifest) == config["source_manifest_sha256"], "読込み中に台帳が変化")
    new_block = copy(block)
    new_block.system = system
    history = R.History([new_block], run.prob)
    history.append(0, n, n, 0, q)
    run.__dict__.update(blocks=[new_block], history=history, cache=[q],
                        steps=[metrics], cov=cov, logz=logz[None, :].copy(), n=n)
    return dict(power=1.0, stages=len(rows), source_seconds=final["total_seconds"],
                source_inference_seed=expected_seed, target_inference_seed=target_seed,
                source_code_match=source_code_match,
                source_manifest_sha256=config["source_manifest_sha256"],
                endpoint_sha256=final["sha256"]["source_endpoint.npz"],
                carried_check=carry, full_check=full,
                prediction_max_abs_difference=differences,
                first_target_candidate=int(P.C.choose_ivr(cov)))
