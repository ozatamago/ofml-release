"""保存済み P2 問題 1 本・1 モデル・1 デバイスの縮約島推論。"""
from __future__ import annotations

import argparse
from copy import copy
from dataclasses import asdict
import json
import os
from pathlib import Path
import re
from time import perf_counter
import traceback

import numpy as np
import p1_gpn_tools as TL
import p2_common as C


VERSION = "O34.1"
RULES = ("A", "B", "both")


def validate_input(design, prob, rep, grid):
    if design.kind != "p2" or design.info["G"] != grid:
        raise ValueError("P2 設計または格子が不一致")
    if not 0 <= rep < 40 or prob.seed != C.teacher_seed(rep):
        raise ValueError("rep と teacher seed が不一致")
    if design.md5 != prob.design_md5:
        raise ValueError("問題と設計の MD5 が不一致")
    for stored, expected in ((prob.src_cells, design.src_cells()),
                             (prob.tgt_cells, design.tgt_flat_cells()),
                             (prob.tgt_protocol, design.tgt_protocol())):
        if stored.dtype.kind not in "iu" or not np.array_equal(stored, expected):
            raise ValueError("保存済みセルまたはプロトコルの順序が不一致")
    if (prob.truth.shape != (design.n_candidates,)
            or prob.src_y.shape != prob.src_cells.shape
            or prob.tgt_noise.shape != (design.n_tgt_cells, C.T_ADAPT + 1)):
        raise ValueError("真値・source・雑音表の形状が不一致")
    if grid == 64 and (len(prob.src_cells), design.n_tgt_cells) != (80, 640):
        raise ValueError("本番の観測数または対象セル数が不一致")
    for a in (prob.truth, prob.src_y, prob.tgt_noise):
        if a.dtype != np.float64 or not np.isfinite(a).all():
            raise ValueError("入力配列の型または値が不正")


def source_hash():
    from . import p2_slots_records as R
    folder = Path(__file__).resolve().parent
    root = Path(C.__file__).resolve().parent
    import ofml_gpn
    pkg = Path(ofml_gpn.__file__).resolve().parent
    paths = [Path(C.__file__), Path(TL.__file__), root / "p1_common.py"]
    paths.extend(folder / (name + ".py") for name in (
        "p2_slots_production", "p2_slots_models", "p2_slots_records", "reduced_slots",
        "island_smc", "reduced_device", "reduced_library", "observed_geometry",
        "o36_source", "o37_transfer", "o38_move", "o38_replay", "o39_width",
        "o41_target", "o43_increment"))
    paths.extend(sorted(pkg.rglob("*.py")))
    return {str(p.relative_to(pkg)) if p.is_relative_to(pkg) else p.name: R.digest(p)
            for p in paths}


def evaluate(cache, prob, t):
    from . import p2_slots_records as R
    mean, cov, pit = R.global_prediction(cache)
    var = cov.diagonal()
    metrics = dict(t=t, nrmse=C.nrmse_all_groups(mean, prob),
                   coverage=TL.coverage_from_pit(pit),
                   z2=float(np.mean((mean - prob.truth_tgt)**2 / var)),
                   mean_var=float(var.mean()), max_var=float(var.max()))
    R.require_json(metrics)
    return metrics, cov


class Run:
    def __init__(self, model, design, prob, settings, table, *, stop_on_nonfinite_proposal=False):
        from . import p2_slots_models as M
        from . import p2_slots_records as R
        self.prob = prob
        self.table = table
        self.private = model == "indep"
        self.n0 = 0 if self.private else len(prob.src_cells)
        self.blocks = M.build_blocks(model, design, prob, settings)
        for block in self.blocks:
            block.system.stop_on_nonfinite_proposal = stop_on_nonfinite_proposal
        self.summaries = [R.IslandSummary(b.system) for b in self.blocks]
        self.history = R.History(self.blocks, prob)
        self.cache = [None] * len(self.blocks)
        self.logz = np.zeros((len(self.blocks), settings.islands))
        self.bad_by_system = np.zeros(self.logz.shape, dtype=np.int64)
        self.visits = np.zeros(len(prob.tgt_cells), dtype=np.int64)
        self.owner = np.empty(len(self.visits), dtype=np.int64)
        for j, block in enumerate(self.blocks):
            self.owner[block.candidates] = j
        self.counts_by_phase = {phase: dict.fromkeys(RULES, 0) for phase in ("source", "target")}
        self.steps = []
        self.n = 0
        self.attempt = None
        self.cov = None
        if self.private:
            for j, block in enumerate(self.blocks):
                q = self.predict(j, block.system)
                self.cache[j] = q
                self.history.append(j, 0, 0, 0, q)
            metrics, self.cov = evaluate(self.cache, prob, 0)
            self.steps.append(metrics)

    @property
    def counts(self):
        return {name: sum(counts[name] for counts in self.counts_by_phase.values())
                for name in RULES}

    def predict(self, j, system):
        truth = self.prob.truth_tgt[self.blocks[j].candidates]
        return self.summaries[j](system, truth)

    def round(self, stream):
        """確定観測数の正本は final.json の last_committed である。

        rounds.jsonl は状態確定前に書き込む。割り込み後の集計には、先頭から
        global_n が 1..last_committed の行だけを使う。その後の行または末尾の
        書きかけの行は未確定である。確定範囲内の行の欠落は出力の不整合である。
        """
        from . import p2_slots_records as R
        tick = perf_counter()
        n = self.n + 1
        visits = self.visits.copy()
        phase = "source" if n <= self.n0 else "target"
        candidate = target = None
        if phase == "source":
            j = 0
            cell = int(self.prob.src_cells[n-1])
            backend_cell = cell
            y = float(self.prob.src_y[n-1])
            visit = int(np.count_nonzero(self.prob.src_cells[:n] == cell))
        else:
            replay = getattr(self, "replay", None)
            row_t = n - self.n0
            candidate = (C.choose_ivr(self.cov) if replay is None
                         else replay["rows"][row_t - 1]["candidate"])
            if not 0 <= candidate < len(visits):
                raise ValueError("対象セル番号が範囲外")
            cell = int(self.prob.tgt_cells[candidate])
            target = int(self.prob.tgt_protocol[candidate]) - C.TARGETS[0]
            j = int(self.owner[candidate])
            backend_cell = candidate - int(self.blocks[j].candidates[0]) if self.private else cell
            y = C.observe(self.prob, candidate, visits)
            visit = int(visits[candidate])
            if replay is not None:
                expected = replay["rows"][row_t - 1]
                if replay.get("format") == "o45":
                    actual = [row_t, candidate, cell, visit, float(y).hex()]
                    wanted = [expected[name] for name in
                              ("t", "candidate", "problem_cell", "visit", "y_hex")]
                    if actual != wanted:
                        raise ValueError(f"O45 の固定列が対象 {row_t} 行目で不一致")
                else:
                    from . import o38_replay
                    o38_replay.verify(expected, row_t, candidate, cell, visit, y)
        block = self.blocks[j]
        old = block.system
        local_n = len(old.observed) + 1
        widths = block.widths(self.table, phase)
        if getattr(old.engine, "target_width_trial", False):
            if phase != "target":
                raise ValueError("O41 の逐次更新は対象段階専用")
            if not np.all(old.core.beta == old.core.beta[0]):
                raise ValueError("O41 の確定済み幅が同一系の島間で不一致")
            widths = old.core.beta[0].copy()
        t = n - self.n0 if n >= self.n0 else None
        proposal_counts = [0] * old.k
        self.attempt = dict(global_n=n, local_n=local_n, t=t, phase=phase,
                            system=j, target=target, candidate=candidate, problem_cell=cell,
                            backend_cell=backend_cell, visit=visit, y=y,
                            effective_seed=old.seed, beta_by_type=widths.tolist(),
                            type_names=list(block.original_names),
                            island_nonfinite_proposals=proposal_counts)
        pending = copy(old)
        rec = pending.assimilate(backend_cell, y, beta=widths, proposal_counts=proposal_counts)
        rules = R.ess_rules(rec["island_ess_pre_over_P"])
        inc = np.asarray(rec["island_log_evidence_increment"])
        logz = self.logz.copy()
        logz[j] += inc
        R.finite(logz[j], "島別累積対数正規化定数", "weights")
        pred_started = perf_counter()
        q = self.predict(j, pending)
        cache = self.cache.copy()
        cache[j] = q
        metrics = None
        cov = self.cov
        if t is not None:
            metrics, cov = evaluate(cache, self.prob, t)
        pred_seconds = perf_counter() - pred_started
        core = pending.core
        src_counts = None
        if core.lineage_src is not None:
            src_counts = [int(np.unique(a).size)
                          for a in core.lineage_src.reshape(core.k, core.p)]
        acceptance = rec.get("island_last_acceptance", [None] * core.k)
        row = dict(self.attempt, island_ess=rec["island_ess_pre_over_P"],
                   rules=rules, island_logz_increment=inc.tolist(), island_logz=logz[j].tolist(),
                   island_resampled=rec["island_resampled"], island_moved=rec["island_moved"],
                   beta_used=rec["beta_used"], acceptance_last_segment=acceptance,
                   acceptance_segment_length=pending.b.pcn_segment_length,
                   island_lineages0=rec["island_lineages0"], island_lineages_src=src_counts,
                   slot_cell=rec["local_cell"], library_changed=rec["library_changed"],
                   slot_widths=rec["slot_widths"], live_widths=rec["live_widths"],
                   checks=rec["checks"], phases=rec["timing_by_phase"],
                   assimilation_seconds=rec["assim_seconds"],
                   move_seconds=rec.get("rejuv_seconds", 0.0),
                   prediction_seconds=pred_seconds, metrics=metrics,
                   peak_bytes=R.peak_bytes(pending.b.devices),
                   seconds_before_write=perf_counter()-tick)
        if "root_slice" in rec:
            row["root_slice"] = rec["root_slice"]
        if "joint_move" in rec:
            row["joint_move"] = rec["joint_move"]
        if "width_trial" in rec:
            row["width_trial"] = rec["width_trial"]
        if "increment_tempering" in rec:
            row["increment_tempering"] = rec["increment_tempering"]
        line = R.require_json(row)

        blocks = self.blocks.copy()
        blocks[j] = copy(block)
        blocks[j].system = pending
        history = copy(self.history)
        history.rows = self.history.rows.copy()
        history.rows[j] = history.rows[j].copy()
        history.append(j, n, local_n, -1 if t is None else t, q)
        steps = self.steps if metrics is None else [*self.steps, metrics]
        counts = self.counts_by_phase.copy()
        counts[phase] = {key: counts[phase][key] + int(rules[key]) for key in RULES}
        bad = self.bad_by_system.copy()
        bad[j] += rec["island_nonfinite_proposals"]
        next_state = dict(blocks=blocks, visits=visits, cache=cache, logz=logz, cov=cov,
                          history=history, steps=steps, counts_by_phase=counts,
                          bad_by_system=bad, n=n, attempt=None)
        stream.write(line + "\n")
        stream.flush()
        self.__dict__.update(next_state)
        return row


def run_totals(run, complete):
    """除外は確定観測について評価する。提案件数には未確定分の内訳も残す。"""
    def excluded(counts):
        return {key: True if count else False if complete else None
                for key, count in counts.items()}

    committed = run.bad_by_system
    total = committed.copy()
    if run.attempt is not None:
        total[run.attempt["system"]] += run.attempt["island_nonfinite_proposals"]
    counts = run.counts
    return dict(last_committed=run.n, steps=run.steps,
                n_by_system=[len(b.system.observed) for b in run.blocks],
                hit_counts=counts, hit_counts_by_phase=run.counts_by_phase,
                excluded=excluded(counts), excluded_target=excluded(run.counts_by_phase["target"]),
                nonfinite_proposals_committed=int(committed.sum()),
                nonfinite_proposals_total=int(total.sum()),
                nonfinite_proposals_by_system_island=total.tolist(),
                uncommitted_attempt=run.attempt, target_visits=run.visits.tolist())


def failure_record(error, run):
    from . import reduced_slots as slots
    # この二つは変更対象外の IslandSystem.assimilate の送出箇所に対応する。
    upstream = {"nonfinite island log weight": "weights",
                "nonfinite island move": "nonfinite_state"}
    failure = dict(category=getattr(error, "category", upstream.get(str(error), "other")),
                   reason=str(error), type=type(error).__name__,
                   attempted=None if run is None else run.attempt,
                   last_committed=0 if run is None else run.n)
    if isinstance(error, slots.LikelihoodError):
        failure.update(comparison=error.name, check=error.check, island=error.island,
                       states=error.states,
                       violation="nonfinite" if error.check["nonfinite"] else "budget_exceeded")
    if run is not None and run.attempt is not None:
        j = run.attempt["system"]
        old = run.blocks[j].system
        failure.update(previous_backend_cells=old.observed, previous_y=old.ys,
                       previous_visits=run.visits.tolist(),
                       previous_island_logz=run.logz[j].tolist())
    return failure


def execute(directory, config, design, prob, settings, table, *, source_directory=None):
    from . import p2_slots_records as R
    started = perf_counter()
    final = dict(status="partial", reason="started", config=config, last_committed=0,
                 host=TL.host_info(), excluded=None, excluded_target=None,
                 nonfinite_proposals_total=0, nonfinite_proposals_committed=0)
    final_path = directory / "final.json"
    TL.save_json_atomic(final_path, final)
    run = None
    exit_code = 0

    def record_numerical(error):
        failure = failure_record(error, run)
        TL.save_json_atomic(directory / "failure.json", failure)
        final.update(status="numerical_failure", reason=str(error),
                     category=failure["category"])

    try:
        run = Run(config["model"], design, prob, settings, table,
                  stop_on_nonfinite_proposal=config.get("stop_on_nonfinite_proposal", False))
        run.replay = config.get("replay")
        if config.get("o45_root_slice", False):
            for block in run.blocks:
                eng = block.system.engine
                actual = {block.original_names[t] for t in eng.roots}
                expected = set(block.original_names).intersection(("A", "B"))
                if not expected or actual != expected or not eng.target_width_trial:
                    raise ValueError("O45 の根の型または対象核が不一致")
                eng.o45_root_slice = True
        final["systems"] = [
            dict(system=j, seed=b.system.seed, protocol=b.protocol, term=b.term,
                 canonical_types=[t.name for t in b.system.b.graph.types],
                 original_types=list(b.original_names), buckets=list(b.system.b.n_max_buckets))
            for j, b in enumerate(run.blocks)]
        final["setup_seconds"] = perf_counter() - started
        limit = config["stop"]
        end = config["planned_observations"] if limit is None else limit
        if config.get("source_mode_effective") == "tempered":
            from .o37_transfer import install
            final["source_endpoint"] = install(
                run, config, Path(source_directory), directory)
            final["last_committed"] = run.n
            TL.save_json_atomic(final_path, final)
        with (directory / "rounds.jsonl").open("x", encoding="utf-8") as stream:
            while run.n < end:
                run.round(stream)
        if limit is None:
            if len(run.steps) != C.T_ADAPT + 1:
                raise RuntimeError("評価時点数が 201 と異なる")
            aulc = {group: C.aulc(np.array([s["nrmse"][group] for s in run.steps]))
                    for group in C.GROUPS}
            R.require_json(aulc)
            final["aulc"] = aulc
        final.update(status="complete" if limit is None else "partial",
                     reason="finished" if limit is None else "trial_stop")
    except (FloatingPointError, np.linalg.LinAlgError) as error:
        record_numerical(error)
        exit_code = 2
    except (Exception, KeyboardInterrupt) as error:
        final.update(status="partial", reason=type(error).__name__ + ": " + str(error),
                     traceback=traceback.format_exc())
        exit_code = 1

    if run is not None:
        final.update(run_totals(run, final["status"] == "complete"))
        try:
            run.history.save(directory / "predictions.npz")
            final["sha256"] = {
                name: R.digest(directory / name)
                for name in ("rounds.jsonl", "predictions.npz", "stages.jsonl")
                if (directory / name).is_file()}
        except (Exception, KeyboardInterrupt) as error:
            final.update(output_error=type(error).__name__ + ": " + str(error),
                         output_traceback=traceback.format_exc())
            if exit_code == 0:
                final.update(status="partial", reason="output_error")
                final.update(run_totals(run, False))
                exit_code = 1
    if config.get("source_mode_effective") == "tempered" and run is not None:
        final["hit_counts_by_phase"] = dict(final["hit_counts_by_phase"], source=None)
        final["hit_counts"] = None
        final["excluded"] = None
        final["rounds_first_global_n"] = run.n0 + 1
    final["total_seconds"] = perf_counter() - started
    try:
        R.require_json(final)
    except FloatingPointError as error:
        if exit_code != 2:
            record_numerical(error)
        # 個々の観測行は書き込み前に検証済み。非有限の最終集計は公開しない。
        final = {key: final[key] for key in
                 ("status", "reason", "category", "last_committed",
                  "nonfinite_proposals_total", "nonfinite_proposals_committed")}
        final["excluded"] = final["excluded_target"] = None
        exit_code = 2
    TL.save_json_atomic(final_path, final)
    print(json.dumps(dict(path=str(final_path), status=final["status"],
                          last_committed=final["last_committed"])), flush=True)
    return exit_code


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    ap.add_argument("--model", choices=("ofml", "indep"), required=True)
    for key in ("design", "problem", "out"):
        ap.add_argument("--" + key, type=Path, required=True)
    ap.add_argument("--grid", type=int, default=64)
    ap.add_argument("--islands", type=int, default=8)
    ap.add_argument("--particles-per-island", type=int, default=2048)
    ap.add_argument("--sweeps", type=int, default=96)
    ap.add_argument("--segment-length", type=int, default=8)
    ap.add_argument("--slot-width", type=int, default=16)
    ap.add_argument("--chunk-mb", type=int, default=4096)
    ap.add_argument("--step-table", type=Path)
    ap.add_argument("--problem-sha256")
    ap.add_argument("--stop", type=int)
    ap.add_argument("--stop-on-nonfinite-proposal", action="store_true",
                    help="当該観測の移動で非有限の提案が 1 件以上あれば数値停止する")
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--platform", choices=("cpu", "gpu"), default="gpu")
    ap.add_argument("--source-mode", choices=("sequential", "tempered"),
                    default="sequential")
    ap.add_argument("--source-endpoint", type=Path)
    ap.add_argument("--source-inference-seed", type=int,
                    help="固定列試験で受け入れる転移元終点の絶対 seed")
    ap.add_argument("--kernel", choices=("block", "o38", "o39", "o41", "o43", "o44"),
                    default="block")
    ap.add_argument("--replay-from", type=Path)
    ap.add_argument("--o45-root-slice", action="store_true")
    ap.add_argument("--o45-replay-from", type=Path)
    a = ap.parse_args(argv)
    TL.jax_setup("")
    xla_flags = os.environ.get("XLA_FLAGS")
    import jax
    import jaxlib
    jax.config.update("jax_enable_compilation_cache", False)
    from . import p2_slots_models as M
    from . import p2_slots_records as R
    from . import reduced_slots as slots

    devices = jax.local_devices()
    if len(devices) != 1 or devices[0].platform != a.platform or not jax.config.jax_enable_x64:
        ap.error("指定したプラットフォームの単一デバイスと FP64 が必要")
    if a.platform == "gpu" and "H100" not in devices[0].device_kind:
        ap.error("GPU 実行には H100 が必要")
    if a.platform == "cpu" and os.environ.get("OFML_GPN_ALLOW_CPU") != "1":
        ap.error("CPU 試験には OFML_GPN_ALLOW_CPU=1 が必要")
    match = re.fullmatch(r"rep_(\d{2})\.npz", a.problem.name)
    if match is None:
        ap.error("問題名は rep_00.npz から rep_39.npz")
    rep = int(match.group(1))
    settings = M.Settings(a.grid, a.islands, a.particles_per_island, a.sweeps,
                          a.segment_length, a.slot_width, a.chunk_mb, a.kernel)
    settings.validate()
    problem_hash = R.digest(a.problem)
    if a.problem_sha256 is not None and problem_hash != a.problem_sha256.lower():
        ap.error("問題ファイルの SHA-256 が指定値と異なる")
    design = C.load_design(a.design)
    prob = C.load_problem(a.problem)
    validate_input(design, prob, rep, settings.grid)
    if R.digest(a.problem) != problem_hash:
        ap.error("読み込み中に問題ファイルが変更された")
    if a.kernel in ("o41", "o43", "o44"):
        if (a.step_table is not None or not a.stop_on_nonfinite_proposal
                or (a.model == "ofml" and a.source_mode != "tempered")):
            ap.error(f"{a.kernel} は組込み初期幅、非有限提案停止、OFML の block96 温度終点を要する")
    if a.kernel == "o39":
        if (a.step_table is not None or not a.stop_on_nonfinite_proposal
                or (a.platform == "gpu" and (a.sweeps, a.segment_length) != (96, 8))
                or (a.model == "ofml" and a.source_mode != "tempered")):
            ap.error("O39 は組込み幅表、非有限提案停止、OFML の温度終点、GPU では96/8を要する")
    if a.kernel == "o38":
        if (a.step_table is not None or not a.stop_on_nonfinite_proposal
                or (a.sweeps, a.segment_length) != (8, 8)):
            ap.error("O38 は組込み幅表、8 スイープ、区間長 8、非有限提案停止を要する")
        table = M.o38_table()
    else:
        table = M.step_table(None if a.step_table is None else json.loads(a.step_table.read_text()))
    n = C.T_ADAPT + (len(prob.src_cells) if a.model == "ofml" else 0)
    if a.stop is not None and not 0 <= a.stop <= n:
        ap.error(f"--stop は 0..{n}")
    config = dict(version=VERSION, sources=source_hash(), model=a.model, rep=rep,
                  problem_name=a.problem.name, problem_sha256=problem_hash,
                  design_md5=design.md5, teacher_seed=prob.seed,
                  settings=asdict(settings), step_table=table, stop=a.stop,
                  stop_on_nonfinite_proposal=a.stop_on_nonfinite_proposal,
                  planned_observations=n, target_steps=C.T_ADAPT,
                  noise_sd=C.NOISE_SD, jitter=C.JIT, ess_trigger=0.65,
                  exclusion_threshold=R.THRESHOLD,
                  finite_discrepancy_policy=slots.finite_discrepancy_policy(),
                  pair_budget=slots.PAIR_BUDGET, carry_budget=slots.CARRY_BUDGET,
                  move_internal_budget=slots.MOVE_INTERNAL_BUDGET,
                  audit_rounds=os.environ.get("OFML_SLOTS_AUDIT_N", ""),
                  platform=a.platform, device=devices[0].device_kind,
                  jax=jax.__version__, jaxlib=jaxlib.__version__,
                  numpy=np.__version__, x64=True, persistent_cache=False,
                  xla_flags=xla_flags)
    effective = "none" if a.model == "indep" else a.source_mode
    config.update(source_mode_requested=a.source_mode, source_mode_effective=effective)
    if a.source_inference_seed is not None:
        n0 = len(prob.src_cells)
        if (effective != "tempered" or a.kernel not in ("o41", "o44")
                or a.replay_from is None or a.stop not in (n0 + 50, n0 + 200)):
            ap.error("転移元 seed の指定には OFML 温度終点と O41/O44 の固定列を要する")
        try:
            config["source_inference_seed"] = M.source_seed(prob.seed, a.source_inference_seed)
        except ValueError as error:
            ap.error(str(error))
    if a.kernel == "o43":
        from . import o43_increment as I
        config["increment_tempering"] = dict(
            ess_floor=I.ESS_FLOOR, max_stages=I.MAX_STAGES,
            intermediate_sweeps=I.INNER_SWEEPS, final_sweeps=16,
            width_trial_stage="final", temperature_search="remaining_step_halving")
    if a.o45_root_slice or a.o45_replay_from is not None:
        if a.kernel != "o41" or a.replay_from is not None or a.stop is None:
            ap.error("O45 の試験には O41、明示した停止時点、専用の再生入口を使用する")
        if a.platform == "gpu" and a.o45_replay_from is None:
            ap.error("O45 の H100 試験には固定列を要する")
        config["o45_root_slice"] = a.o45_root_slice
    if a.o45_replay_from is not None:
        from . import o41_target
        n0 = len(prob.src_cells) if a.model == "ofml" else 0
        if a.stop != n0 + 50:
            ap.error("O45 の固定列再生では対象50行で停止する")
        config["replay"] = o41_target.o45_plan(a.o45_replay_from, config)
    if a.replay_from is not None:
        from . import o38_replay
        source_rows = len(prob.src_cells) if effective == "tempered" else 0
        eligible = (effective == "tempered"
                    and a.kernel in ("o38", "o39", "o41", "o43", "o44"))
        eligible |= a.model == "indep" and a.kernel in ("o43", "o44")
        target_rows = None if a.stop is None else a.stop - source_rows
        if not eligible or target_rows not in (50, 200):
            ap.error("固定列再生には対応するモデルの全長記録と明示した対象50回または200回停止を要する")
        if target_rows == 200 and not (
                effective == "tempered" and a.kernel in ("o41", "o44")):
            ap.error("対象200回の固定列再生は OFML 温度終点と O41/O44 を要する")
        config["replay"] = o38_replay.plan(
            a.replay_from, config, target_rows=target_rows)
    if (a.source_endpoint is not None) != (effective == "tempered"):
        ap.error("--source-endpoint は OFML の tempered モードで1個指定する")
    if effective == "tempered":
        if not a.stop_on_nonfinite_proposal:
            ap.error("O37-I は非有限提案での停止を要する")
        if a.stop is not None and a.stop < len(prob.src_cells):
            ap.error("一括更新の途中の観測番号では停止できない")
        source_dir = a.source_endpoint.resolve()
        output_dir = (a.out / a.model / a.problem.stem).resolve()
        if (source_dir == output_dir or source_dir in output_dir.parents
                or output_dir in source_dir.parents):
            ap.error("転移元記録と出力先が重複している")
        config["source_manifest_sha256"] = R.digest(source_dir / "final.json")
    try:
        with R.destination(a.out, a.problem.stem, config, a.skip_existing) as directory:
            if directory is None:
                print(f"[skip] {a.model}/{a.problem.stem}", flush=True)
                return 0
            return execute(directory, config, design, prob, settings, table,
                           source_directory=a.source_endpoint)
    except R.CompletedProductionError as error:
        ap.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
