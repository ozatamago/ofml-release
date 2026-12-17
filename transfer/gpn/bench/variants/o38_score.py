"""O38 の転移元試験・固定列再生を、既存の対応記録と比較する。"""
import argparse
import json
from pathlib import Path

import numpy as np

from . import o36_source as O
from . import o37_transfer as T
from . import p2_slots_models as M
from . import p2_slots_records as R
from . import reduced_slots as S


def need(ok, message):
    if not ok:
        raise ValueError(message)


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def matched(old, new):
    for key in ("model", "rep", "teacher_seed", "problem_sha256", "design_md5",
                "noise_sd", "jitter", "pair_budget", "carry_budget",
                "move_internal_budget", "device", "jax", "jaxlib", "numpy"):
        need(old[key] == new[key], f"対応条件が異なる {key}")
    need(old["noise_sd"] == 0.10 and new["move_internal_budget"] == 1e-4,
         "雑音または照合予算が不正")
    need(old["settings"].get("kernel", "block") == "block"
         and old["settings"]["sweeps"] == 96 and old["step_table"] == M.step_table(),
         "対照の移動設定が不正")
    need(new["settings"] == vars(M.Settings(sweeps=8, segment=8, kernel="o38"))
         and new["step_table"] == M.o38_table() and new["stop_on_nonfinite_proposal"],
         "処置の移動設定が不正")
    for key in ("grid", "islands", "per_island", "slot_width", "segment", "chunk_mb"):
        need(old["settings"][key] == new["settings"][key], f"粒子設定が異なる {key}")


def check(c, budget):
    need(c["budget"] == budget and c["particles"] == 8 * 2048
         and c["exceeded"] == c["nonfinite"] == 0
         and 0 <= c["max_abs"] <= budget, "数値照合が不正")


def joint(j, moved):
    check(j["check"], S.MOVE_INTERNAL_BUDGET)
    attempts = np.asarray(j["attempts"])
    accepts = np.asarray(j["accepts"])
    fallback = np.asarray(j["fallback"])
    expected = np.asarray(moved, dtype=int) * 4 * 2048
    need(np.array_equal(attempts, expected)
         and accepts.shape == fallback.shape == (8,)
         and np.all((0 <= accepts) & (accepts <= attempts))
         and np.all((0 <= fallback) & (fallback <= attempts))
         and j["nonfinite"] == [0] * 8, "全型同時提案の計数が不正")
    motion = np.asarray(j["net_msjd_by_type"])
    need(motion.shape == (8, 5) and np.isfinite(motion).all()
         and np.all(motion >= 0), "全型同時提案の移動距離が不正")


def source(directory, rep, treated):
    cfg, value = O.read_endpoint(directory, "treated", rep)
    f = json.loads((directory / "final.json").read_text())
    stages = T.verify_stage_records(directory / "stages.jsonl", f, 8, 2048)
    for key in ("initial_full_check", "full_check"):
        check(f[key], S.PAIR_BUDGET)
    if treated:
        need(R.digest(directory / "source_endpoint.npz") == f["sha256"]["source_endpoint.npz"],
             "転移元終点のハッシュ不一致")
        for row in stages:
            joint(row["joint_move"], [True] * 8)
    last = stages[-1]
    by_name = {}
    for island in last["last_move_motion"]:
        for item in island["blocks"]:
            by_name.setdefault(item["type_name"], []).append(item["msjd"])
    names = [b["type_name"] for b in last["last_move_motion"][0]["blocks"]]
    need(len(names) == 5 and set(names) == set(M.TYPES), "OFML の型順を復元できない")
    acceptance = np.asarray(last["acceptance_last_segment"])
    value.update(logz_range=float(np.ptp(last["island_logz"])),
                 root_acceptance={t: float(np.median(acceptance[:, names.index(t)]))
                                  for t in ("A", "B")},
                 root_net_msjd={t: float(np.median(by_name[t])) for t in ("A", "B")})
    if treated:
        value["joint_final_stage"] = last["joint_move"]
    return cfg, value


def replay(directory, treated):
    f = json.loads((directory / "final.json").read_text())
    cfg = f["config"]
    if treated:
        need((f["status"], f["reason"], f["last_committed"], cfg["stop"])
             == ("partial", "trial_stop", 130, 130), "再生試験未完了")
    else:
        need(R.can_skip(directory) and not cfg.get("replay"), "自由 IVR 対照が不正")
    need(cfg["source_mode_effective"] == "tempered" and f["nonfinite_proposals_total"] == 0
         and "output_error" not in f, "対象記録の設定・出力が不正")
    for name in ("predictions.npz", "rounds.jsonl", "stages.jsonl"):
        need(R.digest(directory / name) == f["sha256"][name], f"出力ハッシュ不一致 {name}")
    for key, budget in (("carried_check", S.CARRY_BUDGET), ("full_check", S.PAIR_BUDGET)):
        check(f["source_endpoint"][key], budget)
    rr = rows(directory / "rounds.jsonl")
    end = 50 if treated else 200
    need([r["global_n"] for r in rr] == list(range(81, 81 + end))
         and [r["t"] for r in rr] == list(range(1, end + 1)), "対象観測行が不正")
    for r in rr:
        need(r["phase"] == "target" and not any(r["island_nonfinite_proposals"]),
             "対象観測に異常")
        moved = r["island_moved"]
        for name, budget in (("prefix", S.PAIR_BUDGET), ("full", S.PAIR_BUDGET),
                             ("carried", S.CARRY_BUDGET), ("move_internal", S.MOVE_INTERNAL_BUDGET)):
            expected = ((name != "prefix" or r["library_changed"])
                        and (name != "move_internal" or any(moved)))
            c = r["checks"][name]
            need((c is not None) == expected, f"対象の照合が欠落または余分 {name}")
            if c is not None:
                check(c, budget)
        if treated and any(moved):
            joint(r["joint_move"], moved)
    need([s["t"] for s in f["steps"]] == list(range(end + 1)), "評価時点が不正")
    with np.load(directory / "predictions.npz", allow_pickle=False) as a:
        need(np.array_equal(a["s0_t"], np.arange(end + 1))
             and np.array_equal(a["s0_global_n"], 80 + np.arange(end + 1)),
             "予測時点が不正")
        mu = a["s0_island_mean"][26:51]
        var = a["s0_island_variance"][26:51]
        pit = a["s0_pit"][26:51]
        need(mu.shape == var.shape == (25, 8, 640) and pit.shape == (25, 640)
             and np.all(var > 0) and np.all((pit >= 0) & (pit <= 1)), "予測配列が不正")
        z2 = (((mu - a["truth_tgt"]) ** 2) / var).mean(axis=2)
        need(np.all(z2 > 0) and np.isfinite(z2).all(), "島別 z² が不正")
        loss = float(np.median(np.abs(np.log(z2)), axis=1).mean())
        h = float(np.mean((pit >= 0.025) & (pit <= 0.975)))
    times = np.array([r["seconds_before_write"] for r in rr])
    need(np.isfinite(times).all() and np.all(times > 0), "観測時間が不正")
    value = dict(H=h, E=abs(h - 0.95), L=loss,
                 N=float(np.mean([s["nrmse"]["all"] for s in f["steps"][26:51]])),
                 first50=float(times[:50].sum()), all_rounds=float(times.sum()),
                 target_process=f["total_seconds"], source=f["source_endpoint"]["source_seconds"])
    return cfg, rr, value


def main():
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("mode", choices=("source", "replay"))
    for key in ("control", "treated"):
        ap.add_argument("--" + key, required=True, type=Path)
    a = ap.parse_args()
    results, gains, guards = {}, {}, []
    reps = O.REPS if a.mode == "source" else (0, 32)
    for rep in reps:
        part = Path("ofml") / f"rep_{rep:02d}"
        dc, dt = a.control / part, a.treated / part
        if a.mode == "source":
            old, c = source(dc, rep, False)
            new, t = source(dt, rep, True)
            gain = c["loss"] - t["loss"]
            guard = (t["nrmse"] <= 1.10 * c["nrmse"]
                     and t["coverage_error"] <= c["coverage_error"] + 0.03)
        else:
            old, rc, c = replay(dc, False)
            new, rt, t = replay(dt, True)
            need(new["replay"]["manifest"] == R.digest(dc / "final.json"),
                 "再生元の台帳不一致")
            for left, right in zip(rc[:50], rt, strict=True):
                for key in ("t", "candidate", "visit", "problem_cell", "y"):
                    need(left[key] == right[key], f"再生列が異なる {key}")
            fixed = max(0.0, t["target_process"] - t["all_rounds"])
            t["estimated_full_seconds"] = (t["source"] + fixed
                                           + t["first50"] / c["first50"] * c["all_rounds"])
            t["within_speed_reference"] = t["estimated_full_seconds"] <= 4496
            gain = c["L"] - t["L"]
            guard = (t["E"] <= max(0.025, c["E"] + 0.01) and t["N"] <= 1.10 * c["N"]
                     and gain >= (np.log(1.10) if rep == 0 else -np.log(1.25)))
        need(old["rep"] == new["rep"] == rep, "rep 不一致")
        matched(old, new)
        gains[rep] = gain
        guards.append(guard)
        results[rep] = dict(control=c, treated=t, gain=gain, guard=bool(guard))
    ok = all(guards)
    if a.mode == "source":
        ok = (ok and min(gains[0], gains[3]) >= -np.log(1.10)
              and (gains[0] + gains[3]) / 2 >= np.log(1.10)
              and min(gains[32], gains[22]) >= -np.log(1.25))
    print(R.require_json(dict(passed=bool(ok), results=results)))
    return 0 if ok else 3


if __name__ == "__main__":
    raise SystemExit(main())

