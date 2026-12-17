"""転移元の型別幅の選択、温度段記録の検証、対応短期試験の採点。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


WIDTHS = (0.03, 0.10, 0.30)
TYPES = {"A", "B", "C1", "C2", "M"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def select(island_esjd, previous):
    scores = np.asarray(island_esjd, dtype=np.float64)
    previous = np.asarray(previous, dtype=np.float64)
    bank = np.asarray(WIDTHS)
    require(previous.ndim == 1 and previous.size > 0
            and np.isin(previous, bank).all(), "前段の幅が不正")
    require(scores.ndim == 3 and scores.shape[0] > 0
            and scores.shape[1:] == (len(bank), len(previous))
            and np.isfinite(scores).all() and np.all(scores >= 0),
            "幅別・型別の二乗移動距離が不正")
    means = scores.mean(axis=0)
    require(np.isfinite(means).all(), "幅別平均が非有限")
    maximum = means.max(axis=0)
    previous_index = np.searchsorted(bank, previous)
    keep = means[previous_index, np.arange(len(previous))] == maximum
    return np.where(keep, previous, bank[np.argmax(means, axis=0)])


def verify(rows, islands, sweeps):
    require(len(rows) > 0 and sweeps > len(WIDTHS), "温度段またはスイープ数が不正")
    previous = np.full(len(TYPES), 0.30)
    names = tuple(rows[0]["width_trial"]["type_names"])
    require(len(names) == len(TYPES) and set(names) == TYPES, "型名が不正")
    for row in rows:
        trial = row["width_trial"]
        require(tuple(trial["type_names"]) == names
                and tuple(trial["candidates"]) == WIDTHS
                and trial["sweeps"] == sweeps
                and np.array_equal(trial["applied"], previous),
                "測定幅、型順、または前段からの幅の引継ぎが不正")
        scores = np.asarray(trial["island_esjd"])
        require(scores.shape == (islands, len(WIDTHS), len(names)),
                "島別の幅測定の形状が不正")
        previous = select(scores, previous)
        require(np.array_equal(trial["next_width"], previous), "次段幅の再計算が不一致")
        require("joint_move" not in row, "O39 の転移元に方向別更新が混在")


def score(control, treated):
    from . import o36_source as O
    from . import o38_score as Q
    from . import p2_slots_models as M
    from . import p2_slots_records as R
    from . import reduced_slots as S

    results = {}
    gains = {}
    accuracy = True
    within_cost = True
    for rep in O.REPS:
        part = Path("ofml") / f"rep_{rep:02d}"
        pair = []
        configs = []
        seeds = []
        for root, kernel in ((control, "block"), (treated, "o39")):
            directory = root / part
            # 两腕とも型別核。O38の方向別更新用の採点分岐には入らない。
            cfg, value = Q.source(directory, rep, False)
            final = json.loads((directory / "final.json").read_text())
            require(R.digest(directory / "source_endpoint.npz")
                    == final["sha256"]["source_endpoint.npz"], "終点ハッシュ不一致")
            require(cfg["settings"] == vars(M.Settings(kernel=kernel))
                    and cfg["step_table"] == M.step_table()
                    and cfg["ess_floor"] == O.ESS_FLOOR
                    and cfg["max_stages"] == O.MAX_STAGES
                    and cfg["stop_on_nonfinite_proposal"] is True
                    and cfg["noise_sd"] == 0.10
                    and cfg["move_internal_budget"] == S.MOVE_INTERNAL_BUDGET == 1e-4
                    and cfg["carry_budget"] == S.CARRY_BUDGET
                    and cfg["pair_budget"] == S.PAIR_BUDGET
                    and "H100" in cfg["device"], "正式短期試験の設定が不正")
            require(np.isfinite(value["seconds"]) and 0 < value["seconds"] <= 1800,
                    "実行時間が不正")
            configs.append(cfg)
            seeds.append(final["effective_seed"])
            pair.append(value)
        for key in ("model", "rep", "teacher_seed", "problem_sha256", "design_md5",
                    "noise_sd", "jitter", "sources", "trial_sha256", "device",
                    "jax", "jaxlib", "numpy"):
            require(configs[0][key] == configs[1][key], f"対応条件が不一致 {key}")
        require(seeds[0] == seeds[1], "推論seedが不一致")
        c, t = pair
        gains[rep] = c["loss"] - t["loss"]
        guard = (t["coverage_error"] <= c["coverage_error"] + 0.03
                 and t["nrmse"] <= 1.10 * c["nrmse"])
        cost = t["seconds"] <= c["seconds"]
        accuracy = accuracy and guard
        within_cost = within_cost and cost
        results[rep] = dict(control=c, treated=t, gain=gains[rep],
                            guard=bool(guard), within_cost=bool(cost))
    accuracy = (accuracy and min(gains[0], gains[3]) >= -np.log(1.10)
                and (gains[0] + gains[3]) / 2 >= np.log(1.10)
                and min(gains[32], gains[22]) >= -np.log(1.25))
    passed = bool(accuracy and within_cost)
    print(R.require_json(dict(pass_accuracy=bool(accuracy),
                              pass_cost=bool(within_cost),
                              passed=passed, results=results)))
    return 0 if passed else 3


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--control", type=Path, required=True)
    parser.add_argument("--treated", type=Path, required=True)
    args = parser.parse_args()
    return score(args.control, args.treated)


if __name__ == "__main__":
    raise SystemExit(main())
