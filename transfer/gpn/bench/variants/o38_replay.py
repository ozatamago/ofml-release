"""全長自由 IVR 記録から対象50行、O41供給元では対象50行または200行を選ぶ。"""
import json
from pathlib import Path

from . import p2_slots_records as R


def plan(directory, config, *, target_rows=50):
    if type(target_rows) is not int or target_rows not in (50, 200):
        raise ValueError("固定列の対象行数は50または200を要する")
    if target_rows == 200 and (
            config.get("source_mode_effective") != "tempered"
            or config.get("target_steps") != 200
            or config.get("stop") != config["planned_observations"]):
        raise ValueError("200行再生には温度終点と対象200回の明示停止を要する")
    directory = Path(directory)
    manifest = directory / "final.json"
    manifest_hash = R.digest(manifest)
    if not R.can_skip(directory):
        raise ValueError("再生元の全長記録またはハッシュが不正")
    f = json.loads(manifest.read_text())
    old = f["config"]
    for key in ("model", "rep", "teacher_seed", "problem_sha256", "design_md5", "noise_sd"):
        if old[key] != config[key]:
            raise ValueError(f"再生元の {key} が不一致")
    if (config["model"] == "ofml"
            and config["settings"].get("kernel") in ("o41", "o44")
            and old["settings"].get("kernel") == "o41"):
        from . import o41_target as T

        if (old.get("source_mode_effective") != "tempered"
                or old.get("replay") is not None or old.get("o45_root_slice", False)
                or (old["settings"]["sweeps"], old["settings"]["segment"]) != (16, 8)
                or old.get("stop_on_nonfinite_proposal") is not True
                or f["reason"] != "finished" or f["nonfinite_proposals_total"] != 0
                or old["target_steps"] != config["target_steps"] or old["target_steps"] != 200
                or old["planned_observations"] != config["planned_observations"]):
            raise ValueError("O47 の供給元は OFML の自由 IVR・O41・全長正常完了を要する")
        trace = directory / "rounds.jsonl"
        n0 = old["planned_observations"] - old["target_steps"]
        rows = [json.loads(line) for line in trace.read_text().splitlines()]
        if (len(rows) != 200
                or any(r["phase"] != "target" or r["t"] != t
                       or r["global_n"] != n0 + t for t, r in enumerate(rows, 1))):
            raise ValueError("O47 の供給元の対象200行が不連続")
        replay = T.o45_plan(directory, config, target_rows=target_rows)
        if (replay["manifest_sha256"] != manifest_hash
                or replay["trace_sha256"] != f["sha256"]["rounds.jsonl"]
                or R.digest(trace) != replay["trace_sha256"]):
            raise ValueError("O47 の固定列の読込み中に供給元が変化した")
        replay["donor_kernel"] = "o41"
        return replay

    if target_rows == 200:
        raise ValueError("200行再生の供給元は OFML の自由 IVR・O41 全長記録を要する")

    private_replay = (config["model"] == "indep"
                      and config["settings"].get("kernel") in ("o43", "o44"))
    expected_source = "none" if private_replay else "tempered"
    if (old.get("source_mode_effective") != expected_source or old.get("replay")
            or old["settings"].get("kernel", "block") != "block"
            or old["settings"]["sweeps"] != 96 or f["nonfinite_proposals_total"]):
        raise ValueError("再生元が O37-I の温度処置と異なる")
    path = directory / "rounds.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    target = [row for row in rows if row["phase"] == "target"]
    if [r["t"] for r in target] != list(range(1, 201)):
        raise ValueError("再生元の対象観測番号が不正")
    fields = ("t", "candidate", "problem_cell", "visit", "y")
    selected = [{key: r[key] for key in fields} for r in target[:50]]
    if R.digest(manifest) != manifest_hash or R.digest(path) != f["sha256"]["rounds.jsonl"]:
        raise ValueError("読込み中に再生元が変化した")
    return dict(manifest=manifest_hash, rounds=f["sha256"]["rounds.jsonl"], rows=selected)


def verify(row, t, candidate, cell, visit, y):
    actual = dict(t=t, candidate=candidate, problem_cell=cell, visit=visit, y=y)
    if actual != row:
        raise ValueError(f"再生観測不一致 {actual} / {row}")

