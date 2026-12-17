"""対象移動の幅選択と、保存済み block96 終点の生成コードの照合。"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from . import o39_width as W


SWEEPS = 16
SEGMENT = 8
CHANGED_LEGACY = (
    "p2_slots_production.py",
    "p2_slots_models.py",
    "reduced_slots.py",
    "o37_transfer.py",
    "o38_replay.py",
    "o36_source.py",
)


def decide(scores, beta, moving, *, sweeps=SWEEPS):
    """同一系の移動島について幅を選び、次の移動の幅を返す。"""
    scores = np.asarray(scores, dtype=np.float64)
    beta = np.asarray(beta, dtype=np.float64)
    moving = np.asarray(moving)
    if (beta.ndim != 2 or min(beta.shape) < 1
            or moving.dtype != np.bool_ or moving.shape != (beta.shape[0],)
            or not moving.any()):
        raise ValueError("O41 の幅または移動島マスクが不正")
    k, nt = beta.shape
    if (scores.shape != (k, len(W.WIDTHS), nt)
            or not np.isfinite(scores).all() or np.any(scores < 0)
            or np.any(scores[~moving] != 0)):
        raise ValueError("O41 の島別二乗変位が不正")
    if not np.all(beta == beta[0]):
        raise ValueError("O41 の通常スイープの幅が同一系の島間で不一致")
    if sweeps not in (SWEEPS, 96):
        raise ValueError("対象の幅試行を含む移動は16または96スイープを要する")
    selected = W.select(scores[moving], beta[0])
    record = dict(candidates=list(W.WIDTHS), probe_sweeps=len(W.WIDTHS),
                  regular_sweeps=sweeps - len(W.WIDTHS),
                  moving=moving.tolist(), applied=beta[0].tolist(),
                  island_esjd=scores.tolist(), next_width=selected.tolist())
    return np.broadcast_to(selected, beta.shape).copy(), record


def o45_plan(directory, config, *, target_rows=50):
    import json
    from . import p2_slots_records as R

    if type(target_rows) is not int or target_rows not in (50, 200):
        raise ValueError("固定列の対象行数は50または200を要する")
    directory = Path(directory)
    path = directory / "final.json"
    manifest = R.digest(path)
    final = json.loads(path.read_text())
    if not R.can_skip(directory):
        raise ValueError("固定列の供給元にはハッシュ検証済みの全長完了記録を要する")
    for key in ("model", "rep", "problem_sha256", "design_md5", "teacher_seed",
                "target_steps", "noise_sd", "jitter"):
        if config[key] != final["config"][key]:
            raise ValueError(f"固定列と再生側の {key} が不一致")
    trace = directory / "rounds.jsonl"
    rows = []
    n0 = config["planned_observations"] - config["target_steps"]
    for line in trace.read_text().splitlines():
        row = json.loads(line)
        if row["phase"] != "target":
            continue
        t = len(rows) + 1
        if row["t"] != t or row["global_n"] != n0 + t:
            raise ValueError("固定列の時点が不連続")
        rows.append(dict(t=t, candidate=row["candidate"], visit=row["visit"],
                         problem_cell=row["problem_cell"], y_hex=float(row["y"]).hex()))
        if t == target_rows:
            break
    if (len(rows) != target_rows or R.digest(path) != manifest
            or R.digest(trace) != final["sha256"]["rounds.jsonl"]):
        raise ValueError("固定列の長さまたはハッシュが不一致")
    return dict(format="o45", manifest_sha256=manifest,
                trace_sha256=final["sha256"]["rounds.jsonl"], rows=rows)


def source_settings(target):
    expected = dict(target)
    kernel = target.get("kernel")
    if kernel in ("o41", "o43", "o44"):
        target_sweeps = 96 if kernel == "o44" else SWEEPS
        if (target["sweeps"], target["segment"]) != (target_sweeps, SEGMENT):
            raise ValueError(f"{kernel} の対象設定は{target_sweeps}スイープ、区間長8を要する")
        expected.update(kernel="block", sweeps=96, segment=8)
    return expected


def verify_sources(stored, current, legacy_variants=None):
    """旧版の場合も、生成側の辞書全体について完全一致を要求する。"""
    from .p2_slots_records import digest

    if stored == current:
        return "current"
    if "o43_increment.py" in stored:
        if stored.keys() != current.keys():
            raise ValueError("転移元の O43 ソースのファイル集合が不一致")
        parent = Path(__file__).resolve().parents[3]
        for tree in ("O46_tree", "O46full_tree"):
            folder = parent / tree / "bench" / "variants"
            names = (*CHANGED_LEGACY, "o41_target.py")
            if all((folder / name).is_file() for name in names):
                expected46 = dict(current)
                expected46.update({name: digest(folder / name) for name in names})
                if stored == expected46:
                    return "verified_" + tree
        default44 = Path(__file__).resolve().parents[3] / "O44_tree" / "bench" / "variants"
        variants44 = Path(os.environ.get("OFML_O44_VARIANTS", str(default44)))
        if variants44.is_dir():
            # 旧木を実際に読める場合だけ候補とする。全キーの一致を要する。
            names = (*CHANGED_LEGACY, "o41_target.py")
            if all((variants44 / name).is_file() for name in names):
                expected44 = dict(current)
                expected44.update({name: digest(variants44 / name) for name in names})
                if stored == expected44:
                    return "verified_O44_tree"
        default43 = Path(__file__).resolve().parents[3] / "O43_tree" / "bench" / "variants"
        variants43 = Path(os.environ.get("OFML_O43_VARIANTS", str(default43)))
        expected43 = dict(current)
        try:
            for name in (*CHANGED_LEGACY, "o41_target.py"):
                expected43[name] = digest(variants43 / name)
        except OSError as error:
            raise ValueError(f"O43 の保存済みソースを読み込めない: {variants43}") from error
        if stored != expected43:
            raise ValueError("転移元の O43 ソースハッシュが不一致")
        return "verified_O43_tree"
    if legacy_variants is None:
        default = Path(__file__).resolve().parents[3] / "O39_tree" / "bench" / "variants"
        legacy_variants = Path(os.environ.get("OFML_O39_VARIANTS", str(default)))
    legacy_variants = Path(legacy_variants)
    expected = dict(current)
    added_o43 = expected.pop("o43_increment.py", None) is not None
    if added_o43 and "o41_target.py" in stored:
        if stored.keys() != expected.keys():
            raise ValueError("転移元の O41 ソースのファイル集合が不一致")
        default41 = Path(__file__).resolve().parents[3] / "O41_tree" / "bench" / "variants"
        variants41 = Path(os.environ.get("OFML_O41_VARIANTS", str(default41)))
        for name in (*CHANGED_LEGACY, "o41_target.py"):
            expected[name] = digest(variants41 / name)
        if stored != expected:
            raise ValueError("転移元の O41 ソースハッシュが不一致")
        return "verified_O41_tree"
    if expected.pop("o41_target.py", None) is None or stored.keys() != expected.keys():
        raise ValueError("転移元コードのファイル集合が不一致")
    try:
        for name in CHANGED_LEGACY:
            expected[name] = digest(legacy_variants / name)
    except OSError as error:
        raise ValueError(f"O39 の保存済みソースを読み込めない: {legacy_variants}") from error
    if stored != expected:
        different = sorted(name for name in expected if stored[name] != expected[name])
        raise ValueError(f"転移元の O39 ソースハッシュが不一致: {different}")
    return "verified_O39_tree"
