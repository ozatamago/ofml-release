"""島別予測、観測行、完了記録。粒子順は island-major とする。"""
from __future__ import annotations

from contextlib import contextmanager
from copy import copy
from dataclasses import dataclass
import fcntl
import hashlib
import json
from pathlib import Path
from uuid import uuid4

import numpy as np

import p1_gpn_tools as TL
from .reduced_slots import NumericalError


THRESHOLD = 0.001


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for part in iter(lambda: stream.read(1 << 20), b""):
            h.update(part)
    return h.hexdigest()


def finite(a, name, category="prediction"):
    if not np.isfinite(a).all():
        raise NumericalError(category, f"{name} に非有限値")


def require_json(value):
    """数値フィールドには有限値を要する。"""
    try:
        return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    except ValueError as exc:
        # 循環参照等の ValueError は一般例外として呼出元に返す。
        if "Out of range float values" not in str(exc):
            raise
        raise NumericalError("json", "JSON の数値フィールドに非有限値") from exc


def ess_rules(fractions, threshold=THRESHOLD):
    r = np.asarray(fractions, np.float64)
    if r.ndim != 1 or not len(r) or not np.isfinite(r).all() or np.any(r <= 0):
        raise NumericalError("weights", "島の ESS 比が不正")
    minimum = float(r.min())
    harmonic = float(1.0 / np.mean(1.0 / r))
    a, b = minimum < threshold, harmonic < threshold
    return dict(minimum=minimum, harmonic=harmonic, A=a, B=b, both=a and b)


@dataclass(frozen=True)
class Prediction:
    island_mean: np.ndarray
    island_variance: np.ndarray
    island_pit: np.ndarray
    mean: np.ndarray
    variance: np.ndarray
    pit: np.ndarray
    cov: np.ndarray


def combine(means, covariances, pits):
    means = np.asarray(means, np.float64)
    covariances = np.asarray(covariances, np.float64)
    pits = np.asarray(pits, np.float64)
    for name, value in (("mean", means), ("cov", covariances), ("pit", pits)):
        finite(value, name)
    k, m = means.shape
    if covariances.shape != (k, m, m) or pits.shape != (k, m):
        raise ValueError("島別予測の形状が不正")
    ivar = covariances.diagonal(axis1=1, axis2=2)
    if np.any(ivar < -1e-12) or np.any(pits < -1e-12) or np.any(pits > 1 + 1e-12):
        raise NumericalError("prediction", "島の分散または PIT が範囲外")
    pits = np.clip(pits, 0, 1)
    mean = means.mean(axis=0)
    centered = means - mean
    cov = covariances.mean(axis=0) + centered.T @ centered / k
    cov = (cov + cov.T) * 0.5
    finite(cov, "等重み混合共分散")
    var = cov.diagonal().copy()
    if np.any(var <= 0):
        raise NumericalError("prediction", "混合予測の分散が非正")
    return Prediction(means, np.maximum(ivar, 0), pits, mean, var, pits.mean(axis=0), cov)


class IslandSummary:
    """1 デバイス。全幅 pushforward を一度行い、既存の RB 積分を島単位で行う。"""

    def __init__(self, system):
        b = system.b
        if b.n_devices != 1:
            raise ValueError("1 プロセスにつき 1 デバイスを要する")
        self.k = system.k
        self.p = b.n_particles // system.k
        shape = copy(b)
        shape.local_particles = self.p
        self.summary = TL.MixtureSummary(shape, system.targets, chunk=int(np.gcd(32, self.p)))

    def __call__(self, system, truth):
        k, p = self.k, self.p
        h = system.b.penultimate_outputs(system.latent).reshape(1, k, p, -1)
        w = system.weights()[0].reshape(k, p) * k
        finite(w, "島内重み", "weights")
        if np.any(w < 0) or not np.allclose(w.sum(axis=1), 1, atol=1e-12, rtol=0):
            raise NumericalError("weights", "公開重みの島別総和が 1/K と異なる")
        obs = system.padded()
        means, covs, pits = [], [], []
        for j in range(k):
            first, cdf, second = self.summary._fn(
                h[:, j], w[j][None, :], *obs, np.asarray(truth, np.float64))
            mu = np.asarray(first)[0]
            cov = np.asarray(second)[0] - np.outer(mu, mu)
            means.append(mu)
            covs.append(0.5 * (cov + cov.T))
            pits.append(np.asarray(cdf)[0])
        return combine(means, covs, pits)


def global_prediction(cache):
    if len(cache) == 1:
        q = cache[0]
        return q.mean, q.cov, q.pit
    mean = np.concatenate([q.mean for q in cache])
    pit = np.concatenate([q.pit for q in cache])
    cov = np.zeros((len(mean), len(mean)), np.float64)
    offset = 0
    for q in cache:
        end = offset + len(q.mean)
        cov[offset:end, offset:end] = q.cov
        offset = end
    return mean, cov, pit


FIELDS = ("island_mean", "island_variance", "island_pit", "mean", "variance", "pit")


class History:
    def __init__(self, blocks, prob):
        self.rows = [[] for _ in blocks]
        self.axes = dict(target_cells=prob.tgt_cells, target_protocol=prob.tgt_protocol,
                         truth_tgt=prob.truth_tgt, island=np.arange(blocks[0].system.k),
                         island_axes=np.array(["record", "island", "cell"]),
                         mixture_axes=np.array(["record", "cell"]))
        for j, block in enumerate(blocks):
            self.axes[f"s{j}_candidate"] = block.candidates
            self.axes[f"s{j}_problem_cell"] = prob.tgt_cells[block.candidates]
            self.axes[f"s{j}_backend_cell"] = block.system.targets

    def append(self, j, n, local_n, t, q):
        values = {name: getattr(q, name) for name in FIELDS}
        self.rows[j].append(dict(global_n=n, local_n=local_n, t=t, **values))

    def save(self, path):
        arrays = dict(self.axes)
        for j, records in enumerate(self.rows):
            for key in ("global_n", "local_n", "t"):
                arrays[f"s{j}_{key}"] = np.asarray([r[key] for r in records], np.int64)
            m = len(arrays[f"s{j}_candidate"])
            k = len(self.axes["island"])
            for name in FIELDS:
                shape = (len(records), k, m) if name.startswith("island_") else (len(records), m)
                arrays[f"s{j}_{name}"] = np.asarray(
                    [r[name] for r in records], dtype=np.float64).reshape(shape)
        TL.save_npz_atomic(path, **arrays)


def peak_bytes(devices):
    stats = [d.memory_stats() for d in devices]
    if any(s is None or "peak_bytes_in_use" not in s for s in stats):
        return None
    return sum(int(s["peak_bytes_in_use"]) for s in stats)


def can_skip(directory, config=None):
    """config 省略時は既存出力自身の本番設定で完了を検証する。"""
    try:
        result = json.loads((directory / "final.json").read_text())
        stored = result["config"]
        if (stored["stop"] is not None or result["status"] != "complete"
                or (config is not None and stored != config)
                or result["last_committed"] != stored["planned_observations"]
                or len(result["steps"]) != stored["target_steps"] + 1):
            return False
        names = ["rounds.jsonl", "predictions.npz"]
        if stored.get("source_mode_effective") == "tempered":
            names.append("stages.jsonl")
            if result["source_endpoint"]["power"] != 1.0:
                return False
        return all(digest(directory / name) == result["sha256"][name]
                   for name in names)
    except (OSError, ValueError, KeyError, TypeError):
        return False


class CompletedProductionError(FileExistsError):
    pass


@contextmanager
def destination(root, stem, config, skip):
    root = Path(root) / config["model"]
    root.mkdir(parents=True, exist_ok=True)
    directory = root / stem
    with (root / f".{stem}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if config["stop"] is not None:
            if can_skip(directory):
                raise CompletedProductionError(f"試運転の出力先に完了済み本番がある: {directory}")
        elif skip and can_skip(directory, config):
            yield None
            return
        if directory.exists():
            directory.rename(root / f"{stem}.previous.{uuid4().hex}")
        directory.mkdir()
        yield directory
