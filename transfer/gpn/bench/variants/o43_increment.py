"""対象の1観測の条件付き対数尤度増分を、既存の島内重みから取り込む。"""
from __future__ import annotations

from time import perf_counter

import jax
import numpy as np
from scipy.special import logsumexp

from ofml_gpn.numerics import derive_stream_seed, systematic_resample
from . import o41_target as widths
from . import reduced_slots as slots


ESS_FLOOR = 0.50
MAX_STAGES = 6
INNER_SWEEPS = 4


def finite(value, name):
    if not np.isfinite(value).all():
        raise slots.NumericalError("weights", f"O43 の {name} が非有限")


def normalized(raw):
    raw = np.asarray(raw, dtype=np.float64)
    if raw.ndim != 2 or min(raw.shape) < 1:
        raise ValueError("島内対数重みの形状が不正")
    finite(raw, "対数重み")
    centered = raw - raw.max(axis=1, keepdims=True)
    result = centered - logsumexp(centered, axis=1, keepdims=True)
    finite(result, "正規化対数重み")
    return result


def advance(logw, increment, step):
    """logw は島別に正規化済み。戻り値は新重み、通常の ESS/P、log Z 比。"""
    if increment.shape != logw.shape or not 0 < step <= 1:
        raise ValueError("尤度増分の形状または温度差が不正")
    scaled = step * increment
    peak = scaled.max(axis=1, keepdims=True)
    raw = logw + (scaled - peak)
    norm = logsumexp(raw, axis=1, keepdims=True)
    new = raw - norm
    ratio = np.exp(-logsumexp(2.0 * new, axis=1)) / logw.shape[1]
    evidence = (norm + peak)[:, 0]
    for name, value in (("新重み", new), ("ESS", ratio), ("log Z 比", evidence)):
        finite(value, name)
    return new, ratio, evidence


def choose(logw, increment, gamma):
    """先に温度1を試す。半減列上の最初の実行可能点を返す。"""
    end = 1.0
    direct = advance(logw, increment, end - gamma)
    proposal = direct
    while np.any(proposal[1] < ESS_FLOOR):
        end = gamma + 0.5 * (end - gamma)
        if end <= gamma:
            raise slots.NumericalError("temperature", "正の許容温度差を表現できない")
        proposal = advance(logw, increment, end - gamma)
    return end, proposal, direct[1]


def endpoints(view, x, old_obs, obs, k, p):
    def evaluate(data):
        return slots.particle_values(view.loglik(x, *data), view).reshape(k, p)

    previous = np.zeros((k, p)) if old_obs is None else evaluate(old_obs)
    return previous, evaluate(obs)


def potential(previous, current, gamma):
    if gamma == 1.0:
        return current
    result = previous + gamma * (current - previous)
    finite(result, "中間対数尤度")
    return result


def check_proposals(view, counts, stage, gamma):
    counts = np.asarray(counts)
    if (counts.shape != (len(view.nonfinite_proposals),)
            or counts.dtype.kind not in "iu" or np.any(counts < 0)):
        raise ValueError("非有限提案件数の配置が不正")
    total = np.asarray(view.nonfinite_proposals, np.int64) + counts
    view.nonfinite_proposals = total.tolist()
    if np.any(counts):
        raise slots.NumericalError(
            "nonfinite_proposal",
            f"O43 の非有限提案: stage={stage}, gamma={gamma}, counts={counts.tolist()}")


def move(view, x, old_obs, obs, previous, current, gamma, beta, moving, seed, stage):
    eng, form = view.engine, view.entry.form
    k, p = current.shape
    idx, y, active = obs
    final = gamma == 1.0
    old_capacity = 0 if old_obs is None else len(old_obs[0])
    if final:
        key = ("pcn", form.widths, k, len(idx))
        fn = eng.compiled(key, lambda: eng.move_program(form, k, len(idx)))
        observation = y
    else:
        key = ("o43_middle", form.widths, k, len(idx), old_capacity, INNER_SWEEPS)
        fn = eng.compiled(key, lambda: eng.move_program(
            form, k, len(idx), previous_capacity=old_capacity,
            middle_sweeps=INNER_SWEEPS))
        observation = (y, np.float64(gamma), () if old_obs is None else old_obs)

    start = potential(previous, current, gamma)
    keys = jax.random.split(jax.random.PRNGKey(seed), view.n_devices)
    output = fn(x, start.reshape(view.n_devices, view.local_particles), keys,
                idx, observation, active, beta, moving, view.entry.data)
    after, internal = output[:2]
    check_proposals(view, np.asarray(output[4])[0], stage, gamma)

    previous, current = endpoints(view, after, old_obs, obs, k, p)
    check = slots.checked_pair(
        "move_internal", view, potential(previous, current, gamma).ravel(),
        internal, slots.MOVE_INTERNAL_BUDGET, {"returned": (view.entry, after)}, k)
    trial = None
    if final:
        beta, trial = widths.decide(np.asarray(output[5])[0], beta, moving)
    acceptance = np.asarray(output[3])[0]
    if not np.isfinite(acceptance).all():
        raise slots.NumericalError("nonfinite_state", "O43 の採択率が非有限")
    acceptance = [acceptance[j].tolist() if moving[j] else None for j in range(k)]
    return after, previous, current, beta, trial, check, acceptance


def assimilate(core, cell, y):
    """呼出側が作った未確定 core を、温度1に到達した後だけ更新する。"""
    view, k, p = core.b, core.k, core.p
    if (not view.stop_on_nonfinite_proposal or not core.group_move
            or core.mode != "per-island" or not ESS_FLOOR < core.ess_fraction <= 1):
        raise ValueError("O43 の島設定または停止設定が不正")
    observed = [*core.observed, int(cell)]
    ys = [*core.ys, float(y)]
    n = len(observed)
    obs = core._pad(observed, ys)
    old_obs = core.padded() if core.observed else None
    x = core.latent
    previous, current = endpoints(view, x, old_obs, obs, k, p)
    logw = normalized(core._raw)
    beta = core.beta.copy()
    lineage = core.lineage0.copy()
    source = None if core.lineage_src is None else core.lineage_src.copy()
    logz = np.zeros(k)
    resampled_any = np.zeros(k, bool)
    moved_any = np.zeros(k, bool)
    stages = []
    move_seconds = 0.0
    gamma = 0.0
    identity = np.arange(k * p).reshape(k, p)
    worst = None
    trial = None
    one_shot = None

    # O41 が移行前から持ち越した尤度を使う場合も独立に再構成する。
    # 座標移行時の有限精度差が、除外しきい値の近傍で識別できる。
    legacy_raw = core._raw + current - core.ll.reshape(k, p)
    legacy = normalized(legacy_raw)
    legacy_ratio = np.exp(-logsumexp(2 * legacy, axis=1)) / p

    for stage in range(1, MAX_STAGES + 1):
        increment = current - previous
        finite(increment, "条件付き対数尤度増分")
        end, (new_logw, ratio, evidence), direct = choose(logw, increment, gamma)
        if stage == 1:
            one_shot = direct.copy()
        if stage == MAX_STAGES and end != 1.0:
            raise slots.NumericalError(
                "stage_limit", f"O43 の段数上限: local_n={n}, stage={stage}, "
                f"gamma={gamma}, direct_ess={direct.tolist()}")
        resampled = ratio < core.ess_fraction
        if end < 1.0:
            resampled |= direct < ESS_FLOOR
        moving = np.ones(k, bool) if core.fixed else resampled.copy()
        parents = identity.copy()

        def seed(slot):
            # 一括で終わる観測では O41 と同じ再標本化・移動ストリームを使う。
            if stage == 1 and end == 1.0:
                purpose = 1 if slot == k else (0 if slot == 0 else 100 + slot)
            else:
                purpose = 1000 + stage * (k + 1) + slot
            return derive_stream_seed(core.seed, core.n_initial, n, purpose)

        for j in np.flatnonzero(resampled):
            weights = np.exp(new_logw[j])
            parents[j] = j * p + systematic_resample(weights / weights.sum(), seed(int(j)))
        parent_counts = [int(np.unique(row).size) for row in parents]
        rows = parents.ravel()
        if resampled.any():
            x = view.shard_particles(view.host_particles(x)[rows])
            previous = previous.ravel()[rows].reshape(k, p)
            current = current.ravel()[rows].reshape(k, p)
            lineage = lineage[rows]
            if source is not None:
                source = source[rows]
            new_logw[resampled] = -np.log(p)

        acceptance = [None] * k
        check = None
        seconds = 0.0
        applied = beta[0].tolist()
        if moving.any():
            tick = perf_counter()
            x, previous, current, beta, trial, check, acceptance = move(
                view, x, old_obs, obs, previous, current, end, beta, moving, seed(k), stage)
            seconds = perf_counter() - tick
            move_seconds += seconds
            if worst is None or check["max_abs"] > worst["max_abs"]:
                worst = check

        logz += evidence
        finite(logz, "累積 log Z 比")
        resampled_any |= resampled
        moved_any |= moving
        stages.append(dict(
            stage=stage, previous_power=gamma, power=end,
            direct_to_one_ess=direct.tolist(), island_ess=ratio.tolist(),
            island_resampled=resampled.tolist(), island_moved=moving.tolist(),
            distinct_parents=parent_counts, island_logz_increment=evidence.tolist(),
            beta_applied=applied,
            sweeps=(widths.SWEEPS if end == 1.0 else INNER_SWEEPS) if moving.any() else 0,
            probe_sweeps=3 if end == 1.0 and moving.any() else 0,
            acceptance_last_segment=acceptance, move_internal=check, move_seconds=seconds))
        logw, gamma = new_logw, end
        if gamma == 1.0:
            break

    if gamma != 1.0:
        raise RuntimeError("O43 の最終温度が1でない")
    core.observed, core.ys = observed, ys
    core.latent, core.ll, core.beta = x, current.ravel(), beta
    core._raw, core.logw = logw, (logw - np.log(k)).ravel()
    core.lineage0, core.lineage_src = lineage, source
    core.n_rej += int(resampled_any.any())
    return dict(
        n=n, cell=cell, resampled=bool(resampled_any.any()),
        n_resampled_islands=int(resampled_any.sum()), n_moved_islands=int(moved_any.sum()),
        island_resampled=resampled_any.tolist(), island_moved=moved_any.tolist(),
        ess_pre_over_P=float(one_shot.min()), island_ess_pre_over_P=one_shot.tolist(),
        island_log_evidence_increment=logz.tolist(),
        island_lineages0=[int(np.unique(row).size) for row in lineage.reshape(k, p)],
        effective_inference_seed=core.seed, rejuv_seconds=move_seconds,
        island_last_acceptance=stages[-1]["acceptance_last_segment"],
        width_trial=trial, o43_worst_check=worst,
        increment_tempering=dict(legacy_carried_one_shot_ess=legacy_ratio.tolist(),
                                  stages=stages))
