#!/usr/bin/env python3
"""One trajectory (method x problem) of a neural ensemble on the Section 6.2 redo benchmark (p2 design).

Same procedure as p1_run.py (Section 6.2): t = 0: fit on the 80 source rows -> NRMSE(0).  t = 1..T: IVR on the
sample covariance of the member predictions at the target candidates (p2_common.choose_ivr; observed candidates
stay candidates), observe with p2_common.observe (shared noise table, repeats allowed), cold refit on ALL rows so
far (same member initialisation), NRMSE(t).  Response standardised with the 80 source rows' mean and sd.
Covariance = np.cov(member predictions) (ddof = 1) + COV_JITTER * I.  NRMSE of the groups "all", "serial",
"merge" (p2_common.nrmse_all_groups); "nrmse" is the group "all".

    python p2_run.py --method ofml --design DESIGN.json --problem PROBLEM.npz --out runs/<tag> \
        --config runs/hpo_2026-11-05_wide/selected_ofml.json [--T 200] [--threads 1] [--compile 1]

Output: <out>/<method>/<problem stem>.json (records) and .npz (mean / var at the target candidates per t).
Resumable: a checkpoint (chosen candidates so far) is written every --ckpt-every rounds; the data at round t are a
deterministic function of the chosen list, so a resumed run refits exactly the same data.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import socket
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

COV_JITTER = 1e-8


def atomic_json(path: Path, obj) -> None:
    tmp = path.with_name("." + path.name + ".tmp")
    tmp.write_text(json.dumps(obj))
    os.replace(tmp, path)


def run_trajectory(method: str, cfg, design, prob, T: int, device="cpu", log=None, ckpt: Path | None = None,
                   ckpt_every: int = 20, stop_on_nan: bool = True, compile_: bool = False,
                   stop_after: int | None = None) -> dict:
    import torch
    import p2_models as PM2
    C = PM2.C
    assert prob.design_md5 == design.md5, (prob.design_md5, design.md5)
    assert np.array_equal(prob.tgt_cells, design.tgt_flat_cells())
    y_mean, y_std = float(np.mean(prob.src_y)), float(np.std(prob.src_y))
    ens = PM2.P2Ensemble(method, cfg, design, seed_base=prob.seed, device=device, y_mean=y_mean, y_std=y_std,
                         compile=compile_)
    NT = design.n_tgt_cells
    tgt_p = prob.tgt_protocol
    rec = dict(t=[], nrmse=[], nrmse_serial=[], nrmse_merge=[], nrmse_by_target=[], chosen=[], y_obs=[],
               fit_seconds=[], max_var=[], mean_var=[], min_cov_eig=[])
    means, vars_ = [], []
    chosen: list[int] = []
    if ckpt is not None and ckpt.exists():
        z = json.loads(ckpt.read_text())
        assert (z["method"] == method and z["config"] == cfg.to_dict() and z["seed"] == prob.seed and z["T"] == T
                and z["design_md5"] == design.md5)
        rec, chosen = z["rec"], z["chosen"]
        a = np.load(ckpt.with_suffix(".npz"))
        means, vars_ = list(a["mean"]), list(a["var"])
        if log:
            log(f"[ckpt] resume after t={rec['t'][-1]}")
    visits = np.zeros(NT, dtype=np.int64)
    cells = list(map(int, prob.src_cells))
    ys = list(map(float, prob.src_y))
    for c in chosen:                                # replay the data (deterministic)
        ys.append(C.observe(prob, c, visits))
        cells.append(int(prob.tgt_cells[c]))
    t = len(chosen)
    status = "ok"
    f_tgt = prob.truth_tgt
    w_all = C.group_weights(prob, "all")
    denom = float(np.sqrt(w_all @ (f_tgt - w_all @ f_tgt) ** 2))
    t0 = time.time()
    S = None

    def fit_members():
        ts = time.time()
        ens.fit(np.array(cells), np.array(ys))
        S_ = ens.member_targets()                                        # [M, NT], original scale
        if device != "cpu":
            torch.cuda.synchronize()
        return S_, time.time() - ts

    def covariance(S_):
        return np.cov(S_.T) + COV_JITTER * np.eye(S_.shape[1])

    while True:
        if not rec["t"] or rec["t"][-1] < t:
            S, fs = fit_members()
            if not np.all(np.isfinite(S)):
                status = f"nonfinite_at_t{t}"
                if log:
                    log(status)
                if stop_on_nan:
                    break
            mean = S.mean(0)
            var = S.var(0, ddof=1) if S.shape[0] > 1 else np.zeros(S.shape[1])
            g = C.nrmse_all_groups(mean, prob)
            rec["t"].append(t)
            rec["nrmse"].append(g["all"])
            rec["nrmse_serial"].append(g["serial"])
            rec["nrmse_merge"].append(g["merge"])
            e2 = (mean - f_tgt) ** 2
            rec["nrmse_by_target"].append([float(np.sqrt(e2[tgt_p == p].mean()) / denom) for p in C.TARGETS])
            rec["fit_seconds"].append(fs)
            rec["max_var"].append(float(var.max()))
            rec["mean_var"].append(float(var.mean()))
            rec["min_cov_eig"].append(float(np.linalg.eigvalsh(covariance(S))[0]) if np.all(np.isfinite(S))
                                      else float("nan"))
            means.append(mean.astype(np.float32))
            vars_.append(var.astype(np.float32))
            if log and (t % 10 == 0 or t == T):
                log(f"t={t:3d} nrmse all/serial/merge {g['all']:.4f}/{g['serial']:.4f}/{g['merge']:.4f} "
                    f"fit {fs:.2f}s elapsed {time.time() - t0:.0f}s")
            if ckpt is not None and t % ckpt_every == 0 and 0 < t < T:
                tmp = ckpt.with_name("." + ckpt.stem + ".tmp.npz")
                np.savez(tmp, mean=np.stack(means), var=np.stack(vars_))
                os.replace(tmp, ckpt.with_suffix(".npz"))
                atomic_json(ckpt, dict(method=method, config=cfg.to_dict(), seed=prob.seed, T=T,
                                       design_md5=design.md5, rec=rec, chosen=chosen))
                if stop_after is not None and t >= stop_after:          # test only: simulate a kill
                    status = "stopped"
                    break
        elif S is None:                                                  # resumed at a recorded round
            S, _ = fit_members()
        if t >= T:
            break
        c = C.choose_ivr(covariance(S))
        y = C.observe(prob, c, visits)
        chosen.append(int(c))
        rec["chosen"].append(int(c))
        rec["y_obs"].append(y)
        cells.append(int(prob.tgt_cells[c]))
        ys.append(y)
        t += 1
        S = None
    return dict(status=status, rec=rec, mean=np.stack(means) if means else np.zeros((0, NT)),
                var=np.stack(vars_) if vars_ else np.zeros((0, NT)), seconds=time.time() - t0,
                y_mean=y_mean, y_std=y_std)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True)
    ap.add_argument("--design", required=True)
    ap.add_argument("--problem", required=True, help="problem .npz written by p2_common.py dump")
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default="")
    ap.add_argument("--T", type=int, default=200)
    ap.add_argument("--members", type=int, default=0)
    ap.add_argument("--steps", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--compile", type=int, default=0)
    ap.add_argument("--ckpt-every", type=int, default=20)
    ap.add_argument("--skip-existing", action="store_true")
    a = ap.parse_args()
    import torch
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    import p1_run
    import p2_models as PM2
    C = PM2.C
    assert a.method in PM2.METHODS, a.method
    design = C.load_design(a.design)
    prob = C.load_problem(a.problem)
    cfg = p1_run.config_from(a.config, a.members, a.steps, None)
    stem = Path(a.problem).stem
    od = Path(a.out) / a.method
    od.mkdir(parents=True, exist_ok=True)
    res_path = od / f"{stem}.json"
    if a.skip_existing and res_path.exists() and json.loads(res_path.read_text()).get("status") == "ok":
        print("exists", res_path)
        return
    ckpt = Path(a.out) / "ckpt" / f"{a.method}_{stem}.json"
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    log = lambda s: print(f"[{a.method} {stem}] {s}", flush=True)  # noqa: E731
    log(f"cfg {cfg.to_dict()} params/member {PM2.n_params(a.method, cfg)} device {a.device} "
        f"design {design.kind} {design.md5} candidates {design.n_tgt_cells}")
    out = run_trajectory(a.method, cfg, design, prob, a.T, device=a.device, log=log, ckpt=ckpt,
                         ckpt_every=a.ckpt_every, compile_=bool(a.compile))
    np.savez(res_path.with_suffix(".npz"), mean=out["mean"], var=out["var"])
    r = out["rec"]
    aulc = {k: (C.aulc(np.asarray(r[n])) if len(r[n]) > 1 else None)
            for k, n in (("all", "nrmse"), ("serial", "nrmse_serial"), ("merge", "nrmse_merge"))}
    meta = dict(method=a.method, label=PM2.METHOD_LABEL[a.method], problem=str(a.problem), problem_stem=stem,
                teacher_seed=prob.seed, design=str(a.design), design_md5=design.md5, design_kind=design.kind,
                T=a.T, config=cfg.to_dict(), n_params_per_member=PM2.n_params(a.method, cfg),
                cov_jitter=COV_JITTER, y_mean=out["y_mean"], y_std=out["y_std"], status=out["status"],
                seconds=out["seconds"], host=socket.gethostname(), machine=platform.machine(), device=a.device,
                gpu=(torch.cuda.get_device_name(0) if a.device != "cpu" else ""), torch=torch.__version__,
                numpy=np.__version__, python=platform.python_version(),
                slurm_job=os.environ.get("SLURM_JOB_ID", ""), threads=a.threads, compile=bool(a.compile),
                aulc=aulc["all"], aulc_by_group=aulc, rounds=r)
    atomic_json(res_path, meta)
    for f in (ckpt, ckpt.with_suffix(".npz")):
        if f.exists():
            f.unlink()
    log(f"done status={out['status']} {out['seconds']:.0f}s nrmse(0)={r['nrmse'][0]:.4f} "
        f"nrmse(T)={r['nrmse'][-1]:.4f}")


if __name__ == "__main__":
    main()
