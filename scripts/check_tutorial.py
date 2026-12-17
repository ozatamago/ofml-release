"""Compare the outputs of the tutorial (README, steps 1 and 2) with the published run records.

Step 1 (deep ensembles, CPU, one thread) uses the settings of the paper's runs.  The records of Section 6.3 were
produced on x86-64 CPUs and those of Section 6.2 on Arm (aarch64) CPUs; the error curve of a section must equal the
published one on the same kind of CPU, and on the other kind the difference is only reported:
  Section 6.2, OFML-Ens, true function 2, t = 0..10   vs transfer/ensembles/runs/p2_main_ens/ofml/rep_02.json
  Section 6.3, OFML-Ens (shallow reference), rep 0, IVR
                                                      vs acquisition/runs/prestage/prod_eval_fz/shallow/ens
Step 2 (OFML-GPN, GPU) uses fewer particles than the paper; only the completion of the runs is checked.

usage: python scripts/check_tutorial.py [--gpu]
"""
from __future__ import annotations

import json
import platform
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TUT = ROOT / "tutorial_runs"
TOL = 1e-9


def compare(name: str, got, ref, machine: str) -> bool:
    got, ref = np.asarray(got, float), np.asarray(ref, float)
    same_shape = got.shape == ref.shape
    diff = float(np.max(np.abs(got - ref))) if same_shape else float("nan")
    if platform.machine() != machine:      # other kind of CPU than the published record: report only
        print(f"[info] {name}: {len(got)} values, max |difference| = {diff:.3g} "
              f"(the record was produced on {machine}, this machine is {platform.machine()}; equality is not required)")
        return same_shape and bool(np.isfinite(got).all())
    ok = same_shape and np.allclose(got, ref, rtol=0, atol=TOL)
    print(f"[{'ok' if ok else 'DIFFERS'}] {name}: {len(got)} values, max |difference| = {diff:.3g}")
    return ok


def main() -> None:
    ok = True
    t = json.loads((TUT / "transfer_ensembles" / "ofml" / "rep_02.json").read_text())["rounds"]["nrmse"]
    r = json.loads((ROOT / "transfer" / "ensembles" / "runs" / "p2_main_ens" / "ofml" / "rep_02.json").read_text())["rounds"]["nrmse"]
    ok &= compare("Section 6.2, OFML-Ens, NRMSE(t), t = 0..10", t, r[:len(t)], "aarch64")

    t = json.loads((TUT / "acquisition" / "ens" / "rep_0000_ivr.json").read_text())["rounds"]["nrmse"]
    r = json.loads((ROOT / "acquisition" / "runs" / "prestage" / "prod_eval_fz" / "shallow" / "ens"
                    / "rep_0000_ivr.json").read_text())["rounds"]["nrmse"]
    ok &= compare("Section 6.3, OFML-Ens (shallow reference), IVR, NRMSE per round", t, r, "x86_64")

    if "--gpu" in sys.argv:
        for p in (TUT / "transfer_gpn" / "target" / "ofml" / "rep_02" / "final.json",
                  TUT / "acquisition" / "gpn" / "rep_0000_ivr.json"):
            st = json.loads(p.read_text())["status"] if p.exists() else "missing"
            good = p.exists() and st in ("ok", "excluded", "partial", "complete")   # "partial": stopped by --stop
            ok &= good
            print(f"[{'ok' if good else 'FAILED'}] {p.relative_to(ROOT)}: status {st}")
    print("all checks passed" if ok else "some checks failed")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
