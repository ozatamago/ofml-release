"""Section 6.2: how far are the inputs that the nodes of the target protocols receive from the inputs that nodes of
the same type receive in the source protocols (true functions; sec:gpm-bench and the text of Section 6.2).

For each true function the node outputs are re-drawn with ofml_gpn.design_library.draw_design_teacher
(return_details=True; the truth is checked against the stored problem).  A point of a node belongs to a protocol when
the protocol's design points map to it through the parent index maps.  For each type, the reference set is the set
of inputs at the points used by the SOURCE protocols; an input of a target protocol is "far" when its Euclidean
distance to every reference input exceeds 0.5 (the length-scale of C, D and M).
Reported per layer of the target node (2 = its parents are first-layer nodes, 3 = otherwise); internal type names:
C1 = C, C2 = D; "terminal" = the readout O (layer printed as 9).

Input: outputs/tables/p2_curves.npz (for the 27 functions used; written by make_p2_curves.py).
usage: JAX_PLATFORMS=cpu python p2_input_distance.py
"""
import numpy as np

import p2_records as R

C = R.C
from ofml_gpn.design_library import draw_design_teacher, design_nodes_inputs  # noqa: E402

z = np.load(R.OP.OUT_TABLES / "p2_curves.npz")
REPS = np.flatnonzero(~z["hit_ofml"] & ~z["hit_indep"]).tolist()
design = C.load_design(str(R.GPN / "runs/p2_design/design.json"))
dlib = C.design_library(design)
WX = np.asarray(C.WX)
names = [nd.type_name for nd in dlib.nodes]


def points_of_protocol(p):
    """dict node -> set of positions (in the node's point list) used by protocol p"""
    use = {}

    def walk(i, pos):
        new = set(int(v) for v in pos) - use.get(i, set())
        if not new:
            return
        use.setdefault(i, set()).update(new)
        for d, q in enumerate(dlib.nodes[i].parents):
            idx = np.asarray(dlib.parent_index[i][d], dtype=np.int64)
            walk(q, idx[sorted(new)])
    walk(dlib.protocols[p], np.asarray(dlib.protocol_points[p], dtype=np.int64))
    return use


use = {p: points_of_protocol(p) for p in range(len(dlib.protocols))}
src_use, tgt_use = {}, {}
for p, u in use.items():
    dst = src_use if p in C.SOURCES else tgt_use
    for i, s in u.items():
        dst.setdefault(i, set()).update(s)
layer = {}
for i, nd in enumerate(dlib.nodes):
    layer[i] = 1 if not nd.parents else (2 if all(not dlib.nodes[q].parents for q in nd.parents) else 3)
print("types:", sorted(set(names)), "| nodes:", len(names), "| source protocols:", C.SOURCES, "| target protocols:", C.TARGETS)
print("points per protocol:", [len(dlib.protocol_points[p]) for p in range(len(dlib.protocols))])

res = {}
WORST = [0.0]
for rep in REPS:
    prob = R.problem(rep)
    seed = C.teacher_seed(rep)
    truth, _, det = draw_design_teacher(dlib, WX, C.JIT, seed, seed + 1, C.NOISE_SD, return_details=True)
    dmax = float(np.max(np.abs(np.asarray(truth, float) - prob.truth)))
    WORST[0] = max(WORST[0], dmax)
    assert dmax < 1e-6, (rep, dmax)
    out = det["node_out"]
    ref, far = {}, {}
    for i in range(len(names)):
        if not dlib.nodes[i].parents or i not in src_use:
            continue
        zi = design_nodes_inputs(dlib, [i], out, WX)[sorted(src_use[i])]
        ref.setdefault(names[i], []).append(zi)
    for i in range(len(names)):
        if not dlib.nodes[i].parents or i not in tgt_use:
            continue
        only = sorted(tgt_use[i] - src_use.get(i, set()))        # points used by target protocols only
        if not only or names[i] not in ref:
            continue
        q = design_nodes_inputs(dlib, [i], out, WX)[only]
        s = np.concatenate(ref[names[i]])
        dist = np.min(np.linalg.norm(q[:, None, :] - s[None, :, :], axis=-1), axis=1)
        far.setdefault((names[i], layer[i]), []).append(dist > 0.5)
    # terminal type (reads the output of the last node of each protocol at the protocol's design points)
    pen = {q: out[dlib.protocols[q]][np.asarray(dlib.protocol_points[q], dtype=np.int64)] for q in range(len(dlib.protocols))}
    s = np.concatenate([pen[q] for q in C.SOURCES])
    for grp in ("serial", "merge"):
        qv = np.concatenate([pen[q] for q in C.GROUPS[grp]])
        dist = np.min(np.abs(qv[:, None] - s[None, :]), axis=1)
        far.setdefault(("terminal:" + grp, 9), []).append(dist > 0.5)
    # per-function union over the third-layer serial types
    ser3 = [v for (ty, ly), vs in far.items() if ty in ("C1", "C2") and ly == 3 for v in vs]
    if ser3:
        far[("C1+C2", 3)] = [np.concatenate(ser3)]
    for key, v in far.items():
        v = np.concatenate(v)
        res.setdefault(key, []).append((float(v.mean()), int(v.sum()), int(v.size)))
out_txt = [f"functions: {len(REPS)}; max |re-drawn truth - stored truth| = {WORST[0]:.3g}"]
for key in sorted(res, key=str):
    f = np.array([a for a, _, _ in res[key]]); n = res[key][0][2]
    out_txt.append("type %s, layer %d: target-only inputs per function %d; fraction farther than 0.5 from every source input of the type: "
                   "mean %.3f, min %.3f, max %.3f; functions with at least one such input: %d of %d"
                   % (key[0], key[1], n, f.mean(), f.min(), f.max(), int((f > 0).sum()), len(f)))
txt = "\n".join(out_txt)
(R.OP.OUT_TABLES / "p2_input_distance.txt").write_text(txt + "\n")
print(txt)
