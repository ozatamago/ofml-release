"""Figure 4 (fig:exp-transfer), Table 2 (tab:exp-transfer) and the paired-difference table (tab:gpm-paired) of Section 6.2.

Input : outputs/tables/p2_curves.npz (NRMSE curves of the 40 true functions, written by make_p2_curves.py).
Output: outputs/figures/fig_obj1_v2.{pdf,png}, outputs/tables/table_obj1_v2_en.tex, outputs/tables/table_obj1_paired_v2_en.tex.
Functions: those that met the exclusion criterion under neither OFML-GPN nor Independent-GPN (27 of 40).
Statistics: paired differences over the true functions, 95% percentile bootstrap interval (10,000 resamples,
seed 20261108).

usage: python make_exp62.py
"""
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedFormatter, FixedLocator, NullFormatter, NullLocator

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import ofml_paths as OP  # noqa: E402
import ofml_palette as PAL  # noqa: E402

z = np.load(OP.OUT_TABLES / "p2_curves.npz")
both = ~z["hit_ofml"] & ~z["hit_indep"]
reps = np.flatnonzero(both)
n = len(reps)
LABELS = [str(x) for x in z["labels"]]
G = ("all", "serial", "merge")
KEYS = ("n0", "nT", "aulc")
C = {(lab, g): z[f"{lab}|{g}"][reps] for lab in LABELS for g in G}
V = {}
for (lab, g), c in C.items():
    V[lab, g, "n0"] = c[:, 0]
    V[lab, g, "nT"] = c[:, 200]
    V[lab, g, "aulc"] = np.mean((c[:, :-1] + c[:, 1:]) / 2, axis=1)

# ---------------------------------------------------------------- Table 2
cols = [(g, k) for g in G for k in KEYS]
mean = {(lab, g, k): V[lab, g, k].mean() for lab in LABELS for g, k in cols}
best = {c: min(mean[lab, c[0], c[1]] for lab in LABELS) for c in cols}


def row(lab):
    cells = []
    for g, k in cols:
        v = mean[lab, g, k]
        s = f"{v:.3f}"
        cells.append(f"\\textbf{{{s}}}" if abs(v - best[g, k]) < 5e-4 else s)
    return lab + " & " + " & ".join(cells) + " \\\\"


tex = ("\\begin{tabular}{@{}l rrr rrr rrr@{}}\n\\toprule\n"
       " & \\multicolumn{3}{c}{All} & \\multicolumn{3}{c}{Serial} & \\multicolumn{3}{c}{Merge}\\\\\n"
       "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\\cmidrule(l){8-10}\n"
       "Surrogate model & $\\NRMSE(0)$ & $\\NRMSE(T)$ & $\\AULC(T)$ & $\\NRMSE(0)$ & $\\NRMSE(T)$ & $\\AULC(T)$"
       " & $\\NRMSE(0)$ & $\\NRMSE(T)$ & $\\AULC(T)$\\\\\n\\midrule\n"
       + "\n".join(row(lab) for lab in LABELS) + "\n\\bottomrule\n\\end{tabular}\n")
(OP.OUT_TABLES / "table_obj1_v2_en.tex").write_text(tex)
print(tex)

# ---------------------------------------------------------------- paired differences
PAIRS = [("OFML-GPN", "Independent-GPN"), ("OFML-GPN", "OFML-Ens"), ("Shared-DAG-Ens", "Shared-Ens"),
         ("OFML-Ens", "Shared-DAG-Ens"), ("OFML-Ens", "DAGNN-Cat-Ens")]
rng = np.random.default_rng(20261108)
B = rng.integers(0, n, size=(10000, n))


def sg(v, k=2):
    """signed value with k decimals; a value that rounds to zero is written without a sign (as in v1)"""
    s = f"{v:+.{k}f}"
    return s[1:] if float(s) == 0 else s


def bound(v):
    """interval bound: two decimals; a nonzero bound that rounds to zero is written with three decimals,
    so that the table shows on which side of zero the interval ends (v2)"""
    return sg(v, 3) if float(f"{v:.2f}") == 0 and float(f"{v:.3f}") != 0 else sg(v)


def cell(a, b, g, k):
    d = V[a, g, k] - V[b, g, k]
    lo, hi = np.percentile(d[B].mean(1), [2.5, 97.5])
    return f"${sg(d.mean())}$ & $[{bound(lo)},{bound(hi)}]$ & {int((d < 0).sum())}/{n}"


GN = {"all": "All", "serial": "Serial", "merge": "Merge"}
H = ("Pair", "Group", "\\twoline{Mean}{difference}", "\\twoline{95\\%}{interval}", "Count")
rows = []
for a, b in PAIRS:
    for i, g in enumerate(G):
        first = f"{a} $-$" if i == 0 else (b if i == 1 else "")
        rows.append(f"{first} & {GN[g]} & " + " & ".join(cell(a, b, g, k) for k in KEYS) + " \\\\")
    rows.append("\\addlinespace")
rows = rows[:-1]
tex = ("\\begin{tabular}{@{}ll rrr rrr rrr@{}}\n\\toprule\n"
       " & & \\multicolumn{3}{c}{$\\NRMSE(0)$} & \\multicolumn{3}{c}{$\\NRMSE(T)$} & \\multicolumn{3}{c}{$\\AULC(T)$}\\\\\n"
       "\\cmidrule(lr){3-5}\\cmidrule(lr){6-8}\\cmidrule(l){9-11}\n"
       f"{H[0]} & {H[1]} & {H[2]} & {H[3]} & {H[4]} & {H[2]} & {H[3]} & {H[4]} & {H[2]} & {H[3]} & {H[4]}\\\\\n\\midrule\n"
       + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
(OP.OUT_TABLES / "table_obj1_paired_v2_en.tex").write_text(tex)
print(tex)

# ---------------------------------------------------------------- Figure 4
FONT_EN = "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"
SC = PAL.SURROGATE
LONG_DASH = (0, (8, 3))
FAM = {"OFML-GPN": 0, "Independent-GPN": 0, "OFML-Ens": 1, "Shared-DAG-Ens": 1, "DAGNN-Cat-Ens": 1, "Shared-Ens": 1}
TITLE = {"all": "all 7 target protocols", "serial": "4 serial protocols", "merge": "3 merge protocols"}


def style(lab):
    return dict(ls=(LONG_DASH if FAM[lab] == 1 else "-"), lw=3.0 if lab == "OFML-GPN" else 2.5)


if Path(FONT_EN).exists():      # the paper's figure uses Liberation Sans; without it, matplotlib's default font
    font_manager.fontManager.addfont(FONT_EN)
    FAMILY = [font_manager.FontProperties(fname=FONT_EN).get_name()]
else:
    FAMILY = ["DejaVu Sans"]
plt.rcParams.update({
    "font.family": FAMILY, "font.size": 16,
    "axes.spines.right": False, "axes.spines.top": False, "axes.linewidth": 2.0, "xtick.major.width": 2.0,
    "ytick.major.width": 2.0, "xtick.major.size": 5, "ytick.major.size": 5, "legend.frameon": False,
    "pdf.fonttype": 42, "mathtext.fontset": "cm", "axes.titlesize": 16, "axes.titleweight": "normal",
})
t = np.arange(201)
fig = plt.figure(figsize=(13.0, 5.4))
pw, ph, x0, dx, y0 = 0.272, 0.58, 0.075, 0.311, 0.33
axes = [fig.add_axes([x0 + k * dx, y0, pw, ph]) for k in range(3)]
YL = (0.35, 2.5)
top = 0.0
for lab in LABELS:
    for k, g in enumerate(G):
        c = C[lab, g]
        m = c.mean(0)
        s = c.std(0, ddof=1) / np.sqrt(n)
        top = max(top, float((m + s).max()))
        axes[k].fill_between(t, np.clip(m - s, YL[0], None), m + s, color=SC[lab], alpha=0.15, lw=0, zorder=1)
        axes[k].plot(t, m, color=SC[lab], zorder=2, **style(lab))
ticks = [0.4, 0.5, 0.7, 1.0, 1.5, 2.0]
for k, g in enumerate(G):
    ax = axes[k]
    ax.set_yscale("log"); ax.set_ylim(*YL); ax.set_xlim(0, 200); ax.set_xticks([0, 100, 200])
    ax.yaxis.set_major_locator(FixedLocator(ticks)); ax.yaxis.set_major_formatter(FixedFormatter([f"{v:g}" for v in ticks]))
    ax.yaxis.set_minor_locator(NullLocator()); ax.yaxis.set_minor_formatter(NullFormatter())
    if k > 0:
        ax.set_yticklabels([])
    ax.set_title(TITLE[g], pad=8)
axes[0].set_ylabel("NRMSE")
fig.text(x0 + dx + pw / 2, 0.235, "number $t$ of observations added in the target protocols", ha="center", va="top")
h = {lab: Line2D([], [], color=SC[lab], **style(lab)) for lab in LABELS}
blank = Line2D([], [], color="none")
order = [(None, "OFML-Ens"), ("OFML-GPN", "Shared-DAG-Ens"), ("Independent-GPN", "DAGNN-Cat-Ens"), (None, "Shared-Ens")]
hh, ll = [], []
for a, b in order:
    for lab in (a, b):
        hh.append(h[lab] if lab else blank); ll.append(lab or "")
fig.legend(hh, ll, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=4, handlelength=2.6, columnspacing=1.6, fontsize=16)
for ext in ("pdf", "png"):
    fig.savefig(OP.OUT_FIGURES / f"fig_obj1_v2.{ext}", dpi=300)
print("functions", n, reps.tolist())
print("largest mean + standard error over all curves: %.3f (upper limit of the axis %.2f)" % (top, YL[1]))
print("smallest mean over all curves: %.3f (lower limit %.2f)" % (min(C[k].mean(0).min() for k in C), YL[0]))
