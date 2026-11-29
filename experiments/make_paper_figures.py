"""Paper figures (single-column PDFs, 3.4 in wide) from the experiment outputs in results/.

Run after the experiments:
    python experiments/make_paper_figures.py
Writes results/paper_figures/: fig_e1.pdf, fig_e2.pdf, fig_e34.pdf, fig_e5.pdf, fig_e6a.pdf, fig_e6b.pdf
"""
import csv
import json
import pathlib
import statistics as st
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap

from common import RESULTS, out_dir

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
sys.path.insert(0, str(HERE / "e6_turbine"))
from pandora_travel import best_fixed_route, fr_gap_example, running_example, solve  # noqa: E402
import turbine as T  # noqa: E402

W = 3.4  # IEEE column width in inches
plt.rcParams.update({"font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7, "legend.fontsize": 6,
                     "xtick.labelsize": 6, "ytick.labelsize": 6, "font.family": "serif",
                     "axes.spines.top": False, "axes.spines.right": False})
d = out_dir("paper_figures")
BLUE, RED, GRAY = "#1f4e9c", "#d7301f", "#888888"


def rows(path):
    return list(csv.DictReader(open(path)))


# ---------- E1: simple rules vs OPT (grouped boxes: policy x family) ----------
r = rows(RESULTS / "e1" / "e1.csv")
fams = [("uniform", "uniform", "#9ecae1"), ("sure_gamble", "sure near, gamble far", "#fc9272"),
        ("clustered", "clustered", "#bdbdbd")]
pols = [("nearest-first", "nearest-\nfirst"), ("Weitzman (cost = distance)", "Weitzman\n(cost = dist.)"),
        ("ignore walk-back", "ignore\nwalk-back"), ("best one-sided", "best\none-sided"),
        ("best fixed route", "best fixed\nroute")]
fig, ax = plt.subplots(figsize=(W, 1.9))
for f_i, (fam, lab, col) in enumerate(fams):
    data = [[float(x["value_over_opt"]) for x in r if x["family"] == fam and x["policy"] == p] for p, _ in pols]
    pos = np.arange(len(pols)) + (f_i - 1) * 0.26
    bp = ax.boxplot(data, positions=pos, widths=0.22, showfliers=False, patch_artist=True,
                    medianprops={"color": "k", "lw": 0.8}, whiskerprops={"lw": 0.6}, capprops={"lw": 0.6},
                    boxprops={"lw": 0.6})
    for b in bp["boxes"]:
        b.set_facecolor(col)
    ax.plot([], [], "s", color=col, label=lab)
ax.set_xticks(range(len(pols)), [lab for _, lab in pols])
ax.axhline(1.0, color="gray", lw=0.5, ls="--")
ax.set_ylim(-0.1, 1.08)
ax.set_ylabel("value / OPT")
ax.legend(frameon=False, loc="lower right", ncol=1)
fig.tight_layout(pad=0.2)
fig.savefig(d / "fig_e1.pdf")

# ---------- E2: how often adaptivity matters on random lines ----------
r2 = rows(RESULTS / "e2" / "e2bcd.csv")
ns = sorted({int(x["n"]) for x in r2})
fig, ax = plt.subplots(figsize=(W, 1.35))
ax.plot(ns, [100 * np.mean([float(x["expected_reversals"]) > 1e-9 for x in r2 if int(x["n"]) == n]) for n in ns],
        "o-", ms=3, color=BLUE, label="optimal policy ever reverses")
ax.plot(ns, [100 * np.mean([float(x["FR_over_OPT"]) < 1 - 1e-9 for x in r2 if int(x["n"]) == n]) for n in ns],
        "s--", ms=3, color=RED, label="best fixed route < OPT")
ax.set_xlabel("number of sites $n$")
ax.set_ylabel("% of random lines")
ax.set_ylim(-1, 20)
ax.set_xticks(ns)
ax.legend(frameon=False, loc="upper left")
fig.tight_layout(pad=0.2)
fig.savefig(d / "fig_e2.pdf")

# ---------- E3 + E4: rounding loss and spider running time ----------
r3 = rows(RESULTS / "e3" / "e3.csv")
r4 = rows(RESULTS / "e4" / "e4.csv")
fig, (b2, b3) = plt.subplots(1, 2, figsize=(W, 1.45))
gs = sorted({float(x["gamma"]) for x in r3})
b2.loglog(gs, [max(float(x["loss_vs_fine_grid"]) for x in r3 if float(x["gamma"]) == g) for g in gs], "o-", ms=2.5,
          color=BLUE, label="worst loss")
b2.loglog(gs, gs, "--", color="gray", lw=0.7, label=r"guarantee $\gamma$")
b2.set_xlabel(r"grid step $\gamma$")
b2.set_ylabel("loss")
b2.legend(frameon=False, loc="upper left")
for k, c in [("2", BLUE), ("3", RED), ("4", GRAY)]:
    nk = sorted({int(x["n"]) for x in r4 if x["k"] == k})
    ys = [np.mean([float(x["seconds"]) for x in r4 if x["k"] == k and int(x["n"]) == n]) for n in nk]
    b3.semilogy(nk, ys, "o-", ms=2.5, color=c)
    b3.annotate(f"$k={k}$", (nk[-1], ys[-1]), xytext=(3, -2), textcoords="offset points", fontsize=6, color=c)
b3.set_xlabel("number of sites $n$")
b3.set_ylabel("seconds")
b3.set_xlim(2, 24)
fig.tight_layout(pad=0.2)
fig.savefig(d / "fig_e34.pdf")

# ---------- E5: learning curves (two instances side by side) ----------
r = rows(RESULTS / "e5" / "e5.csv")
Ns = json.load(open(RESULTS / "e5" / "meta.json"))["Ns"]
panels = [("running example", "running example", running_example()),
          ("adaptivity matters (FR/OPT = 0.865)", "adaptivity matters", fr_gap_example())]
fig, axes = plt.subplots(1, 2, figsize=(W, 1.6))
for ax, (key, title, inst) in zip(axes, panels):
    opt = solve(inst).value
    fr, _ = best_fixed_route(inst)
    for learner, mk, c in [("plug-in", "o-", BLUE), ("fixed-route learner", "s--", RED)]:
        vals = [[float(x["true_value"]) for x in r if x["instance"] == key and x["learner"] == learner
                 and int(x["N"]) == N] for N in Ns]
        ax.errorbar(Ns, [st.mean(v) for v in vals], yerr=[st.stdev(v) / np.sqrt(len(v)) for v in vals],
                    fmt=mk, ms=2.5, lw=0.9, capsize=1, color=c, label=learner)
    ax.axhline(opt, color="k", lw=0.6, label="OPT")
    if abs(fr - opt) > 1e-9:
        ax.axhline(fr, color="gray", lw=0.7, ls=":", label="FR")
    ax.set_xscale("log")
    ax.set_xlabel("past missions $N$")
    ax.set_title(title)
axes[0].set_ylabel("true expected utility")
h, l = axes[1].get_legend_handles_labels()
axes[0].legend(h, l, frameon=False, loc="lower right", fontsize=5.5)
fig.tight_layout(pad=0.2)
fig.savefig(d / "fig_e5.pdf")

# ---------- E6a: damage map ----------
blades = T.load_blades()
M = np.array([blades[b] for b in blades])
cmap = ListedColormap(["#f2f2f2", "#c6dbef", "#fdd49e", "#fc8d59", "#d7301f", "#7f0000"])
fig, ax = plt.subplots(figsize=(W, 1.9))
im = ax.imshow(M, cmap=cmap, vmin=-0.5, vmax=5.5, aspect="auto")
ax.set_yticks(range(len(blades)), [str(i + 1) for i in range(len(blades))], fontsize=5.5)
ax.set_xticks(range(10), [f"{10 * i}" for i in range(10)])
ax.set_xlabel("position along blade (% from root)")
ax.set_ylabel("blade")
cb = fig.colorbar(im, ax=ax, ticks=range(6), fraction=0.04, pad=0.02)
cb.ax.tick_params(labelsize=6)
cb.set_label("severity (our scale)", fontsize=6)
fig.tight_layout(pad=0.2)
fig.savefig(d / "fig_e6a.pdf")

# ---------- E6b: turbine results ----------
R6 = json.load(open(RESULTS / "e6_turbine" / "meta.json"))["summary"]
lams = sorted(float(k) for k in R6)
fig, ax = plt.subplots(figsize=(W, 1.75))
for name, lab, c, m in [("our DP (walk-back)", "our DP (walk-back aware)", BLUE, "o"),
                        ("ignore walk-back", "ignores walk-back", RED, "s"),
                        ("one blade only", "one blade only", GRAY, "^")]:
    ax.errorbar(lams, [R6[str(l)][name][0] for l in lams], yerr=[R6[str(l)][name][1] for l in lams],
                label=lab, color=c, marker=m, ms=3, capsize=1.5, lw=1)
ax.axhline(0, color="k", lw=0.5, ls=":")
ax.set_xticks(lams)
ax.set_xlabel(r"travel cost $\lambda$ per 10% of blade")
ax.set_ylabel("held-out utility")
ax.legend(frameon=False, loc="upper right")
fig.tight_layout(pad=0.2)
fig.savefig(d / "fig_e6b.pdf")
print("wrote", sorted(p.name for p in d.glob("fig_*.pdf")))
