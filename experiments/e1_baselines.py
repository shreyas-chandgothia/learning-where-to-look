"""E1: simple rules vs. the optimum (value / OPT) on three instance families."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import out_dir, parser, write_csv, write_meta
from pandora_travel import all_baselines, evaluate, solve
from pandora_travel.generators import random_line

args = parser(__doc__).parse_args()
rng = np.random.default_rng(args.seed)
per_family = 20 if args.quick else 200
n = 6 if args.quick else 8
families = ["uniform", "sure_gamble", "clustered"]
rows = []
for fam in families:
    done = 0
    while done < per_family:
        inst = random_line(rng, n, family=fam)
        opt = solve(inst).value
        if opt <= 1e-6:
            continue  # ratio undefined when stopping at once is optimal
        for name, pol in all_baselines(inst).items():
            rows.append((fam, done, name, evaluate(inst, pol) / opt))
        done += 1

d = out_dir("e1")
write_csv(d / "e1.csv", rows, ["family", "instance", "policy", "value_over_opt"])
names = list(dict.fromkeys(r[2] for r in rows))
fig, axes = plt.subplots(1, len(families), figsize=(4 * len(families), 3.6), sharey=True)
for ax, fam in zip(axes, families):
    data = [[r[3] for r in rows if r[0] == fam and r[2] == nm] for nm in names]
    ax.boxplot(data, showfliers=False)
    ax.set_xticks(range(1, len(names) + 1), names, rotation=35, ha="right", fontsize=8)
    ax.set_title(fam)
    ax.axhline(1.0, color="gray", lw=0.8, ls="--")
axes[0].set_ylabel("value / OPT")
fig.tight_layout()
fig.savefig(d / "e1_boxplot.png", dpi=150)
write_meta(d / "meta.json", n=n, per_family=per_family, seed=args.seed)
for fam in families:
    for nm in names:
        v = [r[3] for r in rows if r[0] == fam and r[2] == nm]
        print(f"E1 {fam:12s} {nm:28s} median {np.median(v):.3f}  min {np.min(v):.3f}")
