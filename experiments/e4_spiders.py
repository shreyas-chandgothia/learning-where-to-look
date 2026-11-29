"""E4: spiders (Theorem 3): running time vs. n for k = 2, 3, 4 legs, and value lost to walk-back."""
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import out_dir, parser, write_csv, write_meta
from pandora_travel import CostModel, solve
from pandora_travel.generators import random_spider

args = parser(__doc__).parse_args()
rng = np.random.default_rng(args.seed)
per_leg = {2: [2, 4, 6] if args.quick else [2, 4, 6, 8, 10],
           3: [1, 2, 3] if args.quick else [1, 2, 3, 4, 5],
           4: [1, 2] if args.quick else [1, 2, 3, 4]}
reps = 2 if args.quick else 10
rows = []
for k, sizes in per_leg.items():
    for m in sizes:
        for rep in range(reps):
            inst = random_spider(rng, [m] * k)
            t0 = time.perf_counter()
            opt = solve(inst).value
            secs = time.perf_counter() - t0
            nwb = solve(inst, CostModel(walk_back=False)).value
            rows.append((k, m * k, rep, secs, opt, nwb))

d = out_dir("e4")
write_csv(d / "e4.csv", rows, ["k", "n", "rep", "seconds", "OPT", "OPT_no_walkback"])
fig, axes = plt.subplots(1, 2, figsize=(8, 3.2))
for k in per_leg:
    ns = sorted({r[1] for r in rows if r[0] == k})
    axes[0].plot(ns, [np.mean([r[3] for r in rows if r[0] == k and r[1] == n]) for n in ns], "o-", label=f"k={k}")
    axes[1].plot(ns, [np.mean([(r[5] - r[4]) for r in rows if r[0] == k and r[1] == n]) for n in ns], "o-", label=f"k={k}")
axes[0].set_yscale("log"); axes[0].set_xlabel("n"); axes[0].set_ylabel("seconds"); axes[0].legend(frameon=False)
axes[1].set_xlabel("n"); axes[1].set_ylabel("no-walk-back value - OPT"); axes[1].legend(frameon=False)
fig.tight_layout()
fig.savefig(d / "e4.png", dpi=150)
write_meta(d / "meta.json", per_leg=per_leg, reps=reps, seed=args.seed)
print("E4 done:", len(rows), "instances")
