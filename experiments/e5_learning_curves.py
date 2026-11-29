"""E5: learning curves (Theorems 5, 6).

True expected utility of the plug-in policy and of the fixed-route learner vs. the number N of
past missions, with reference lines at OPT, FR and OPT/2. The fixed-route learner here is
"best route + chain-DP stopping on the empirical distributions" (NOT exact ERM; see handbook).
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import out_dir, parser, write_csv, write_meta
from pandora_travel import (best_fixed_route, evaluate, fixed_route_learner, fr_gap_example, plug_in,
                            running_example, sample_missions, solve)
from pandora_travel.generators import random_line

args = parser(__doc__).parse_args()
rng = np.random.default_rng(args.seed)
Ns = [2, 8, 32, 128] if args.quick else [2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]
reps = 10 if args.quick else 100
instances = {"running example": running_example(),
             "random line (n=6)": random_line(np.random.default_rng(args.seed + 1), 6, family="sure_gamble"),
             "adaptivity matters (FR/OPT = 0.865)": fr_gap_example()}
rows = []
d = out_dir("e5")
fig, axes = plt.subplots(1, len(instances), figsize=(5 * len(instances), 3.4))
for ax, (name, inst) in zip(np.atleast_1d(axes), instances.items()):
    opt = solve(inst).value
    fr, _ = best_fixed_route(inst)
    for N in Ns:
        for r in range(reps):
            M = sample_missions(inst, N, rng)
            rows.append((name, N, r, "plug-in", evaluate(inst, plug_in(inst, M))))
            rows.append((name, N, r, "fixed-route learner", evaluate(inst, fixed_route_learner(inst, M))))
    for learner, mk in [("plug-in", "o-"), ("fixed-route learner", "s-")]:
        ax.plot(Ns, [np.mean([x[4] for x in rows if x[0] == name and x[1] == N and x[3] == learner]) for N in Ns],
                mk, label=learner)
    ax.axhline(opt, color="black", lw=0.8, label="OPT")
    ax.axhline(fr, color="gray", ls="--", lw=0.8, label="FR")
    ax.axhline(opt / 2, color="red", ls=":", lw=0.8, label="OPT/2")
    ax.set_xscale("log"); ax.set_xlabel("past missions N"); ax.set_ylabel("true expected utility")
    ax.set_title(name); ax.legend(frameon=False, fontsize=8)
fig.tight_layout()
fig.savefig(d / "e5_learning_curves.png", dpi=150)
write_csv(d / "e5.csv", rows, ["instance", "N", "rep", "learner", "true_value"])
write_meta(d / "meta.json", Ns=Ns, reps=reps, seed=args.seed)
print("E5 done:", len(rows), "runs")
