"""E2: structure of optimal policies.

(a) threshold curve G(b) of the running example (Lemma 2);
(b) FR / OPT on random lines vs. the proven floor 1/2 (Theorem 4);
(c) expected number of direction reversals of the optimal policy vs. n;
(d) value lost to walk-back: OPT vs. the no-walk-back (order-constraint) value.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import expected_reversals, out_dir, parser, write_csv, write_meta
from pandora_travel import CostModel, best_fixed_route, running_example, solve
from pandora_travel.dp import start
from pandora_travel.generators import random_line

args = parser(__doc__).parse_args()
rng = np.random.default_rng(args.seed)
d = out_dir("e2")

# (a) threshold curve
ex = running_example()
sol = solve(ex)
c, e = start(ex)
bs = np.linspace(0, 5, 501)
gs = [sol.gain(c, e, b) for b in bs]
acts = [sol.action(c, e, b) for b in bs]
fig, ax = plt.subplots(figsize=(4.5, 3))
colors = {1: "tab:blue", 0: "tab:orange", "stop": "gray"}
labels = {1: "go right (B)", 0: "go left (A)", "stop": "stop"}
for a in [1, 0, "stop"]:
    idx = [i for i, x in enumerate(acts) if x == a]
    if idx:
        ax.plot(bs[idx], np.array(gs)[idx], ".", ms=2, color=colors[a], label=labels[a])
ax.set_xlabel("best value so far b")
ax.set_ylabel("G(b)")
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig(d / "e2a_threshold_curve.png", dpi=150)

# (b)-(d)
sizes = [2, 4, 6] if args.quick else [2, 4, 6, 8, 10]
per = 15 if args.quick else 150
rows = []
for n in sizes:
    for t in range(per):
        inst = random_line(rng, n)
        opt = solve(inst).value
        if opt <= 1e-6:
            continue
        fr, _ = best_fixed_route(inst)
        nwb = solve(inst, CostModel(walk_back=False)).value
        rev = expected_reversals(inst, solve(inst).action)
        n_left, n_right = len(inst.legs[0]), len(inst.legs[1])
        rows.append((n, t, n_left, n_right, opt, fr, fr / opt, nwb, rev))
write_csv(d / "e2bcd.csv", rows, ["n", "instance", "n_left", "n_right", "OPT", "FR", "FR_over_OPT",
                                  "OPT_no_walkback", "expected_reversals"])

fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))
axes[0].hist([r[6] for r in rows], bins=30)
axes[0].axvline(0.5, color="red", ls="--", label="proven floor 1/2")
axes[0].set_xlabel("FR / OPT")
axes[0].legend(frameon=False)
axes[1].plot(sizes, [np.mean([r[8] for r in rows if r[0] == n]) for n in sizes], "o-")
axes[1].set_xlabel("n")
axes[1].set_ylabel("mean expected reversals")
axes[2].plot(sizes, [np.mean([r[7] / r[4] for r in rows if r[0] == n]) for n in sizes], "o-")
axes[2].set_xlabel("n")
axes[2].set_ylabel("no-walk-back value / OPT")
fig.tight_layout()
fig.savefig(d / "e2bcd.png", dpi=150)
write_meta(d / "meta.json", sizes=sizes, per_size=per, seed=args.seed,
           min_FR_over_OPT=min(r[6] for r in rows),
           one_sided=sum(1 for r in rows if min(r[2], r[3]) == 0))
print(f"E2: {len(rows)} instances ({sum(1 for r in rows if min(r[2], r[3]) == 0)} with all sites on one side); "
      f"min FR/OPT = {min(r[6] for r in rows):.3f}")
