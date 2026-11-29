"""E3: continuous values (uniform on [0, H_i]); loss of the rounded policy vs. grid step (Theorem 2).

Reference = a very fine grid (gamma_ref), used as a stand-in for the continuous instance.
"""
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import out_dir, parser, write_csv, write_meta
from pandora_travel import evaluate, line, rounded_policy, solve
from pandora_travel.rounding import discretize_continuous

args = parser(__doc__).parse_args()
rng = np.random.default_rng(args.seed)
gamma_ref = 0.25 if args.quick else 0.05
gammas = [4.0, 2.0, 1.0, 0.5] if args.quick else [4.0, 2.0, 1.0, 0.5, 0.25, 0.1]
reps = 3 if args.quick else 20
rows = []
for rep in range(reps):
    n_left, n_right = int(rng.integers(1, 4)), int(rng.integers(1, 4))
    highs = rng.uniform(5, 20, size=n_left + n_right)
    ds = [np.sort(rng.uniform(0.5, 6, size=k)) for k in (n_left, n_right)]

    def build(gamma):
        sides, k = [], 0
        for side in ds:
            leg = []
            for x in side:
                h = float(highs[k]); k += 1
                cdf = lambda v, h=h: min(max(v / h, 0.0), 1.0)   # uniform on [0, h]
                leg.append((float(x), discretize_continuous(cdf, h, gamma)))
            sides.append(leg)
        return line(sides[0], sides[1])

    ref = build(gamma_ref)
    ref_val = solve(ref).value
    for g in gammas:
        t0 = time.perf_counter()
        sol = solve(build(g))
        _ = sol.value
        secs = time.perf_counter() - t0
        real = evaluate(ref, rounded_policy(sol.action, g))
        rows.append((rep, g, ref_val - real, secs))

d = out_dir("e3")
write_csv(d / "e3.csv", rows, ["instance", "gamma", "loss_vs_fine_grid", "seconds"])
fig, axes = plt.subplots(1, 2, figsize=(8, 3.2))
axes[0].plot(gammas, [np.mean([r[2] for r in rows if r[1] == g]) for g in gammas], "o-", label="mean loss")
axes[0].plot(gammas, gammas, "--", color="gray", label="guarantee gamma")
axes[0].set_xscale("log"); axes[0].set_xlabel("grid step gamma"); axes[0].legend(frameon=False)
axes[1].plot(gammas, [np.mean([r[3] for r in rows if r[1] == g]) for g in gammas], "o-")
axes[1].set_xscale("log"); axes[1].set_yscale("log"); axes[1].set_xlabel("grid step gamma"); axes[1].set_ylabel("seconds")
fig.tight_layout()
fig.savefig(d / "e3.png", dpi=150)
write_meta(d / "meta.json", gamma_ref=gamma_ref, gammas=gammas, reps=reps, seed=args.seed)
print("E3: max loss / gamma =", max(r[2] / r[1] for r in rows))
