"""E0: the dynamic program (Theorems 1, 3) agrees with brute force that does not assume Lemma 1."""
import numpy as np

from common import out_dir, parser, write_csv, write_meta
from pandora_travel import brute_force_value, solve
from pandora_travel.generators import random_line, random_spider

args = parser(__doc__).parse_args()
rng = np.random.default_rng(args.seed)
total = 40 if args.quick else 500
rows, worst = [], 0.0
for t in range(total):
    if t % 4 == 3:
        inst = random_spider(rng, [int(x) for x in rng.integers(0, 3, size=3)])
        kind = "spider3"
    else:
        fam = ["uniform", "sure_gamble", "clustered"][t % 3]
        inst = random_line(rng, int(rng.integers(1, 7)), family=fam, levels=int(rng.integers(1, 4)))
        kind = "line-" + fam
    if inst.n == 0:
        continue
    dp, bf = solve(inst).value, brute_force_value(inst)
    worst = max(worst, abs(dp - bf))
    rows.append((t, kind, inst.n, dp, bf, abs(dp - bf)))

d = out_dir("e0")
write_csv(d / "e0.csv", rows, ["instance", "kind", "n", "dp_value", "bruteforce_value", "abs_diff"])
write_meta(d / "meta.json", instances=len(rows), max_abs_diff=worst, seed=args.seed)
print(f"E0: {len(rows)} instances, max |DP - brute force| = {worst:.2e}")
