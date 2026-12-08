"""E2 on spiders: how often is the best fixed route optimal on random k-leg spiders?

Theorem 4 only guarantees OPT_FR >= OPT / k on a k-leg spider. This script measures the ratio
OPT_FR / OPT on random spiders (every leg has at least one site), for two value families.
"""
import numpy as np

from common import out_dir, parser, write_csv, write_meta
from pandora_travel import best_fixed_route, solve
from pandora_travel.generators import random_spider

args = parser(__doc__).parse_args()
rng = np.random.default_rng(args.seed)
per = 50 if args.quick else 500
shapes = [[2, 2, 2], [3, 3, 3], [2, 2, 2, 2]]
families = ["uniform", "sure_gamble"]
rows = []
for fam in families:
    for shape in shapes:
        done = skipped = 0
        while done < per:
            inst = random_spider(rng, shape, family=fam)
            opt = solve(inst).value
            if opt <= 1e-6:  # staying at the base is optimal: ratio undefined
                skipped += 1
                continue
            fr, _ = best_fixed_route(inst)
            rows.append((fam, "x".join(map(str, shape)), done, opt, fr, fr / opt))
            done += 1
        print(f"{fam:12s} legs {shape}: skipped {skipped} with OPT = 0")
d = out_dir("e2_spiders")
write_csv(d / "e2_spiders.csv", rows, ["family", "legs", "instance", "OPT", "FR", "FR_over_OPT"])
summary = {}
for fam in families:
    for shape in shapes:
        key = f"{fam} {'x'.join(map(str, shape))}"
        v = [r[5] for r in rows if r[0] == fam and r[1] == "x".join(map(str, shape))]
        summary[key] = {"instances": len(v), "share_FR_equals_OPT": float(np.mean([x > 1 - 1e-9 for x in v])),
                        "min_FR_over_OPT": float(min(v))}
        print(f"{key:22s} FR = OPT on {100 * summary[key]['share_FR_equals_OPT']:.1f}%   min FR/OPT {min(v):.4f}")
write_meta(d / "meta.json", per=per, shapes=shapes, families=families, seed=args.seed, summary=summary)
