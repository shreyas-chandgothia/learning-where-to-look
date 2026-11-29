"""E2(b'): search for lines where the best fixed route is far below the optimum (open problem 1).

Theorem 4 proves FR / OPT >= 1/2. Random search over small lines (up to 3 + 3 sites), followed by
local search from the worst instance found. Evidence only, not a proof. (Ported from Arjun's
theory_checks/fr_ratio_search.py onto the library.)
"""
import numpy as np

from common import out_dir, parser, write_meta
from pandora_travel import best_fixed_route, line, make_dist, solve

args = parser(__doc__).parse_args()
rng = np.random.default_rng(args.seed)
n_random = 2000 if args.quick else 20000
n_local = 600 if args.quick else 6000


def rand_dist():
    if rng.random() < 0.5:
        return [(float(rng.uniform(0, 10)), 1.0)]
    p = float(rng.choice([0.05, 0.1, 0.2, 0.3, 0.5, 0.7]))
    return [(float(rng.uniform(0, 20)), p), (float(rng.uniform(0, 3)), 1 - p)]


def build(L, R):
    """L, R: lists of (distance, [(value, prob), ...]); distances made strictly increasing."""
    def side(S):
        S = sorted(S, key=lambda s: s[0])
        out, last = [], 0.0
        for x, d in S:
            x = max(x, last + 1e-3)
            out.append((x, make_dist(d)))
            last = x
        return out
    return line(side(L), side(R))


def ratio(L, R):
    inst = build(L, R)
    opt = solve(inst).value
    if opt < 0.5:
        return None
    fr, _ = best_fixed_route(inst)
    return fr / opt


def rand_inst():
    return ([(float(rng.uniform(0.05, 4)), rand_dist()) for _ in range(int(rng.integers(1, 4)))],
            [(float(rng.uniform(0.05, 4)), rand_dist()) for _ in range(int(rng.integers(1, 4)))])


worst = (np.inf, None)
for _ in range(n_random):
    L, R = rand_inst()
    r = ratio(L, R)
    if r is not None and r < worst[0]:
        worst = (r, (L, R))
print(f"random search ({n_random} lines): worst FR/OPT = {worst[0]:.4f}")


def perturb(S):
    return [(max(0.01, x + rng.normal(0, 0.2)), [(max(0.0, v + rng.normal(0, 0.5)), p) for v, p in d]) for x, d in S]


cur = worst
for _ in range(n_local):
    L2, R2 = perturb(cur[1][0]), perturb(cur[1][1])
    r = ratio(L2, R2)
    if r is not None and r < cur[0]:
        cur = (r, (L2, R2))
print(f"after local search ({n_local} steps): worst FR/OPT = {cur[0]:.4f}  (proven floor 0.5)")
d = out_dir("e2_fr_search")
write_meta(d / "meta.json", seed=args.seed, n_random=n_random, n_local=n_local,
           worst_after_random=float(worst[0]), worst_after_local=float(cur[0]),
           worst_instance={"left": cur[1][0], "right": cur[1][1]})
