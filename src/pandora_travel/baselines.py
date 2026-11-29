"""Baseline policies compared against the optimum in experiment E1."""
from __future__ import annotations

from typing import Dict, Optional, Tuple

from .dp import CostModel, Counts, _advance, move_cost, solve, start
from .fixed_route import RoutePolicy, best_fixed_route, one_sided_values
from .instance import Dist, Spider


def reservation_value(dist: Dist, cost: float) -> float:
    """Weitzman's sigma: E[(V - sigma)^+] = cost (cost > 0)."""
    ev = sum(v * p for v, p in dist)
    lo = min(min(v for v, _ in dist), ev - cost) - 1.0
    hi = max(v for v, _ in dist)
    f = lambda s: sum(p * max(v - s, 0.0) for v, p in dist)
    for _ in range(200):
        mid = (lo + hi) / 2
        if f(mid) > cost:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


class WeitzmanDistancePolicy:
    """Weitzman's rule with cost = distance from the base (ignores where the robot stands).

    Stop if b >= max sigma over unvisited sites; otherwise head toward the unvisited site
    with the largest sigma (one site at a time; sites passed on the way are seen for free).
    """

    def __init__(self, inst: Spider):
        self.inst = inst
        self.sigma: Dict[Tuple[int, int], float] = {
            (j, i): reservation_value(s.dist, s.distance) for j, i, s in inst.sites()}

    def __call__(self, counts: Counts, e: Optional[int], b: float):
        rem = [(sig, j, i) for (j, i), sig in self.sigma.items() if i >= counts[j]]
        if not rem:
            return "stop"
        sig, j, i = max(rem, key=lambda t: (t[0], -t[1], -t[2]))
        return "stop" if b >= sig else j


def nearest_first_policy(inst: Spider, model: CostModel = CostModel()) -> RoutePolicy:
    """Always walk to the closest unvisited frontier site (a fixed route), stopping optimally."""
    counts, e = start(inst)
    route = []
    while sum(counts) < inst.n:
        cands = [(move_cost(inst, counts, e, j, model), j) for j in range(inst.k)
                 if counts[j] < len(inst.legs[j])]
        _, j = min(cands)
        route.append(j)
        counts, e = _advance(counts, j), j
    return RoutePolicy(inst, tuple(route), model)


def no_walkback_policy(inst: Spider):
    """Optimal policy of the order-constraint model (walking back is free), Boodaghians et al."""
    return solve(inst, CostModel(walk_back=False)).action


def best_one_sided_policy(inst: Spider, model: CostModel = CostModel()) -> RoutePolicy:
    vals = one_sided_values(inst, model)
    j = max(range(inst.k), key=lambda t: vals[t])
    return RoutePolicy(inst, tuple([j] * len(inst.legs[j])), model)


def all_baselines(inst: Spider, model: CostModel = CostModel()):
    """name -> policy, for E1."""
    _, fr = best_fixed_route(inst, model)
    return {
        "nearest-first": nearest_first_policy(inst, model),
        "Weitzman (cost = distance)": WeitzmanDistancePolicy(inst),
        "ignore walk-back": no_walkback_policy(inst),
        "best one-sided": best_one_sided_policy(inst, model),
        "best fixed route": fr,
    }
