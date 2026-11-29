"""Fixed-route policies (handbook Section 'Simple policies', Theorem 4).

A route is the order in which legs are extended (on a line: a sequence of L/R moves).
A fixed-route policy follows the route and stops before step j iff b >= t_j. For a given
route the best thresholds come from a chain dynamic program (Lemma 2 on a single chain).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

from .dp import CostModel, Counts, _advance, move_cost, start, stop_value, position
from .instance import Spider

Route = Tuple[int, ...]


def routes(inst: Spider) -> Iterator[Route]:
    """All routes: sequences in which leg j appears len(legs[j]) times (prefix = interval)."""
    remaining = [len(leg) for leg in inst.legs]
    n = sum(remaining)
    cur: List[int] = []

    def rec():
        if len(cur) == n:
            yield tuple(cur)
            return
        for j in range(len(remaining)):
            if remaining[j]:
                remaining[j] -= 1
                cur.append(j)
                yield from rec()
                cur.pop()
                remaining[j] += 1
    yield from rec()


@dataclass
class RoutePolicy:
    """Follow `route`, stopping optimally (chain DP) with respect to the instance `plan_inst`."""
    plan_inst: Spider
    route: Route
    model: CostModel = field(default_factory=CostModel)
    _memo: Dict = field(default_factory=dict, repr=False)

    def __post_init__(self):
        # precompute step costs and site distributions along the route
        counts, e = start(self.plan_inst)
        self.steps = []
        for j in self.route:
            c = move_cost(self.plan_inst, counts, e, j, self.model)
            self.steps.append((c, self.plan_inst.legs[j][counts[j]].dist, j))
            counts, e = _advance(counts, j), j
        self.positions = []
        counts, e = start(self.plan_inst)
        for j in [None] + list(self.route):
            if j is not None:
                counts, e = _advance(counts, j), j
            self.positions.append((counts, e))

    def V(self, step: int, b: float) -> float:
        key = (step, b)
        if key not in self._memo:
            counts, e = self.positions[step]
            stop = stop_value(self.plan_inst, counts, e, b, self.model)
            if step == len(self.steps):
                val = stop
            else:
                c, dist, _ = self.steps[step]
                go = sum(p * self.V(step + 1, max(b, v)) for v, p in dist) - c
                val = max(stop, go)
            self._memo[key] = val
        return self._memo[key]

    def continues(self, step: int, b: float) -> bool:
        if step == len(self.steps):
            return False
        counts, e = self.positions[step]
        c, dist, _ = self.steps[step]
        go = sum(p * self.V(step + 1, max(b, v)) for v, p in dist) - c
        return go > stop_value(self.plan_inst, counts, e, b, self.model) + 1e-12

    @property
    def value(self) -> float:
        return self.V(0, 0.0)

    def __call__(self, counts: Counts, e: Optional[int], b: float):
        step = sum(counts)
        return self.route[step] if self.continues(step, b) else "stop"


@dataclass
class ThresholdRoutePolicy:
    """Explicit thresholds: before step j, continue iff b < thresholds[j]."""
    route: Route
    thresholds: Tuple[float, ...]

    def __call__(self, counts: Counts, e: Optional[int], b: float):
        step = sum(counts)
        if step < len(self.route) and b < self.thresholds[step]:
            return self.route[step]
        return "stop"


def best_fixed_route(inst: Spider, model: CostModel = CostModel(), plan_inst: Optional[Spider] = None):
    """Best route (with optimal stopping) for distributions of `plan_inst` (default: `inst`).

    Returns (value under plan_inst, policy). Number of routes = multinomial(n; n_1..n_k).
    """
    plan = plan_inst if plan_inst is not None else inst
    best_val, best_pol = float("-inf"), None
    for r in routes(plan):
        pol = RoutePolicy(plan, r, model)
        if pol.value > best_val + 1e-12:
            best_val, best_pol = pol.value, pol
    return best_val, best_pol


def one_sided_values(inst: Spider, model: CostModel = CostModel()) -> List[float]:
    """OPT_j for each leg j: best policy that only ever explores leg j."""
    out = []
    for j, leg in enumerate(inst.legs):
        pol = RoutePolicy(inst, tuple([j] * len(leg)), model)
        out.append(pol.value)
    return out
