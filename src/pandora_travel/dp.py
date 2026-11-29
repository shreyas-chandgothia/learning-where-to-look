"""Exact dynamic program (handbook Theorems 1 and 3) and exact policy evaluation.

A position is (counts, e): counts[j] = number of visited sites on leg j, e = leg the robot
stands at the end of (None at the base). With b = best value seen so far, the state is
(counts, e, b) (handbook Lemma 1).

Cost models (all used in the handbook):
  walk_back=True   our model: switching legs walks back through the base;
  walk_back=False  order-constraint model of Boodaghians et al.: extending a leg costs only the gap;
  return_home      stopping at a position also pays the walk back to the base (Remark 1);
  opening_costs    compulsory inspection cost per site (Remark 3).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, Optional, Sequence, Tuple, Union

from .instance import Spider

Counts = Tuple[int, ...]
Action = Union[str, int]          # "stop" or a leg index
Policy = Callable[[Counts, Optional[int], float], Action]
TOL = 1e-12


@dataclass(frozen=True)
class CostModel:
    walk_back: bool = True
    return_home: bool = False
    opening_costs: Optional[Tuple[Tuple[float, ...], ...]] = None  # opening_costs[j][i]


def start(inst: Spider) -> Tuple[Counts, Optional[int]]:
    """The start position s_0: nothing visited, robot at the base."""
    return tuple(0 for _ in inst.legs), None


def position(inst: Spider, counts: Counts, e: Optional[int]) -> float:
    """Distance of the robot from the base."""
    if e is None or counts[e] == 0:
        return 0.0
    return inst.legs[e][counts[e] - 1].distance


def can_extend(inst: Spider, counts: Counts, j: int) -> bool:
    return counts[j] < len(inst.legs[j])


def move_cost(inst: Spider, counts: Counts, e: Optional[int], j: int, model: CostModel) -> float:
    """Distance (plus compulsory opening cost) of extending leg j by one site (handbook Lemma 1)."""
    target = inst.legs[j][counts[j]].distance
    here_on_j = inst.legs[j][counts[j] - 1].distance if counts[j] > 0 else 0.0
    if not model.walk_back or e == j:
        d = target - here_on_j
    else:
        d = position(inst, counts, e) + target
    if model.opening_costs is not None:
        d += model.opening_costs[j][counts[j]]
    return d


def stop_value(inst: Spider, counts: Counts, e: Optional[int], b: float, model: CostModel) -> float:
    return b - (position(inst, counts, e) if model.return_home else 0.0)


def _advance(counts: Counts, j: int) -> Counts:
    c = list(counts)
    c[j] += 1
    return tuple(c)


@dataclass
class Solution:
    """Optimal values W(counts, e, b) and decisions, computed lazily with memoization."""
    inst: Spider
    model: CostModel = field(default_factory=CostModel)
    _memo: Dict = field(default_factory=dict, repr=False)

    def options(self, counts: Counts, e: Optional[int], b: float) -> Dict[Action, float]:
        """Value of each option: 'stop' and every extendable leg (the recurrence of Theorem 1)."""
        opts: Dict[Action, float] = {"stop": stop_value(self.inst, counts, e, b, self.model)}
        for j in range(self.inst.k):
            if can_extend(self.inst, counts, j):
                site = self.inst.legs[j][counts[j]]
                nxt = _advance(counts, j)
                avg = sum(p * self.W(nxt, j, max(b, v)) for v, p in site.dist)
                opts[j] = avg - move_cost(self.inst, counts, e, j, self.model)
        return opts

    def W(self, counts: Counts, e: Optional[int], b: float) -> float:
        key = (counts, e, b)
        if key not in self._memo:
            self._memo[key] = max(self.options(counts, e, b).values())
        return self._memo[key]

    def action(self, counts: Counts, e: Optional[int], b: float) -> Action:
        """Argmax decision; ties go to 'stop', then to the lowest leg index."""
        opts = self.options(counts, e, b)
        best = max(opts.values())
        if opts["stop"] >= best - TOL:
            return "stop"
        return min(j for j, v in opts.items() if j != "stop" and v >= best - TOL)

    @property
    def value(self) -> float:
        """OPT = W(s_0, 0)."""
        c, e = start(self.inst)
        return self.W(c, e, 0.0)

    def gain(self, counts: Counts, e: Optional[int], b: float) -> float:
        """G_s(b) = W_s(b) - (stop value): advantage of being allowed to continue (Lemma 2)."""
        return self.W(counts, e, b) - stop_value(self.inst, counts, e, b, self.model)

    def threshold(self, counts: Counts, e: Optional[int], tol: float = 1e-9) -> float:
        """tau_s = smallest b with G_s(b) = 0, by bisection (G is non-increasing, Lemma 2)."""
        lo, hi = 0.0, self.inst.max_value() + 1.0
        if self.gain(counts, e, lo) <= tol:
            return 0.0
        for _ in range(100):
            mid = (lo + hi) / 2
            if self.gain(counts, e, mid) > tol:
                lo = mid
            else:
                hi = mid
        return hi


def solve(inst: Spider, model: CostModel = CostModel()) -> Solution:
    return Solution(inst, model)


def evaluate(inst: Spider, policy: Policy, model: CostModel = CostModel()) -> float:
    """Exact expected utility of a Markov policy (a function of (counts, e, b)) on `inst`."""
    memo: Dict = {}

    def E(counts: Counts, e: Optional[int], b: float) -> float:
        key = (counts, e, b)
        if key in memo:
            return memo[key]
        a = policy(counts, e, b)
        if a == "stop":
            val = stop_value(inst, counts, e, b, model)
        else:
            j = int(a)
            if not can_extend(inst, counts, j):
                raise ValueError(f"policy tried to extend full leg {j}")
            site = inst.legs[j][counts[j]]
            nxt = _advance(counts, j)
            val = sum(p * E(nxt, j, max(b, v)) for v, p in site.dist) - move_cost(inst, counts, e, j, model)
        memo[key] = val
        return val

    c, e = start(inst)
    return E(c, e, 0.0)


def replay(inst: Spider, policy: Policy, values: Sequence[Sequence[float]],
           model: CostModel = CostModel()) -> float:
    """Utility of a policy on one full value vector values[j][i] (one past mission)."""
    counts, e = start(inst)
    b, walked = 0.0, 0.0
    while True:
        a = policy(counts, e, b)
        if a == "stop":
            return stop_value(inst, counts, e, b, model) - walked
        j = int(a)
        walked += move_cost(inst, counts, e, j, model)
        b = max(b, values[j][counts[j]])
        counts, e = _advance(counts, j), j
