"""Rounding values down to a grid (handbook Theorem 2)."""
from __future__ import annotations

import math
from typing import Callable, Sequence

from .instance import Dist, Spider, make_dist


def round_down(v: float, gamma: float) -> float:
    return gamma * math.floor(v / gamma + 1e-12)


def round_dist(dist: Dist, gamma: float) -> Dist:
    return make_dist([(round_down(v, gamma), p) for v, p in dist])


def round_instance(inst: Spider, gamma: float) -> Spider:
    return inst.with_dists([[round_dist(s.dist, gamma) for s in leg] for leg in inst.legs])


def discretize_continuous(cdf: Callable[[float], float], high: float, gamma: float) -> Dist:
    """Rounded-down distribution of a continuous value on [0, high], given its CDF.

    Grid point g_k = k * gamma gets mass P(g_k <= V < g_{k+1}); the last point gets P(V >= g_last).
    """
    m = int(math.floor(high / gamma + 1e-12))
    pts = [k * gamma for k in range(m + 1)]
    mass = [cdf(pts[k + 1]) - cdf(pts[k]) for k in range(m)] + [1.0 - cdf(pts[m])]
    total = sum(max(p, 0.0) for p in mass)
    return make_dist([(v, max(p, 0.0) / total) for v, p in zip(pts, mass) if p > 0])


def rounded_policy(policy, gamma: float):
    """Execute a policy computed on the rounded instance by rounding the observed best value."""
    def act(counts, e, b):
        return policy(counts, e, round_down(b, gamma))
    return act
