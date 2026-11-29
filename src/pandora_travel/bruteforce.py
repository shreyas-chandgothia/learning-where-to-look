"""Brute-force optimum that does NOT use the interval structure (handbook Lemma 1).

The robot may walk from its current site to ANY unvisited site. Every unvisited site on the
walked path is revealed for free (inspection is free), and the robot reacts only on arrival.
The state is (set of visited sites, current site, best value). Exponential in n; use n <= 7.
Used by experiment E0 and the tests to check the dynamic program of dp.py.
"""
from __future__ import annotations

import itertools
from functools import lru_cache
from typing import FrozenSet, List, Optional, Tuple

from .instance import Spider

SiteId = Tuple[int, int]  # (leg, index)


def _path(inst: Spider, loc: Optional[SiteId], t: SiteId) -> Tuple[float, List[SiteId]]:
    """Distance and sites passed (in order, ending at t) when walking from loc to t."""
    tj, ti = t
    if loc is not None and loc[0] == tj:
        lj, li = loc
        step = 1 if ti > li else -1
        passed = [(tj, i) for i in range(li + step, ti + step, step)]
        dist = abs(inst.legs[tj][ti].distance - inst.legs[lj][li].distance)
        return dist, passed
    passed: List[SiteId] = []
    dist = 0.0
    if loc is not None:
        lj, li = loc
        passed += [(lj, i) for i in range(li - 1, -1, -1)]
        dist += inst.legs[lj][li].distance
    passed += [(tj, i) for i in range(0, ti + 1)]
    dist += inst.legs[tj][ti].distance
    return dist, passed


def brute_force_value(inst: Spider) -> float:
    all_sites = [(j, i) for j, leg in enumerate(inst.legs) for i in range(len(leg))]

    @lru_cache(maxsize=None)
    def V(visited: FrozenSet[SiteId], loc: Optional[SiteId], b: float) -> float:
        best = b  # stop
        for t in all_sites:
            if t in visited:
                continue
            dist, passed = _path(inst, loc, t)
            new = [s for s in passed if s not in visited]
            dists = [inst.legs[j][i].dist for j, i in new]
            total = 0.0
            for combo in itertools.product(*dists):
                p = 1.0
                bb = b
                for v, q in combo:
                    p *= q
                    bb = max(bb, v)
                total += p * V(visited | frozenset(new), t, bb)
            best = max(best, total - dist)
        return best

    return V(frozenset(), None, 0.0)
