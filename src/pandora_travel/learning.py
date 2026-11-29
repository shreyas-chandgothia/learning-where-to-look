"""Learning from past missions (handbook Theorems 5 and 6).

A past mission records the value of every site: values[j][i]. Two learners:
  plug_in             estimate each site's distribution, run the exact DP (Theorem 5);
  fixed_route_learner best route + chain-DP stopping on the empirical distributions.
                      NOTE: this is NOT exact ERM; its guarantee comes from Theorem 5 / Guo et al.
  erm_fixed_route     exact ERM over fixed routes and thresholds by brute force (tiny n only),
                      the learner analysed in Theorem 6.
"""
from __future__ import annotations

import itertools
from collections import Counter
from typing import List, Sequence

import numpy as np

from .dp import CostModel, replay, solve
from .fixed_route import ThresholdRoutePolicy, best_fixed_route, routes
from .instance import Spider, make_dist, point

Mission = List[List[float]]


def sample_missions(inst: Spider, N: int, rng: np.random.Generator) -> List[Mission]:
    out = []
    for _ in range(N):
        m = []
        for leg in inst.legs:
            row = []
            for s in leg:
                vals = [v for v, _ in s.dist]
                probs = [p for _, p in s.dist]
                row.append(float(vals[rng.choice(len(vals), p=probs)]))
            m.append(row)
        out.append(m)
    return out


def empirical_instance(inst: Spider, missions: Sequence[Mission]) -> Spider:
    """Same geometry; each site's distribution = frequencies in the missions (point mass 0 if N = 0)."""
    dists = []
    for j, leg in enumerate(inst.legs):
        row = []
        for i in range(len(leg)):
            if not missions:
                row.append(point(0.0))
                continue
            c = Counter(m[j][i] for m in missions)
            row.append(make_dist([(v, k / len(missions)) for v, k in c.items()]))
        dists.append(row)
    return inst.with_dists(dists)


def plug_in(inst: Spider, missions: Sequence[Mission], model: CostModel = CostModel()):
    """Policy of the exact DP computed on the empirical distributions."""
    return solve(empirical_instance(inst, missions), model).action


def fixed_route_learner(inst: Spider, missions: Sequence[Mission], model: CostModel = CostModel()):
    """Best route with chain-DP stopping, both computed on the empirical distributions (not ERM)."""
    _, pol = best_fixed_route(inst, model, plan_inst=empirical_instance(inst, missions))
    return pol


def erm_fixed_route(inst: Spider, missions: Sequence[Mission], model: CostModel = CostModel()):
    """Exact ERM over fixed-route policies (Theorem 6). Exponential: use only for tiny n and N.

    For each route, threshold t_j only matters through its position among the observed
    best-so-far values b_j(m), so candidates are those values plus +infinity.
    """
    best_avg, best_pol = float("-inf"), None
    for r in routes(inst):
        cands = []
        for step in range(len(r)):
            vals = set()
            for m in missions:
                counts = [0] * inst.k
                b = 0.0
                for jj in r[:step]:
                    b = max(b, m[jj][counts[jj]])
                    counts[jj] += 1
                vals.add(b)
            # continue iff b < t: t = v stops at b >= v; t = inf always continues
            cands.append(sorted(vals) + [float("inf")])
        for ts in itertools.product(*cands):
            pol = ThresholdRoutePolicy(r, tuple(ts))
            avg = float(np.mean([replay(inst, pol, m, model) for m in missions]))
            if avg > best_avg + 1e-12:
                best_avg, best_pol = avg, pol
    return best_pol
