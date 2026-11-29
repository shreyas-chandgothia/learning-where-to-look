"""Randomized checks of the theorems on small instances."""
import math

import numpy as np

from pandora_travel import (best_fixed_route, brute_force_value, erm_fixed_route, evaluate,
                            fixed_route_learner, one_sided_values, plug_in, replay, running_example,
                            sample_missions, solve)
from pandora_travel.fixed_route import ThresholdRoutePolicy
from pandora_travel.generators import random_line, random_spider

close = lambda a, b: math.isclose(a, b, abs_tol=1e-7)


def test_dp_matches_brute_force():
    """Theorem 1/3 (and Lemma 1): DP value = brute force without the interval assumption."""
    rng = np.random.default_rng(0)
    for t in range(40):
        inst = random_line(rng, int(rng.integers(1, 6)), family=["uniform", "sure_gamble", "clustered"][t % 3])
        assert close(solve(inst).value, brute_force_value(inst))
    for t in range(15):
        inst = random_spider(rng, [int(x) for x in rng.integers(0, 3, size=3)])
        if inst.n == 0:
            continue
        assert close(solve(inst).value, brute_force_value(inst))


def test_threshold_monotone():
    """Lemma 2: G_s(b) is non-increasing in b at the start position."""
    rng = np.random.default_rng(1)
    for _ in range(20):
        inst = random_line(rng, 5)
        sol = solve(inst)
        c, e = (0, 0), None
        gs = [sol.gain(c, e, b) for b in np.linspace(0, inst.max_value() + 1, 41)]
        assert all(g1 >= g2 - 1e-9 for g1, g2 in zip(gs, gs[1:]))
        assert gs[-1] < 1e-9


def test_fixed_route_half():
    """Theorem 4: OPT >= FR >= max one-sided >= OPT/2, and OPT <= sum of one-sided optima."""
    rng = np.random.default_rng(2)
    for _ in range(40):
        inst = random_line(rng, int(rng.integers(1, 7)))
        opt = solve(inst).value
        fr, pol = best_fixed_route(inst)
        sides = one_sided_values(inst)
        assert opt >= fr - 1e-9 >= max(sides) - 2e-9
        assert opt <= sum(sides) + 1e-9
        assert fr >= opt / 2 - 1e-9
        assert close(evaluate(inst, pol), fr)


def test_learning_examples():
    ex = running_example()
    S = [[[8.0], [4.0]], [[0.0], [4.0]], [[0.0], [4.0]], [[0.0], [4.0]]]
    S2 = [[[8.0], [4.0]], [[8.0], [4.0]], [[0.0], [4.0]], [[0.0], [4.0]]]
    stop_if_8 = ThresholdRoutePolicy((0, 1), (float("inf"), 8.0))
    assert np.mean([replay(ex, stop_if_8, m) for m in S]) == 2.5
    assert np.mean([replay(ex, stop_if_8, m) for m in S2]) == 4.0
    # plug-in: exact frequencies recover OPT; unlucky data picks A (true value 2.5)
    assert close(evaluate(ex, plug_in(ex, S)), 3.0)
    assert close(evaluate(ex, plug_in(ex, S2)), 2.5)
    # exact ERM (Theorem 6 learner) on the same data
    assert close(evaluate(ex, erm_fixed_route(ex, S)), 3.0)
    assert close(evaluate(ex, erm_fixed_route(ex, S2)), 2.5)
    # learners converge with many samples
    rng = np.random.default_rng(3)
    M = sample_missions(ex, 2000, rng)
    assert close(evaluate(ex, plug_in(ex, M)), 3.0)
    assert close(evaluate(ex, fixed_route_learner(ex, M)), 3.0)
