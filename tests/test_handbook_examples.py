"""Every number quoted in the handbook's worked examples, checked against the code."""
import math

from pandora_travel import (CostModel, WeitzmanDistancePolicy, best_fixed_route, evaluate,
                            no_walkback_policy, one_sided_tight, one_sided_values, reservation_value,
                            round_instance, rounded_policy, running_example, solve, spider_example,
                            two_point, point, fr_gap_example)
from pandora_travel.dp import start

close = lambda a, b: math.isclose(a, b, abs_tol=1e-9)
EX = running_example()
LEFT, RIGHT = 0, 1


def test_opt_and_first_move():
    sol = solve(EX)
    assert close(sol.value, 3.0)
    c, e = start(EX)
    opts = sol.options(c, e, 0.0)
    assert close(opts[LEFT], 2.5) and close(opts[RIGHT], 3.0)
    assert sol.action(c, e, 0.0) == RIGHT


def test_dp_table():
    sol = solve(EX)
    at_A, at_B = ((1, 0), LEFT), ((0, 1), RIGHT)
    assert close(sol.options(*at_A, 0.0)[RIGHT], 2.0) and sol.action(*at_A, 0.0) == RIGHT
    assert sol.action(*at_A, 4.0) == "stop" and sol.action(*at_A, 8.0) == "stop"
    assert close(sol.options(*at_B, 4.0)[LEFT], 3.0) and sol.action(*at_B, 4.0) == "stop"
    assert close(sol.options(*at_B, 8.0)[LEFT], 6.0)


def test_threshold_curve():
    sol = solve(EX)
    c, e = start(EX)
    # G(b) = 3 - b on [0, 8/3], 1 - b/4 on [8/3, 4], 0 after (Lemma 2 example)
    for b, g in [(0, 3), (2, 1), (2.5, 0.5), (3, 0.25), (3.5, 0.125), (4, 0), (5, 0)]:
        assert close(sol.gain(c, e, b), g), (b, sol.gain(c, e, b))
    assert sol.action(c, e, 2.0) == RIGHT and sol.action(c, e, 3.0) == LEFT
    assert abs(sol.threshold(c, e) - 4.0) < 1e-6
    assert abs(sol.threshold((1, 0), LEFT) - 2.0) < 1e-6   # Weitzman check at A
    assert sol.threshold((0, 1), RIGHT) == 0.0              # never go on from B


def test_weitzman_fails():
    assert abs(reservation_value(two_point(8, 0.25), 1.0) - 4.0) < 1e-9
    assert abs(reservation_value(point(4), 1.0) - 3.0) < 1e-9
    assert close(evaluate(EX, WeitzmanDistancePolicy(EX)), 2.5)


def test_variants():
    assert close(solve(EX, CostModel(return_home=True)).value, 2.0)
    oc = lambda c: CostModel(opening_costs=((c,), (c,)))
    assert close(solve(EX, oc(0.5)).value, 2.5)
    sol = solve(EX, oc(1.5))
    c, e = start(EX)
    assert close(sol.options(c, e, 0)[LEFT], -0.125) and close(sol.options(c, e, 0)[RIGHT], 1.5)
    # return home: redefined gain at B holding 4 is 0
    rh = solve(EX, CostModel(return_home=True))
    assert close(rh.W((0, 1), RIGHT, 4.0), 3.0) and close(rh.gain((0, 1), RIGHT, 4.0), 0.0)


def test_walk_back_vs_order_constraints():
    assert close(solve(EX, CostModel(walk_back=False)).value, 3.25)
    assert close(evaluate(EX, no_walkback_policy(EX)), 2.5)
    sp = spider_example()
    assert close(solve(sp).value, 4.5)
    assert close(solve(sp, CostModel(walk_back=False)).value, 5.625)
    assert close(evaluate(sp, no_walkback_policy(sp)), 4.25)


def test_fixed_routes():
    assert [round(v, 9) for v in one_sided_values(EX)] == [1.0, 3.0]
    fr, _ = best_fixed_route(EX)
    assert close(fr, 3.0)
    sp = spider_example()
    assert [round(v, 9) for v in one_sided_values(sp)] == [1.0, 3.0, 4.0]
    inst = one_sided_tight(0.1, 0.001)
    ratio = solve(inst).value / max(one_sided_values(inst))
    assert abs(ratio - 1.89) < 0.01


def test_rounding_examples():
    for gamma, rounded_opt, real in [(3, 2.0, 3.0), (5, 0.25, 1.0)]:
        r = round_instance(EX, gamma)
        sol = solve(r)
        assert close(sol.value, rounded_opt)
        assert close(evaluate(EX, rounded_policy(sol.action, gamma)), real)
        assert real >= rounded_opt >= 3.0 - gamma


def test_fr_gap_example():
    inst = fr_gap_example()
    opt, (fr, _) = solve(inst).value, best_fixed_route(inst)
    assert abs(opt - 3.81215) < 1e-6 and abs(fr - 3.298) < 1e-6
    assert 0.86 < fr / opt < 0.87
