"""Numbers quoted in the handbook's learning sections (binomial, Hoeffding, bounds, pseudo-dimension)."""
import math


def binom_tail(N, p, pred):
    return sum(math.comb(N, k) * p ** k * (1 - p) ** (N - k) for k in range(N + 1) if pred(k))


def test_hoeffding_example():
    # P(phat >= 0.35) with p = 0.25, and the Hoeffding bound exp(-2 N t^2), t = 0.1
    exact = {25: 0.149, 100: 0.016}
    for N, val in exact.items():
        assert abs(binom_tail(N, 0.25, lambda k: k >= math.ceil(0.35 * N - 1e-9)) - val) < 1e-3
        assert binom_tail(N, 0.25, lambda k: k >= math.ceil(0.35 * N - 1e-9)) <= math.exp(-2 * N * 0.01)
    assert binom_tail(400, 0.25, lambda k: k >= 140) < 1e-4
    assert abs(math.exp(-2 * 100 * 0.01) - 0.135) < 1e-3


def test_plug_in_failure_probabilities():
    # plug-in goes to A iff phat > 1/3 (true p = 1/4)
    table = {4: 0.26, 12: 0.16, 100: 0.028}
    for N, val in table.items():
        assert abs(binom_tail(N, 0.25, lambda k: 3 * k > N) - val) < 5e-3
    # for every N >= 78 the failure probability is at most 0.05, and 77 is the last N where it exceeds 0.05
    probs = {N: binom_tail(N, 0.25, lambda k: 3 * k > N) for N in range(1, 400)}
    assert all(probs[N] <= 0.05 for N in range(78, 400))
    assert probs[77] > 0.05
    # the library breaks the tie phat = 1/3 toward A (leg 0), so plug-in errs iff phat >= 1/3:
    # then N >= 88 is needed (the number quoted in the paper)
    probs_ties = {N: binom_tail(N, 0.25, lambda k: 3 * k >= N) for N in range(1, 400)}
    assert all(probs_ties[N] <= 0.05 for N in range(88, 400))
    assert probs_ties[87] > 0.05


def test_theorem5_bound():
    bound = lambda rho, eps: 2 * rho ** 2 * 2 ** 2 * (3 * math.log(2) + math.log(2 / 0.05)) / eps ** 2
    assert abs(bound(11, 0.25) - 89_340) < 10       # rho = 8 + 3 (exact longest walk)
    assert abs(bound(12, 0.25) - 106_322) < 10      # rho = 8 + n * span = 8 + 4


def test_pseudo_dimension_numerics():
    def largest(n):
        N = 1
        while 2 ** (N + 1) <= 2 ** n * (N + 2) ** n:
            N += 1
        return N
    assert largest(2) == 8 and largest(10) == 71
