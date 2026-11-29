"""The running examples of the handbook."""
from .instance import Spider, line, point, spider, two_point


def running_example() -> Spider:
    """A at -1: 8 w.p. 1/4 else 0.  B at +1: 4 for sure.  OPT = 3 (go to B)."""
    return line(left=[(1.0, two_point(8.0, 0.25))], right=[(1.0, point(4.0))],
                left_names=["A"], right_names=["B"])


def spider_example() -> Spider:
    """Running example plus C on a third leg at distance 2: 12 w.p. 1/2 else 0.  OPT = 4.5."""
    return spider([[(1.0, two_point(8.0, 0.25))], [(1.0, point(4.0))], [(2.0, two_point(12.0, 0.5))]])


def one_sided_tight(p: float, eta: float) -> Spider:
    """Two sites at -eta and +eta, each worth 1 w.p. p (one-sided policies get about half)."""
    return line(left=[(eta, two_point(1.0, p))], right=[(eta, two_point(1.0, p))])


def fr_gap_example() -> Spider:
    """A line where adapting the route matters: FR / OPT ~ 0.865 (rounded from the e2_fr_search worst case).

    Left:  0.9: 4 w.p. 0.7 (else 0);  1.5: 4.7 for sure.
    Right: 0.3: 11.5 w.p. 0.05;       3.4: 20.5 w.p. 0.3.
    OPT ~ 3.812, best fixed route ~ 3.298.
    """
    return line(left=[(0.9, two_point(4.0, 0.7)), (1.5, point(4.7))],
                right=[(0.3, two_point(11.5, 0.05)), (3.4, two_point(20.5, 0.3))])
