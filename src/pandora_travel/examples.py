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
