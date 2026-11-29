"""Problem instances: sites on the legs of a spider (a line is a spider with 2 legs).

Notation follows the project handbook:
  - the base is at distance 0;
  - leg j carries sites at distances 0 < x^j_1 < x^j_2 < ... (numbered outward);
  - each site holds an independent value drawn from a finite distribution;
  - utility = best value found - total distance walked.

A *line* is represented as a spider with leg 0 = left side and leg 1 = right side.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Sequence, Tuple

Dist = Tuple[Tuple[float, float], ...]  # ((value, probability), ...)


def make_dist(pairs: Sequence[Tuple[float, float]]) -> Dist:
    """Normalize a finite distribution: merge equal values, drop zero-probability values."""
    acc: dict = {}
    for v, p in pairs:
        if p < 0:
            raise ValueError("negative probability")
        if p > 0:
            acc[float(v)] = acc.get(float(v), 0.0) + float(p)
    total = sum(acc.values())
    if total <= 0:
        raise ValueError("distribution has no mass")
    if abs(total - 1.0) > 1e-9:
        raise ValueError(f"probabilities sum to {total}, not 1")
    return tuple(sorted(acc.items()))


def point(v: float) -> Dist:
    """A value that is certain."""
    return ((float(v), 1.0),)


def two_point(high: float, p: float, low: float = 0.0) -> Dist:
    """`high` with probability p, else `low`."""
    return make_dist([(high, p), (low, 1.0 - p)])


@dataclass(frozen=True)
class Site:
    distance: float  # distance from the base along its leg
    dist: Dist       # value distribution
    name: str = ""


@dataclass(frozen=True)
class Spider:
    """legs[j] = sites on leg j, ordered by increasing distance from the base."""
    legs: Tuple[Tuple[Site, ...], ...]

    def __post_init__(self):
        for leg in self.legs:
            ds = [s.distance for s in leg]
            if any(d <= 0 for d in ds):
                raise ValueError("site distances must be positive")
            if any(b <= a for a, b in zip(ds, ds[1:])):
                raise ValueError("sites on a leg must have strictly increasing distances")

    @property
    def k(self) -> int:
        return len(self.legs)

    @property
    def n(self) -> int:
        return sum(len(leg) for leg in self.legs)

    def sites(self) -> List[Tuple[int, int, Site]]:
        """All sites as (leg, index, site); index is 0-based along the leg."""
        return [(j, i, s) for j, leg in enumerate(self.legs) for i, s in enumerate(leg)]

    def max_value(self) -> float:
        return max((v for _, _, s in self.sites() for v, _ in s.dist), default=0.0)

    def span_bound(self) -> float:
        """A safe upper bound D-bar on the distance any policy walks: n * (sum of two longest legs)."""
        ends = sorted((leg[-1].distance for leg in self.legs if leg), reverse=True)
        two = sum(ends[:2])
        return self.n * two

    def with_dists(self, dists: Sequence[Sequence[Dist]]) -> "Spider":
        """Same geometry, new distributions (dists[j][i] for site i of leg j)."""
        return Spider(tuple(tuple(Site(s.distance, dists[j][i], s.name) for i, s in enumerate(leg))
                            for j, leg in enumerate(self.legs)))

    def restrict_to_leg(self, j: int) -> "Spider":
        return Spider((self.legs[j],))


def line(left: Sequence[Tuple[float, Dist]], right: Sequence[Tuple[float, Dist]],
         left_names: Sequence[str] = (), right_names: Sequence[str] = ()) -> Spider:
    """Build a line instance. `left`/`right` are lists of (distance, dist), nearest first."""
    def mk(side, names):
        names = list(names) + [""] * (len(side) - len(names))
        return tuple(Site(float(d), dist, nm) for (d, dist), nm in zip(side, names))
    return Spider((mk(left, left_names), mk(right, right_names)))


def spider(legs: Sequence[Sequence[Tuple[float, Dist]]]) -> Spider:
    return Spider(tuple(tuple(Site(float(d), dist) for d, dist in leg) for leg in legs))
