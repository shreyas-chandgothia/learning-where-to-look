"""Random instance families used in the experiments."""
from __future__ import annotations

from typing import List

import numpy as np

from .instance import Dist, Spider, make_dist, spider


def _random_dist(rng: np.random.Generator, high: float, levels: int) -> Dist:
    vals = np.sort(rng.choice(np.arange(0, int(high) + 1), size=levels, replace=False)).astype(float)
    probs = rng.dirichlet(np.ones(levels))
    return make_dist(list(zip(vals, probs)))


def random_line(rng: np.random.Generator, n: int, family: str = "uniform", high: float = 20.0,
                levels: int = 2, max_dist: float = 10.0) -> Spider:
    """A random line with n sites (split at random between the two sides).

    families: 'uniform'     positions uniform, values with `levels` random levels;
              'sure_gamble' near sites hold sure moderate values, far sites hold rare high values;
              'clustered'   sites in two tight clusters at random distances.
    """
    return random_spider(rng, [n], family, high, levels, max_dist, as_line=True)


def random_spider(rng: np.random.Generator, ns: List[int], family: str = "uniform", high: float = 20.0,
                  levels: int = 2, max_dist: float = 10.0, as_line: bool = False) -> Spider:
    if as_line:
        n = ns[0]
        n_left = int(rng.integers(0, n + 1))
        ns = [n_left, n - n_left]
    legs = []
    for nj in ns:
        if family == "clustered":
            centre = rng.uniform(1.0, max_dist)
            ds = np.sort(centre + rng.uniform(0, 0.5, size=nj))
        else:
            ds = np.sort(rng.uniform(0.2, max_dist, size=nj))
        ds = np.maximum.accumulate(ds + np.arange(nj) * 1e-6)
        leg = []
        for d in ds:
            if family == "sure_gamble":
                if d < max_dist / 2:
                    dist = make_dist([(float(rng.integers(1, high // 3 + 1)), 1.0)])
                else:
                    p = float(rng.uniform(0.05, 0.4))
                    dist = make_dist([(high, p), (0.0, 1 - p)])
            else:
                dist = _random_dist(rng, high, levels)
            leg.append((float(d), dist))
        legs.append(leg)
    return spider(legs)
