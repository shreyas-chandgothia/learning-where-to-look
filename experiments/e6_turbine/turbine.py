"""E6 building blocks: Blade30 severities -> line (one blade) and turbine (3-leg spider) instances.

Data: data/blade30/severity_matrix.csv (written by extract_severity.py), one row per blade,
columns seg0_tip ... seg9_root, values = worst damage severity in that 10% stretch on OUR 0-5 scale.
Here every blade is converted to ROOT-FIRST order: index 0 = stretch nearest the hub, 9 = tip.

Distances are in units of one stretch, and the travel cost per stretch is lambda, so a site i
stretches from the base sits at distance i * lambda (utility = worst severity found - lambda * stretches walked).

Layouts
  turbine  base = hub; each blade of the triple is a leg; site i of a leg at distance (i+1) * lambda.
  line     one blade; base at mid-span; left = the 5 stretches toward the tip, right = the 5 toward
           the root, each at distances 1..5 (times lambda). (A negative-control layout: see README.)
"""
from __future__ import annotations

import csv
import itertools
import pathlib
import sys
from collections import Counter
from typing import Dict, List, Sequence

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from pandora_travel import make_dist, spider  # noqa: E402

DATA = ROOT / "data" / "blade30" / "severity_matrix.csv"
Blades = Dict[str, List[float]]  # blade name -> severities, root first


def load_blades(path: pathlib.Path = DATA) -> Blades:
    """Read the tip-first matrix and return root-first severity lists, ordered by blade number."""
    if not path.exists():
        raise SystemExit(f"missing {path}: download Blade30 and run experiments/e6_turbine/extract_severity.py "
                         "(see experiments/e6_turbine/README.md)")
    out = {}
    with open(path) as f:
        r = csv.reader(f)
        header = next(r)
        if not header[1].endswith("tip"):
            raise ValueError("expected columns seg0_tip ... segK_root")
        for row in r:
            out[row[0]] = [float(x) for x in row[1:]][::-1]
    return dict(sorted(out.items(), key=lambda kv: int(kv[0].split("_")[1])))


def _empirical(train: Sequence[List[float]], idx: int):
    c = Counter(bl[idx] for bl in train)
    return make_dist([(v, k / len(train)) for v, k in c.items()])


def turbine_instance(train: Sequence[List[float]], lam: float, legs: int = 3):
    """Plug-in turbine: each leg gets the per-stretch empirical distributions of the training blades."""
    S = len(train[0])
    leg = [((i + 1) * lam, _empirical(train, i)) for i in range(S)]
    return spider([leg] * legs)


def turbine_values(blades: Sequence[List[float]]):
    """Full value vector of a held-out turbine: values[j][i] = severity of stretch i of blade j."""
    return [list(b) for b in blades]


def line_split(S: int):
    """Root-first indices of the left (toward tip) and right (toward root) sites, nearest first."""
    half = S // 2
    left = list(range(half, S))            # mid -> tip
    right = list(range(half - 1, -1, -1))  # mid -> root
    return left, right


def line_instance(train: Sequence[List[float]], lam: float):
    S = len(train[0])
    left, right = line_split(S)
    legL = [((k + 1) * lam, _empirical(train, i)) for k, i in enumerate(left)]
    legR = [((k + 1) * lam, _empirical(train, i)) for k, i in enumerate(right)]
    return spider([legL, legR])


def line_values(blade: List[float]):
    left, right = line_split(len(blade))
    return [[blade[i] for i in left], [blade[i] for i in right]]


def hindsight(values, lam: float) -> float:
    """Perfect information: walk straight to the single best site (or stay home)."""
    return max([0.0] + [v - (i + 1) * lam for leg in values for i, v in enumerate(leg)])


def leave_k_out(names: Sequence[str], k: int):
    for held in itertools.combinations(names, k):
        yield list(held), [b for b in names if b not in held]
