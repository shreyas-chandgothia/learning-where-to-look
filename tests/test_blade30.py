"""E6 data plumbing: orientation of the Blade30 matrix and consistency of the turbine model."""
import math
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments" / "e6_turbine"))

import unittest  # noqa: E402

import turbine as T  # noqa: E402
from pandora_travel import brute_force_value, solve  # noqa: E402


def _need_data():
    if not T.DATA.exists():
        raise unittest.SkipTest("data/blade30/severity_matrix.csv not present (build it with extract_severity.py)")


def test_matrix_orientation():
    _need_data()
    blades = T.load_blades()
    assert len(blades) == 15 and all(len(v) == 10 for v in blades.values())
    # Blade_3 in the tip-first file: 5,2,2,2,2,0,0,0,0,1  ->  root-first: 1,0,0,0,0,2,2,2,2,5
    assert blades["Blade_3"] == [1, 0, 0, 0, 0, 2, 2, 2, 2, 5]
    left, right = T.line_split(10)
    assert left == [5, 6, 7, 8, 9] and right == [4, 3, 2, 1, 0]


def test_small_turbine_dp_matches_brute_force():
    _need_data()
    blades = T.load_blades()
    train = [v[-3:] for v in list(blades.values())[3:]]   # last 3 stretches (toward the tip)
    for lam in (0.05, 0.2, 0.5):
        inst = T.turbine_instance(train, lam)
        assert math.isclose(solve(inst).value, brute_force_value(inst), abs_tol=1e-9)


def test_hindsight():
    vals = [[0, 0, 3], [0, 4, 0], [0, 0, 0]]
    assert math.isclose(T.hindsight(vals, 0.5), max(3 - 1.5, 4 - 1.0))
    assert T.hindsight([[0, 0], [0, 0]], 0.1) == 0.0
