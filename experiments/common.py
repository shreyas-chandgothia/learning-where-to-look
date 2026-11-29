"""Shared helpers for the experiment scripts."""
from __future__ import annotations

import argparse
import csv
import json
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)


def parser(description: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--quick", action="store_true", help="small run for smoke testing")
    p.add_argument("--seed", type=int, default=0)
    return p


def out_dir(name: str) -> pathlib.Path:
    d = RESULTS / name
    d.mkdir(parents=True, exist_ok=True)
    return d


def write_csv(path: pathlib.Path, rows, header):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def write_meta(path: pathlib.Path, **kw):
    kw["timestamp"] = time.strftime("%Y-%m-%d %H:%M:%S")
    path.write_text(json.dumps(kw, indent=2))


def expected_reversals(inst, policy):
    """Expected number of times a policy switches legs (after its first move)."""
    from pandora_travel.dp import _advance, start
    memo = {}

    def R(counts, e, b):
        key = (counts, e, b)
        if key in memo:
            return memo[key]
        a = policy(counts, e, b)
        if a == "stop":
            val = 0.0
        else:
            j = int(a)
            site = inst.legs[j][counts[j]]
            switch = 1.0 if (e is not None and e != j) else 0.0
            val = switch + sum(p * R(_advance(counts, j), j, max(b, v)) for v, p in site.dist)
        memo[key] = val
        return val

    c, e = start(inst)
    return R(c, e, 0.0)
