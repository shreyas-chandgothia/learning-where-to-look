"""E6: real-data case study on Blade30 (Theorems 1, 3 and 5). See README.md in this folder.

    python experiments/e6_turbine/run_e6.py                  # turbine: leave-3-out over all triples
    python experiments/e6_turbine/run_e6.py --layout line    # single blade: leave-one-out (negative control)
    python experiments/e6_turbine/run_e6.py --quick          # few held-out sets, smoke test

Protocol: learn per-stretch value distributions on the training blades (plug-in, Theorem 5), compute
each policy on the plug-in instance, and replay it on the held-out blade(s) (exact: the labels give
every stretch's value). Walk-back is always charged when replaying.
"""
import argparse
import math
import pathlib
import sys
from multiprocessing import Pool, cpu_count

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from common import out_dir, write_csv, write_meta  # noqa: E402
import turbine as T  # noqa: E402
from pandora_travel import CostModel, WeitzmanDistancePolicy, replay, solve  # noqa: E402
from pandora_travel.baselines import best_one_sided_policy  # noqa: E402
from pandora_travel.fixed_route import RoutePolicy  # noqa: E402

DEFAULT_LAMBDAS = {"turbine": "0.05,0.10,0.15,0.20", "line": "0.10,0.25,0.50,0.75,1.00,1.50"}


def evaluate_turbine(args):
    held, train, lam = args
    inst = T.turbine_instance(train, lam)
    vals = T.turbine_values(held)
    return {
        "our DP (walk-back)": replay(inst, solve(inst).action, vals),
        "ignore walk-back": replay(inst, solve(inst, CostModel(walk_back=False)).action, vals),
        "one blade only": replay(inst, best_one_sided_policy(inst), vals),
        "perfect hindsight": T.hindsight(vals, lam),
    }


def evaluate_line(args):
    held, train, lam = args
    inst = T.line_instance(train, lam)
    vals = T.line_values(held[0])
    return {
        "our DP (walk-back)": replay(inst, solve(inst).action, vals),
        "ignore walk-back": replay(inst, solve(inst, CostModel(walk_back=False)).action, vals),
        "Weitzman (cost = distance)": replay(inst, WeitzmanDistancePolicy(inst), vals),
        "best one-sided": replay(inst, best_one_sided_policy(inst), vals),
        "tip-only sweep": replay(inst, RoutePolicy(inst, tuple([0] * len(inst.legs[0]))), vals),
        "root-only sweep": replay(inst, RoutePolicy(inst, tuple([1] * len(inst.legs[1]))), vals),
        "perfect hindsight": T.hindsight(vals, lam),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--layout", choices=["turbine", "line"], default="turbine")
    p.add_argument("--lambdas", default=None)
    p.add_argument("--quick", action="store_true")
    p.add_argument("--workers", type=int, default=max(1, cpu_count() - 1))
    args = p.parse_args()

    blades = T.load_blades()
    names = list(blades)
    k = 3 if args.layout == "turbine" else 1
    splits = list(T.leave_k_out(names, k))
    if args.quick:
        splits = splits[:12]
    lams = [float(x) for x in (args.lambdas or DEFAULT_LAMBDAS[args.layout]).split(",")]
    fn = evaluate_turbine if args.layout == "turbine" else evaluate_line

    rows, summary = [], {}
    with Pool(args.workers) as pool:
        for lam in lams:
            jobs = [([blades[b] for b in held], [blades[b] for b in train], lam) for held, train in splits]
            res = pool.map(fn, jobs)
            for (held, _), r in zip(splits, res):
                for name, u in r.items():
                    rows.append((lam, "|".join(held), name, u))
            summary[lam] = {name: (float(np.mean([r[name] for r in res])),
                                   float(np.std([r[name] for r in res]) / math.sqrt(len(res)))) for name in res[0]}
            print(f"lambda = {lam:.2f}  ({len(res)} held-out sets)")
            for name, (m, se) in summary[lam].items():
                print(f"   {name:28s} {m:7.3f} +- {se:.3f}")

    d = out_dir(f"e6_{args.layout}")
    write_csv(d / f"e6_{args.layout}.csv", rows, ["lambda", "held_out", "policy", "utility"])
    write_meta(d / "meta.json", layout=args.layout, blades=len(names), held_out_sets=len(splits),
               lambdas=lams, summary={str(l): s for l, s in summary.items()})

    if args.layout == "turbine":
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6.5, 4))
        for name, lab, c, m in [("our DP (walk-back)", "our DP (walk-back aware)", "#1f4e9c", "o"),
                                ("ignore walk-back", "same data, ignores walk-back", "#d7301f", "s"),
                                ("one blade only", "one blade only", "#888888", "^")]:
            ax.errorbar(lams, [summary[l][name][0] for l in lams], yerr=[summary[l][name][1] for l in lams],
                        label=lab, color=c, marker=m, capsize=3, lw=2)
        ax.axhline(0, color="k", lw=0.8, ls=":")
        ax.set_xlabel("travel cost lambda per 10% of blade")
        ax.set_ylabel("held-out utility")
        ax.set_title(f"Turbine = 3-leg spider from real blades ({len(splits)} held-out turbines)", fontsize=10)
        ax.legend(frameon=False, fontsize=9)
        fig.tight_layout()
        fig.savefig(d / "e6_turbine_results.png", dpi=200)


if __name__ == "__main__":
    main()
