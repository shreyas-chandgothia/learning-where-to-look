# Learning Where to Look: Pandora's Box with Travel Costs

Companion code for the CS 388D (Data-Driven Algorithm Design, UT Austin, Fall 2026) project by **Shreyas Chandgothia** and **Arjun Panwar**.

A robot searches sites on a line, or on the legs of a spider such as the three blades of a turbine. Each site hides an independent random value, which the robot sees when it arrives. Inspecting is free; walking costs distance. The robot may stop at any time and keeps the best value it found:

```
utility = best value found − total distance walked
```

Switching sides means walking back across the explored part. This **walk-back** cost is what breaks Weitzman's index rule.

## What is implemented

| Module (`src/pandora_travel/`) | Result in the paper/handbook |
|---|---|
| `dp.py`: exact dynamic program over states (visited counts, end, best value); exact policy evaluation and replay | Lemma 1 (interval structure), Lemma 2 (threshold stopping), Theorem 1 (line), Theorem 3 (spiders) |
| `bruteforce.py`: brute-force optimum that does **not** assume the interval structure | check for Theorems 1 and 3 (E0) |
| `rounding.py`: round values down to a grid of step γ | Theorem 2 (loss ≤ γ) |
| `fixed_route.py`: routes, chain DP, best fixed route, one-sided optima | Theorem 4 (FR ≥ OPT/2 on lines, ≥ OPT/k on spiders) |
| `learning.py`: sampling past missions, plug-in, fixed-route learner, exact ERM (tiny n) | Theorems 5 and 6 |
| `baselines.py`: nearest-first, Weitzman with cost = distance, ignore-walk-back (order-constraint model), best one-sided | E1 |
| `examples.py`, `generators.py`: running examples and random instance families | all |

Model options (`CostModel`): `walk_back` (False = order-constraint model of Boodaghians et al.), `return_home`, `opening_costs`.

## Quick start

```bash
pip install -r requirements.txt
python tests/run_tests.py            # or: pytest tests
```

```python
from pandora_travel import running_example, solve
from pandora_travel.dp import start

ex = running_example()               # A at -1: 8 w.p. 1/4, else 0;  B at +1: 4 for sure
sol = solve(ex)
print(sol.value)                     # 3.0  (go to B and stop)
print(sol.action(*start(ex), 0.0))   # 1    (leg 1 = right)
```

## Experiments

Each script writes CSV, PNG and `meta.json` files to `results/<name>/`. Use `--quick` for a smoke test.

| Script | Supports | Output |
|---|---|---|
| `experiments/e0_dp_vs_bruteforce.py` | Theorems 1, 3 | DP = brute force on random lines and spiders |
| `experiments/e1_baselines.py` | motivation | value/OPT of simple rules on three families |
| `experiments/e2_structure.py` | Lemma 2, Theorem 4 | G(b) curve; FR/OPT; reversals; walk-back cost (records how sites split between the sides) |
| `experiments/e2_fr_search.py` | open problem 1 | random + local search for the worst FR/OPT (evidence, not proof) |
| `experiments/e2_spiders.py` | Theorem 4 (spiders) | FR/OPT on random 3- and 4-leg spiders |
| `experiments/e3_rounding.py` | Theorem 2 | loss vs. grid step; running time |
| `experiments/e4_spiders.py` | Theorem 3 | running time vs. n for k = 2, 3, 4 |
| `experiments/e5_learning_curves.py` | Theorems 5, 6 | true value of learned policies vs. number of missions |
| `experiments/e6_turbine/run_e6.py` | Theorems 3, 5 on real data | Blade30: turbine (3 blades) leave-3-out; `--layout line` single-blade control |
| `experiments/e6_turbine/data_summary.py` | E6 caveats | damage map; independence check |

Run all of them with `make experiments`, or `make quick` for smoke tests.

**Note on the fixed-route learner.** `fixed_route_learner` picks the best route with chain-DP stopping on the *empirical distributions*. It is not exact ERM, so its guarantee comes from Theorem 5 / Guo et al. `erm_fixed_route` is exact ERM (the learner of Theorem 6), but it is exponential, so it is only usable for tiny instances.

## Repository layout

```
src/pandora_travel/    library
tests/                 unit tests: every handbook example number, learning-section numbers,
                       randomized theorem checks, Blade30 data plumbing
experiments/           E0–E6 scripts (E6 in experiments/e6_turbine/)
data/                  instructions only; Blade30-derived data is generated locally, not committed
results/               generated outputs (git-ignored)
docs/                  paper and slides (added after submission)
```

## Data

E6 uses the Blade30 dataset (https://github.com/cong-yang/Blade30). No Blade30 files or derived data are included, because the dataset states no license. To reproduce E6:

1. Download blades 1–15 with their annotations.
2. Run `python experiments/e6_turbine/extract_severity.py PATH/TO/Blade30`. This writes `data/blade30/severity_matrix.csv`.
3. Run the E6 scripts.

Tests that need this file are skipped when it is missing. See `experiments/e6_turbine/README.md` for the results and caveats.

## Credits

The Blade30 pipeline (severity extraction, turbine and single-blade protocols, damage map) and the FR/OPT search are by Arjun Panwar, ported onto this library.

## License

MIT (see `LICENSE`). Third-party data keeps its own license.
