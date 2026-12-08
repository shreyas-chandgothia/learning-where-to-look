# E6: Real-data case study (Blade30)

The Blade30 pipeline and the first analysis are by Arjun Panwar. Here they are ported onto the `pandora_travel` library and re-run with it. The library reproduces his turbine numbers exactly.

## Files

| File | What it does |
|---|---|
| `extract_severity.py` | Raw Blade30 annotations → `data/blade30/severity_matrix.csv` (15 blades × 10 stretches, tip first) |
| `turbine.py` | Loads the matrix in root-first order; builds plug-in **turbine** (3-leg spider) and **line** instances; hindsight bound |
| `run_e6.py` | Leave-3-out turbine experiment (default), or leave-one-out single-blade experiment (`--layout line`) |
| `data_summary.py` | Damage-map figure, mean severity per stretch, and an independence check (correlation vs. permutation null) |

## How values are defined (our choices, not part of Blade30)

1. Images are ordered by the leading number in the file name (image 0 = tip). Each blade is cut into 10 equal stretches by normalized image position.
2. Each defect label gets a severity from 0 to 5. The table `SEV` in `extract_severity.py` maps them as follows:
   - eroded tip = 5;
   - continuous or deep erosion = 4;
   - spotty or laminate erosion, superficial trailing-edge crack, or worn/burnt lightning-protection add-on = 3;
   - coating/LEP-only erosion = 2;
   - contamination = 1;
   - everything else = 0.
3. A stretch's value is the largest severity of any label in its images.
4. Travel cost: λ per stretch (10% of blade). Utility = worst severity found − λ × stretches walked.

## Layouts

- **Turbine** (main): the hub is the base, and each blade of a held-out triple is a leg (Theorem 3). Distributions are learned on the other 12 blades (plug-in, Theorem 5). All 455 triples of the 15 blades are used.
- **Line** (negative control): one blade, with the base at mid-span. Damage concentrates at the tip, so every reasonable method sweeps toward the tip and they tie. This is why the main experiment uses the turbine.

## Results (`run_e6.py`, verified 28 Nov 2026)

Turbine, mean held-out utility ± standard error over 455 turbines:

| λ | our DP (walk-back) | ignore walk-back | one blade only | perfect hindsight |
|---|---|---|---|---|
| 0.05 | 2.33 ± 0.08 | 2.37 ± 0.08 | 2.06 ± 0.07 | 3.27 ± 0.05 |
| 0.10 | 1.63 ± 0.08 | 1.24 ± 0.11 | 1.61 ± 0.08 | 2.83 ± 0.05 |
| 0.15 | 1.08 ± 0.08 | 0.15 ± 0.14 | 1.08 ± 0.08 | 2.40 ± 0.05 |
| 0.20 | 0.14 ± 0.06 | −0.34 ± 0.11 | 0.14 ± 0.06 | 2.00 ± 0.04 |

How to read this honestly:

- Ignoring walk-back is much worse once travel matters (λ ≥ 0.10).
- At λ = 0.05 it is slightly *higher* than our DP. The difference is within one standard error. It is possible because the plug-in model is estimated from only 12 blades and the stretches are not independent.
- Our DP ties "one blade only" for λ ≥ 0.10, so we do not claim it beats staying on one blade.

The line layout reproduces Arjun's single-blade results for the DP, ignore-walk-back, tip-only and root-only sweeps, and hindsight. Two baselines differ because they are implemented differently:

- **Weitzman:** our version re-checks its stopping rule at every site it passes, instead of only at its target.
- **Best one-sided:** we pick the side by its plug-in value, not by training replay.

## Caveats (state these in the paper)

- Only 15 blades (Blade30 blades 1–15). Blades 16–30 are not used yet.
- Turbines are combinations of three blades, not real same-turbine triples.
- The severity scale and the 10-stretch discretization are ours.
- **Independence holds only roughly.** Over the 8 non-constant stretches, the mean |correlation| is 0.36, against 0.22 expected under independence (95th percentile 0.27, permutation p ≈ 0.001; see `data_summary.py`).

## Data

Download Blade30 from https://github.com/cong-yang/Blade30, then run `extract_severity.py`, which writes `data/blade30/severity_matrix.csv`. The dataset page states no license, so neither the raw files nor the derived matrix are committed to this repository.

Citation: C. Yang, X. Liu, H. Zhou, Y. Ke, J. See, *Towards accurate image stitching for drone-based wind turbine blade inspection*, Renewable Energy 203 (2023) 267–279.
