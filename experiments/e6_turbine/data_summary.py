"""Describe the Blade30 severity data used in E6: damage map figure, mean severity per stretch,
and a check of the independence assumption (correlation between stretches vs. a permutation null).

    python experiments/e6_turbine/data_summary.py
"""
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from common import out_dir, write_meta  # noqa: E402
import turbine as T  # noqa: E402

blades = T.load_blades()
names = list(blades)
M = np.array([blades[b] for b in names])          # rows = blades, columns = stretches, root first
S = M.shape[1]
d = out_dir("e6_data")

# damage map (root on the left, tip on the right)
cmap = ListedColormap(["#f2f2f2", "#c6dbef", "#fdd49e", "#fc8d59", "#d7301f", "#7f0000"])
fig, ax = plt.subplots(figsize=(9, 5.2))
im = ax.imshow(M, cmap=cmap, vmin=-0.5, vmax=5.5, aspect="auto")
ax.set_yticks(range(len(names)), [n.replace("_", " ") for n in names], fontsize=9)
ax.set_xticks(range(S), [f"{100 * i // S}-{100 * (i + 1) // S}%" for i in range(S)], rotation=40, fontsize=8)
ax.set_xlabel("position along blade: root -> tip")
ax.set_title(f"Damage severity on {len(names)} Blade30 blades (our 0-5 scale)", fontsize=11)
cb = fig.colorbar(im, ticks=range(6))
cb.ax.set_yticklabels(["none", "contamination", "light erosion", "laminate erosion / crack / LPS burn",
                       "deep erosion", "eroded tip"], fontsize=8)
fig.tight_layout()
fig.savefig(d / "e6_damage_map.png", dpi=200)

# independence check: mean |correlation| between non-constant stretches vs. permutation null
keep = [j for j in range(S) if M[:, j].std() > 0]
iu = np.triu_indices(len(keep), 1)
obs = np.abs(np.corrcoef(M[:, keep].T)[iu]).mean()
rng = np.random.default_rng(0)
null = np.array([np.abs(np.corrcoef(np.column_stack([rng.permutation(M[:, j]) for j in keep]).T)[iu]).mean()
                 for _ in range(2000)])
p_value = float((null >= obs).mean())

mean_by_stretch = M.mean(0).round(2).tolist()
print("mean severity by stretch (root ... tip):", mean_by_stretch)
print(f"independence check over {len(keep)} non-constant stretches: mean |corr| = {obs:.2f}; "
      f"independent stretches would give {null.mean():.2f} (95th percentile {np.percentile(null, 95):.2f}); "
      f"permutation p-value = {p_value:.3f}")
write_meta(d / "meta.json", blades=len(names), mean_by_stretch_root_first=mean_by_stretch,
           nonconstant_stretches=len(keep), mean_abs_corr=float(obs), null_mean=float(null.mean()),
           null_p95=float(np.percentile(null, 95)), permutation_p_value=p_value)
