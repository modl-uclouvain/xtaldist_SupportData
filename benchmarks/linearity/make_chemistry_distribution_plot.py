#!/usr/bin/env python3
"""Generate fig_linearity_chemistry_distribution.png for the supplementary.

Shows delta_chem and delta_total distributions at x=0.5 for E11ext
single-element chemistry paths, comparing:
  - Late fusion: spatial, chemsort, fixed-cell
  - Early fusion R
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

BASE = Path(__file__).parent
OUT = Path(__file__).parent.parent.parent / "xtaldist-dev" / "Paper" / "fig_linearity_chemistry_distribution.png"

def load_x05(fname, scope="single_element"):
    df = pd.read_csv(fname)
    return df[np.isclose(df["x"], 0.5) & (df["scope"] == scope)]

# Late fusion configurations
df_spatial = load_x05(BASE / "task_e11ext_chemistry/results/e11ext_chemistry_results_pca15_nmf30.csv")
df_chemsort = load_x05(BASE / "task_e11ext_chemistry/results/e11ext_chemistry_results_pca15_nmf30_chemsort.csv")
df_fixedcell = load_x05(BASE / "task_e11ext_chemistry/results/e11ext_chemistry_results_pca15_nmf30_csfc.csv")

# Early fusion
df_early = load_x05(BASE / "task_e11ext_chemistry/results/e11ext_chemistry_results_early_fusion_pca15.csv")

# For late fusion: plot delta_chem and delta_total
# For early fusion: plot delta_geo_shape and delta_total
fig, axes = plt.subplots(1, 2, figsize=(16, 7), sharey=True)

colors = ["#4477AA", "#66AA33", "#EE8844", "#CC3311"]
labels = ["LF\nSpatial", "LF\nChem. sorted", "LF\nFixed-cell", "EF $R$"]

# --- Left panel: per-block delta (delta_chem for LF, delta_geo_shape for EF) ---
ax = axes[0]
data_blocks = [
    df_spatial["delta_chem"].dropna().values,
    df_chemsort["delta_chem"].dropna().values,
    df_fixedcell["delta_chem"].dropna().values,
    df_early["delta_geo_shape"].dropna().values,
]
positions = [0, 1, 2, 3]

parts = ax.violinplot(data_blocks, positions=positions, showmeans=False, showmedians=False, showextrema=False)
for i, pc in enumerate(parts["bodies"]):
    pc.set_facecolor(colors[i])
    pc.set_alpha(0.6)
    pc.set_edgecolor(colors[i])

bp = ax.boxplot(data_blocks, positions=positions, widths=0.15, patch_artist=True,
                showfliers=True, flierprops=dict(marker=".", markersize=1, alpha=0.3))
for i, box in enumerate(bp["boxes"]):
    box.set_facecolor(colors[i])
    box.set_alpha(0.8)
for element in ["whiskers", "caps", "medians"]:
    for item in bp[element]:
        item.set_color("black")
        item.set_linewidth(1.2)

for i, data in enumerate(data_blocks):
    med = np.median(data)
    q95 = np.percentile(data, 95)
    pct_half = np.mean(data > 0.49) * 100
    ax.text(positions[i], 0.93,
            f"med={med:.3f}\nq95={q95:.3f}\n>{0.5:.0f}: {pct_half:.0f}%",
            ha="center", va="top", fontsize=16,
            style="italic", bbox=dict(facecolor="white", alpha=0.7, edgecolor="none", pad=1))

ax.set_xticks(positions)
ax.set_xticklabels(labels, fontsize=18)
ax.set_title(r"Single-element chemistry: $\delta_{\mathrm{chem}}$ (LF) / $\delta_{\mathrm{geo\_shape}}$ (EF)"
             f"\n({len(df_spatial):,} paths)", fontsize=18)
ax.set_ylabel(r"$\delta$ at $x=0.5$", fontsize=18)
ax.tick_params(axis="y", labelsize=18)

# --- Right panel: delta_total ---
ax = axes[1]
data_total = [
    df_spatial["delta_total"].dropna().values,
    df_chemsort["delta_total"].dropna().values,
    df_fixedcell["delta_total"].dropna().values,
    df_early["delta_total"].dropna().values,
]

parts = ax.violinplot(data_total, positions=positions, showmeans=False, showmedians=False, showextrema=False)
for i, pc in enumerate(parts["bodies"]):
    pc.set_facecolor(colors[i])
    pc.set_alpha(0.6)
    pc.set_edgecolor(colors[i])

bp = ax.boxplot(data_total, positions=positions, widths=0.15, patch_artist=True,
                showfliers=True, flierprops=dict(marker=".", markersize=1, alpha=0.3))
for i, box in enumerate(bp["boxes"]):
    box.set_facecolor(colors[i])
    box.set_alpha(0.8)
for element in ["whiskers", "caps", "medians"]:
    for item in bp[element]:
        item.set_color("black")
        item.set_linewidth(1.2)

for i, data in enumerate(data_total):
    med = np.median(data)
    q95 = np.percentile(data, 95)
    ax.text(positions[i], 0.93,
            f"med={med:.3f}\nq95={q95:.3f}", ha="center", va="top", fontsize=16,
            style="italic", bbox=dict(facecolor="white", alpha=0.7, edgecolor="none", pad=1))

ax.set_xticks(positions)
ax.set_xticklabels(labels, fontsize=18)
ax.set_title(r"Single-element chemistry: $\delta_{\mathrm{total}}$"
             f"\n({len(df_spatial):,} paths)", fontsize=18)
ax.tick_params(axis="y", labelsize=18)

axes[0].set_ylim(-0.02, 1.0)

fig.suptitle(r"Distribution of $\delta$ at $x=0.5$ on single-element chemistry paths",
             fontsize=20, y=1.02)
fig.tight_layout()
fig.savefig(OUT, dpi=200, bbox_inches="tight")
print(f"Saved {OUT}")
