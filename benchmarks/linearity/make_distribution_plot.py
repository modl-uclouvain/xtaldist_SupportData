#!/usr/bin/env python3
"""Regenerate fig_linearity_distribution.png from PCA-15+NMF-30 results."""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

BASE = Path(__file__).parent
OUT = Path(__file__).parent.parent.parent / "xtaldist-dev" / "Paper" / "fig_linearity_distribution.png"

def load_x05(fname):
    df = pd.read_csv(fname)
    return df[np.isclose(df["x"], 0.5)]["delta_total"].dropna().values

# E9 anisotropic (uniaxial + shear only)
e9_spatial = load_x05(BASE / "task_e9_strain/results/e9_strain_results_pca15_nmf30.csv")
e9_chemsort = load_x05(BASE / "task_e9_strain/results/e9_strain_results_pca15_nmf30_chemsort.csv")
e9_fixedcell = load_x05(BASE / "task_e9_strain/results/e9_strain_results_pca15_nmf30_chemsort_fixedcell.csv")

# Filter E9 to anisotropic modes only
df9 = pd.read_csv(BASE / "task_e9_strain/results/e9_strain_results_pca15_nmf30.csv")
df9 = df9[np.isclose(df9["x"], 0.5)]
df9 = df9[df9["mode"].isin(["uniaxial", "shear"])]
e9_spatial = df9["delta_total"].dropna().values

df9cs = pd.read_csv(BASE / "task_e9_strain/results/e9_strain_results_pca15_nmf30_chemsort.csv")
df9cs = df9cs[np.isclose(df9cs["x"], 0.5)]
df9cs = df9cs[df9cs["mode"].isin(["uniaxial", "shear"])]
e9_chemsort = df9cs["delta_total"].dropna().values

df9fc = pd.read_csv(BASE / "task_e9_strain/results/e9_strain_results_pca15_nmf30_chemsort_fixedcell.csv")
df9fc = df9fc[np.isclose(df9fc["x"], 0.5)]
df9fc = df9fc[df9fc["mode"].isin(["uniaxial", "shear"])]
e9_fixedcell = df9fc["delta_total"].dropna().values

# E10 displacement
e10_spatial = load_x05(BASE / "task_e10_displacement/results/e10_displacement_results_pca15_nmf30.csv")
e10_chemsort = load_x05(BASE / "task_e10_displacement/results/e10_displacement_results_pca15_nmf30_chemsort.csv")
e10_fixedcell = load_x05(BASE / "task_e10_displacement/results/e10_displacement_results_pca15_nmf30_chemsort_fixedcell.csv")

# E9 early fusion (filter to anisotropic modes)
df9ef = pd.read_csv(BASE / "task_e9_strain/results/e9_strain_results_early_fusion_pca15.csv")
df9ef = df9ef[np.isclose(df9ef["x"], 0.5)]
df9ef = df9ef[df9ef["mode"].isin(["uniaxial", "shear"])]
e9_early = df9ef["delta_total"].dropna().values

# E10 early fusion
e10_early = load_x05(BASE / "task_e10_displacement/results/e10_displacement_results_early_fusion_pca15.csv")

fig, axes = plt.subplots(1, 2, figsize=(18, 7), sharey=True)

colors = ["#4477AA", "#66AA33", "#EE8844", "#CC3311"]
labels = ["LF\nSpatial", "LF\nChem. sorted", "LF\nFixed-cell", "EF $R$"]

for ax, (title, data_list, n) in zip(axes, [
    (r"Strain (uniaxial + shear)", [e9_spatial, e9_chemsort, e9_fixedcell, e9_early], len(e9_spatial)),
    (r"Displacement", [e10_spatial, e10_chemsort, e10_fixedcell, e10_early], len(e10_spatial)),
]):
    positions = [0, 1, 2, 3]
    
    # Violin plots
    parts = ax.violinplot(data_list, positions=positions, showmeans=False, showmedians=False, showextrema=False)
    for i, pc in enumerate(parts["bodies"]):
        pc.set_facecolor(colors[i])
        pc.set_alpha(0.6)
        pc.set_edgecolor(colors[i])
    
    # Box plots overlaid
    bp = ax.boxplot(data_list, positions=positions, widths=0.15, patch_artist=True,
                    showfliers=True, flierprops=dict(marker=".", markersize=1, alpha=0.3))
    for i, box in enumerate(bp["boxes"]):
        box.set_facecolor(colors[i])
        box.set_alpha(0.8)
    for element in ["whiskers", "caps", "medians"]:
        for item in bp[element]:
            item.set_color("black")
            item.set_linewidth(1.2)
    
    # Annotate median and 95th percentile
    for i, data in enumerate(data_list):
        med = np.median(data)
        q95 = np.percentile(data, 95)
        ax.text(positions[i], 0.93,
                f"med={med:.4f}\nq95={q95:.4f}", ha="center", va="top", fontsize=18,
                style="italic", bbox=dict(facecolor="white", alpha=0.7, edgecolor="none", pad=1))
    
    ax.set_xticks(positions)
    ax.set_xticklabels(labels, fontsize=18)
    ax.set_title(f"{title}\n({n:,} paths)", fontsize=18)
    ax.set_ylabel(r"$\delta_{\mathrm{total}}$" if ax is axes[0] else "", fontsize=18)
    ax.tick_params(axis="y", labelsize=18)

axes[0].set_ylim(-0.02, 1.0)

fig.suptitle(r"Distribution of $\delta_{\mathrm{total}}$ at $x=0.5$",
             fontsize=20, y=1.02)
fig.tight_layout()
fig.savefig(OUT, dpi=200, bbox_inches="tight")
print(f"Saved {OUT}")
