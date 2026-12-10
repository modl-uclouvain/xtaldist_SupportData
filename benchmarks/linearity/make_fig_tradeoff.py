#!/usr/bin/env python3
"""Locality-linearity trade-off scatter (main-text figure).

x: mean normalised MAE of k-NN property regression on JARVIS-DFT (k=10,
29 properties) -- property locality, lower is better.
y: worst-case median deviation delta at the path midpoint x=0.5 over the
three path families (uniaxial strain, displacement, single-element
substitution) -- linearity, lower is better.

Data sources:
  locality : collaborator/jarvis_evaluation/results/normalized_mae_summary.csv
  linearity: xtaldist_experiments/E_linearity (registered statistic of
             benchmarks/linearity/summarise_by_file.py)

Only representations measured on BOTH benchmarks appear.  The compressed
SOAP variants are excluded: their substitution linearity is not meaningful
(the mu1nu1/mu2 contractions are population-linear by construction and the
discretised-path median is corrupted by arrangement artefacts; see the SI
linearity methods note).  ORB, geometric AMD, ROOST (linearity only) and
GNN Chamfer, MatterVial, composition-only, XRD, lattice-only (locality
only) were measured on one benchmark and cannot be placed.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SRC = Path("/path/to/xtaldist_workspace/xtaldist_development/xtaldist_experiments/E_linearity")
LOC_CSV = ROOT / "collaborator/jarvis_evaluation/results/normalized_mae_summary.csv"
OUT = ROOT / "figures/fig_locality_linearity"

plt.rcParams.update({
    "font.size": 8.5, "axes.titlesize": 8.5, "axes.labelsize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 7.5,
    "font.family": "sans-serif", "svg.fonttype": "none",
})


def med5(task_dir: str, stem: str) -> float | None:
    fs = sorted((SRC / task_dir / "results").glob(f"*_results_{stem}.csv"))
    if not fs:
        return None
    df = pd.read_csv(fs[0])
    if "scope" in df.columns:
        df = df[df["scope"] == "single_element"]
    col = ("delta_total" if "delta_total" in df.columns
           else [c for c in df.columns if c.startswith("delta_")][0])
    mid = df[df["x"] == 0.5]
    if "mode" in mid.columns and "uniaxial" in set(mid["mode"]):
        mid = mid[mid["mode"] == "uniaxial"]
    return float(mid[col].median())


def worst_family(stem: str) -> float:
    vals = [med5(t, stem) for t in
            ("task_e9_strain", "task_e10_displacement", "task_e11ext_chemistry")]
    return max(v for v in vals if v is not None)


def main() -> None:
    loc = (pd.read_csv(LOC_CSV).set_index("metric")["mean_norm_mae"])

    # label, linearity stem, locality metric key, class
    roster = [
        ("$R$ (early fusion)", "early_fusion_pca15",
         "xtaldist_global_early_fusion_w0.10_linf", "r"),
        ("matrix fingerprint", "matrix_fingerprint_pca15",
         "xtaldist_global_pca15_matrix_fingerprint_w1.00", "aamd"),
        ("late fusion", "pca15_nmf30",
         "xtaldist_hull_late_fusion_w0.25_linf_none", "aamd"),
        ("Coulomb spectrum", "coulomb_matrix_sorted", "coulomb_sorted", "classical"),
        ("Coulomb matrix", "coulomb_matrix", "coulomb_eigen", "classical"),
    ]
    colors = {"r": "#D55E00", "aamd": "#0072B2", "classical": "#7F7F7F"}
    marks = {"r": "*", "aamd": "o", "classical": "s"}

    fig, ax = plt.subplots(figsize=(3.6, 3.1))
    offsets = {
        "$R$ (early fusion)": (8, -2, "left"),
        "matrix fingerprint": (7, -1, "left"),
        "late fusion": (7, -3, "left"),
        "Coulomb spectrum": (-8, -2, "right"),
        "Coulomb matrix": (-8, -2, "right"),
    }
    for label, stem, key, cls in roster:
        x = float(loc[key])
        y = worst_family(stem)
        ax.scatter([x], [y], marker=marks[cls], s=90 if cls == "r" else 42,
                   color=colors[cls], zorder=5 if cls == "r" else 4,
                   edgecolors="white", linewidths=0.6)
        dx, dy, ha = offsets[label]
        ax.annotate(label, (x, y), textcoords="offset points",
                    xytext=(dx, dy), ha=ha, fontsize=7.5,
                    color=colors[cls] if cls == "r" else "0.25")

    ax.set_xlabel("mean normalised MAE on JARVIS-DFT")
    ax.set_ylabel(r"worst-case median deviation $\delta$" + "\n(linearity)")
    ax.set_xlim(0.43, 0.62)
    ax.set_ylim(-0.03, 0.54)
    # guide arrows in the empty lower-left region
    ax.annotate("", xy=(0.452, 0.155), xytext=(0.478, 0.155),
                arrowprops=dict(arrowstyle="->", color="0.4", lw=1.0))
    ax.annotate("better locality", xy=(0.465, 0.175), ha="center",
                fontsize=7.5, color="0.4")
    ax.annotate("", xy=(0.448, 0.02), xytext=(0.448, 0.10),
                arrowprops=dict(arrowstyle="->", color="0.4", lw=1.0))
    ax.annotate("more linear", xy=(0.4435, 0.06), fontsize=7.5, color="0.4",
                rotation=90, va="center", ha="center")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    for ext in ("pdf", "png", "svg"):
        fig.savefig(OUT.with_suffix(f".{ext}"), dpi=300)
    print(f"wrote {OUT}")
    for label, stem, key, cls in roster:
        print(f"{label:22s} nMAE={float(loc[key]):.3f} worst-delta={worst_family(stem):.4f}")


if __name__ == "__main__":
    main()
