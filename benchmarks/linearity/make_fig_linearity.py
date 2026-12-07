#!/usr/bin/env python3
"""Fig. 7 (paper_v4, \\label{fig:linearity}): per-block linearity delta(x).

Three panels of median per-block delta(x) curves for the recommended
late-fusion configuration (``pca15_nmf30``, spatially ordered):

  (a) E9' strain      -- hydrostatic vs. uniaxial vs. shear modes
  (b) E10' displacement
  (c) E11ext single-element chemistry

The random-null representation's delta_total is overlaid in each panel
(theory value ~sqrt(3/4) = 0.866 at x = 0.5).  Blocks that are exactly
zero for a path family (hydrostatic strain: every block; chemistry
paths: everything except ``chem``) are drawn clipped to the floor of
the log axis, which is annotated accordingly.

Raw per-path result CSVs live outside the repo:
  xtaldist_development/xtaldist_experiments/E_linearity/task_*/results/

Output: ../elemental_embeddings_benchmarking/figures/fig_linearity.{pdf,png}

Usage:
    python make_fig_linearity.py [--src DIR] [--out DIR]
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

_HERE = Path(__file__).resolve().parent
_DEFAULT_SRC = (
    Path(os.environ.get("XTALDIST_EXPERIMENTS",
                        _HERE.parent.parent.parent / "xtaldist_experiments"))
    / "E_linearity"
)
_DEFAULT_OUT = (
    _HERE.parent
    / "elemental_embeddings_benchmarking"
    / "figures"
)

FLOOR = 1e-4  # log-axis floor; exact zeros are clipped here

# (column, label, colour)
BLOCKS = [
    ("delta_chem", r"chemical AMD$_{\mathrm{chem}}$", "#c0392b"),
    ("delta_geo_shape", "crystal shape", "#2471a3"),
    ("delta_lat_shape", "lattice shape", "#229954"),
    ("delta_lc_geo", r"crystal scale $s$", "#7d3c98"),
    ("delta_lc_lat", r"lattice scale $a_{lat}$", "#b7950b"),
    ("delta_composition", "composition", "#5d6d7e"),
]
TOTAL = ("delta_total", r"$\delta_{\mathrm{total}}$", "black")
NULL_LABEL = "random null"


def load_results(src: Path, task: str, rep: str) -> pd.DataFrame:
    return pd.read_csv(src / f"task_{task}" / "results" / f"{task}_results_{rep}.csv")


def medians(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    return df.groupby("x")[cols].median()


def plot_blocks(ax, pivot: pd.DataFrame, ls: str = "-", lw: float = 1.6,
                label_suffix: str = "", label_blocks: bool = True) -> None:
    col, lab, color = TOTAL
    y = np.clip(pivot[col].to_numpy(), FLOOR, None)
    ax.plot(pivot.index, y, ls=ls, color=color, lw=2.6, marker="o", ms=3,
            zorder=2,
            label=(lab + label_suffix) if label_blocks else None)
    for col, lab, color in BLOCKS:
        if col not in pivot:
            continue
        y = np.clip(pivot[col].to_numpy(), FLOOR, None)
        ax.plot(pivot.index, y, ls=ls, color=color, lw=lw, marker="o",
                ms=3, zorder=3,
                label=(lab + label_suffix) if label_blocks else None)


def plot_null(ax, src: Path, task: str) -> None:
    null = load_results(src, task, "random")
    piv = medians(null, ["delta_total"])
    ax.plot(piv.index, piv["delta_total"], ls=":", color="0.35", lw=2.0,
            label=NULL_LABEL)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, default=_DEFAULT_SRC,
                    help="E_linearity experiment directory")
    ap.add_argument("--out", type=Path, default=_DEFAULT_OUT,
                    help="figures output directory")
    ap.add_argument("--v6", action="store_true",
                    help="print-sized main-text variant with large fonts")
    args = ap.parse_args()

    if args.v6:
        plt.rcParams.update({
            "figure.dpi": 300, "font.family": "serif", "font.size": 11,
            "axes.titlesize": 12, "axes.labelsize": 11,
            "xtick.labelsize": 10, "ytick.labelsize": 10,
            "legend.fontsize": 9.5, "lines.linewidth": 1.8,
        })
        fig, axes = plt.subplots(1, 3, figsize=(7.8, 3.3), sharey=True)
        ann_fs = 9.0
    else:
        plt.rcParams.update({
            "figure.dpi": 300, "font.family": "serif", "font.size": 10.5,
            "axes.titlesize": 11, "axes.labelsize": 10.5,
            "xtick.labelsize": 9.5, "ytick.labelsize": 9.5,
            "legend.fontsize": 8.5, "lines.linewidth": 1.6,
        })
        fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.4), sharey=True)
        ann_fs = 8.5

    # ---- panel (a): E9 strain, three modes ------------------------------
    ax = axes[0]
    df = load_results(args.src, "e9_strain", "pca15_nmf30")
    piv_u = medians(df[df["mode"] == "uniaxial"], [c for c, _, _ in BLOCKS] + ["delta_total"])
    piv_s = medians(df[df["mode"] == "shear"], [c for c, _, _ in BLOCKS] + ["delta_total"])
    plot_blocks(ax, piv_u, ls="-", label_suffix="")
    plot_blocks(ax, piv_s, ls="--", label_blocks=False)
    plot_null(ax, args.src, "e9_strain")
    ax.axhline(FLOOR, color="0.7", lw=0.8)
    if args.v6:
        ax.annotate("hydrostatic: all blocks $\\delta=0$",
                    xy=(0.05, 2.9e-4), fontsize=ann_fs, color="0.25",
                    bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.8))
    else:
        ax.annotate("hydrostatic: all blocks, $\\delta=0$ (machine zero)",
                    xy=(0.30, 2.6e-4), fontsize=ann_fs, color="0.25")
    if args.v6:
        ax.annotate("solid = uniaxial\ndashed = shear",
                    xy=(0.5, 0.82), xycoords="axes fraction",
                    fontsize=ann_fs, color="0.25", ha="center", va="center",
                    linespacing=1.4,
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.8))
    else:
        ax.annotate("solid = uniaxial, dashed = shear",
                    xy=(0.42, 0.62), xycoords="axes fraction",
                    fontsize=ann_fs, color="0.25", ha="center")
    ax.set_title("(a) strain")
    ax.set_xlabel("path coordinate $x$")
    ax.set_ylabel(r"median $\delta(x)$")
    ax.set_yscale("log")

    # ---- panel (b): E10 displacement -------------------------------------
    ax = axes[1]
    df = load_results(args.src, "e10_displacement", "pca15_nmf30")
    piv = medians(df, [c for c, _, _ in BLOCKS] + ["delta_total"])
    plot_blocks(ax, piv, label_blocks=False)
    plot_null(ax, args.src, "e10_displacement")
    ax.axhline(FLOOR, color="0.7", lw=0.8)
    ax.set_title("(b) displacement")
    ax.set_xlabel("path coordinate $x$")

    # ---- panel (c): E11 chemistry, single element ------------------------
    ax = axes[2]
    df = load_results(args.src, "e11ext_chemistry", "pca15_nmf30")
    piv = medians(df, [c for c, _, _ in BLOCKS] + ["delta_total"])
    plot_blocks(ax, piv, label_blocks=False)
    plot_null(ax, args.src, "e11ext_chemistry")
    ax.axhline(FLOOR, color="0.7", lw=0.8)
    if args.v6:
        ax.annotate("non-chemical blocks: $\\delta=0$",
                    xy=(0.05, 2.9e-4), fontsize=ann_fs, color="0.25",
                    bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.8))
    else:
        ax.annotate("all non-chemical blocks: $\\delta=0$",
                    xy=(0.30, 2.6e-4), fontsize=ann_fs, color="0.25")
    ax.set_title("(c) chemistry" if args.v6 else "(c) chemistry, single element (E11ext)")
    ax.set_xlabel("path coordinate $x$")

    for ax in axes:
        ax.set_xlim(0, 1)
        ax.set_ylim(6e-5, 2.5)
        ax.grid(True, which="both", alpha=0.25, lw=0.5)

    handles, labels = axes[0].get_legend_handles_labels()
    if args.v6:
        fig.legend(handles, labels, loc="lower center",
                   ncol=4, frameon=False, columnspacing=1.2,
                   handletextpad=0.5, bbox_to_anchor=(0.5, -0.02))
        fig.tight_layout(rect=(0, 0.13, 1, 1))
    else:
        fig.legend(handles, labels, loc="lower center",
                   ncol=min(len(labels), 8), frameon=False,
                   bbox_to_anchor=(0.5, -0.02))
        fig.tight_layout(rect=(0, 0.07, 1, 1))

    args.out.mkdir(parents=True, exist_ok=True)
    stem = "fig_linearity_v6" if args.v6 else "fig_linearity"
    for ext in ("pdf", "png"):
        fig.savefig(args.out / f"{stem}.{ext}",
                    bbox_inches="tight")
    print(f"wrote {args.out}/{stem}.{{pdf,png}}")


if __name__ == "__main__":
    main()
