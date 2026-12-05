#!/usr/bin/env python3
"""E3 paper figures: UMAP panels + cohort histogram.

Regenerates publication-quality versions of the two main-text UMAP
panels (``fig_e3_umap_a0`` / ``fig_e3_umap_lc``) from the cached UMAP
coordinates produced by ``plot_umaps.py`` (UMAP itself is NOT re-run),
and produces the supplementary cohort-composition histogram
(``fig_e3_histogram``) from the top-15-space-group cohort metadata.

Changes vs. the plotly originals (collaborator note in paper_v4.tex):
  - titles are just the normalisation name (no "E3" prefix);
  - vector PDF output (plus PNG at 300 dpi);
  - cluster-purity / silhouette / intra-inter metrics annotated on
    each UMAP panel;
  - markers sized by identical-AMD group size (log scaling).

Usage:
    python make_paper_figures.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

_HERE = Path(__file__).resolve().parent
RESULTS = _HERE / "results"
UMAPS = RESULTS / "umaps"
COHORT = _HERE.parent / "task1_mp20_cohort"

NORM_LABEL = {"a0": r"$a_0$ normalisation", "lc": r"$L_{\mathrm{c}}$ normalisation"}

plt.rcParams.update({
    "figure.dpi": 300, "font.family": "serif", "font.size": 11,
    "axes.titlesize": 13, "axes.labelsize": 11.5,
    "xtick.labelsize": 9.5, "ytick.labelsize": 9.5,
    "legend.fontsize": 8.5,
})


def load_metrics() -> dict[str, dict[str, float]]:
    purity = pd.read_csv(RESULTS / "a6_cluster_purity.csv")
    sil = pd.read_csv(RESULTS / "a7_global_silhouette.csv")
    ratio = pd.read_csv(RESULTS / "a8_intra_inter_ratio.csv")
    out = {}
    for norm, key in [("a0", "a0"), ("Lc", "lc")]:
        out[key] = {
            "purity10": float(purity.query("normalisation==@norm and k==10")["purity"].iloc[0]),
            "silhouette": float(sil.query("normalisation==@norm")["silhouette"].iloc[0]),
            "ratio": float(ratio.query("normalisation==@norm")["intra_inter_ratio"].iloc[0]),
        }
    return out


def sg_palette(sgs: list[int]) -> dict[int, tuple]:
    cmap = plt.get_cmap("tab20")
    return {sg: cmap(i % 20) for i, sg in enumerate(sgs)}


def make_umap_panel(key: str, metrics: dict) -> None:
    df = pd.read_csv(UMAPS / f"fig_e3_umap_{key}_coordinates.csv")
    df["spacegroup_number"] = df["spacegroup_number"].astype(int)
    sgs = sorted(df["spacegroup_number"].unique())
    colors = sg_palette(sgs)

    fig, ax = plt.subplots(figsize=(7.6, 6.2))
    sizes = 1.5 + 2.5 * np.log10(df["umap_group_size"].to_numpy())
    for sg in sgs:
        sub = df[df["spacegroup_number"] == sg]
        ax.scatter(sub["UMAP-1"], sub["UMAP-2"],
                   s=sizes[sub.index.to_numpy()], color=colors[sg],
                   alpha=0.55, linewidths=0, rasterized=True,
                   label=str(sg))
    ax.set_xlabel("UMAP-1")
    ax.set_ylabel("UMAP-2")
    ax.set_title(NORM_LABEL[key])

    txt = (f"cluster purity ($k{{=}}10$) = {metrics['purity10']:.3f}\n"
           f"silhouette = {metrics['silhouette']:.3f}\n"
           f"intra/inter = {metrics['ratio']:.3f}")
    ax.text(0.02, 0.98, txt, transform=ax.transAxes, va="top", ha="left",
            fontsize=9.5,
            bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="0.6", alpha=0.9))

    ax.legend(title="Space group", ncol=3, loc="lower right",
              markerscale=3.0, frameon=True, framealpha=0.9,
              borderpad=0.4, labelspacing=0.35, columnspacing=0.8,
              handletextpad=0.1)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(UMAPS / f"fig_e3_umap_{key}.{ext}", dpi=300,
                    bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {UMAPS}/fig_e3_umap_{key}.{{pdf,png}}")


def make_histogram() -> None:
    md = pd.read_csv(COHORT / "mp20_metadata_top15_sg.csv")
    counts = (md["spacegroup_number"].astype(int)
              .value_counts().sort_values(ascending=False))

    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    x = np.arange(len(counts))
    ax.bar(x, counts.to_numpy(), color="#2471a3", edgecolor="black",
           linewidth=0.4)
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels([str(sg) for sg in counts.index], rotation=45,
                       ha="right")
    ax.set_xlabel("space group number (sorted by count)")
    ax.set_ylabel("structures in cohort")
    ax.set_title(f"MP-20 top-15 space-group cohort "
                 f"({counts.sum():,} structures)")
    ax.grid(axis="y", which="both", alpha=0.3, lw=0.5)
    ax.set_axisbelow(True)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(RESULTS / f"fig_e3_histogram.{ext}", dpi=300,
                    bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {RESULTS}/fig_e3_histogram.{{pdf,png}}")


def main() -> None:
    metrics = load_metrics()
    for key in ("a0", "lc"):
        make_umap_panel(key, metrics[key])
    make_histogram()


if __name__ == "__main__":
    main()
