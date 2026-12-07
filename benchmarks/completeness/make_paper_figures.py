#!/usr/bin/env python3
"""
E5 Completeness: publication-quality figures for the XTALDIST paper.

Generates the small number of clean, paper-ready PDF panels referenced
directly from paper_v2.tex / supplementary_v2.tex, as opposed to the
exploratory/diagnostic PNGs produced by plot_results.py.

Outputs are written into the figures directory already used by
`../figures/` from Paper/ (a symlink to
xtaldist-dev/benchmarks/elemental_embeddings_benchmarking/figures), using
an `e5_*` filename prefix so they don't collide with the existing
`phaseN_*` figures from the elemental-embeddings pipeline.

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
TASK3_RESULTS = _HERE / "task3_composition_injectivity" / "results"
TASK4_RESULTS = _HERE / "task4_vacancy_retrieval" / "results"

# xtaldist-dev/figures -> xtaldist-dev/benchmarks/elemental_embeddings_benchmarking/figures
# _HERE = .../xtaldist_development/xtaldist_experiments/E5_completeness
# _HERE.parent.parent = .../xtaldist_development  (where xtaldist-dev/ lives)
FIGURES_DIR = (
    _HERE.parent.parent
    / "xtaldist-dev" / "benchmarks" / "elemental_embeddings_benchmarking" / "figures"
)

plt.rcParams.update({
    "figure.dpi": 300,
    "font.family": "serif",
    "font.size": 12,
    "axes.titlesize": 13,
    "axes.labelsize": 12,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "lines.linewidth": 2,
    "lines.markersize": 6,
    "axes.grid": True,
    "grid.alpha": 0.25,
})

EMB_LABEL = {"substitution": "Substitution (98D)", "mattervial": "MatterVial (832D)"}
METHOD_LABEL = {
    "pca": "PCA (default)",
    "jl": "JL",
    "jl_sparse": "JL-sparse",
    "nmf": "NMF",
    "coherence": "Coherence-opt.",
    "full": "Full-D",
}
METHOD_COLORS = {
    "pca": "#2196F3",
    "jl": "#4CAF50",
    "jl_sparse": "#8BC34A",
    "nmf": "#FF9800",
    "coherence": "#00BCD4",
    "full": "#9C27B0",
}
PCA_DEFAULT_DIM = 15
NMF_DEFAULT_DIM = 30


def _save(fig, name: str):
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    stem = name.rsplit(".", 1)[0]
    for ext in (".pdf", ".svg"):
        out = FIGURES_DIR / (stem + ext)
        fig.savefig(out, bbox_inches="tight")
        print(f"  saved {out}")
    plt.close(fig)


# ──────────────────────────────────────────────────────────
# Main-text figure: composition injectivity + vacancy recovery (2 panels)
# ──────────────────────────────────────────────────────────

def make_main_composition_figure():
    df3 = pd.read_csv(TASK3_RESULTS / "task3c_compression_sweep.csv")
    df3["dim_num"] = pd.to_numeric(df3["dim"], errors="coerce")

    fig, ax = plt.subplots(1, 1, figsize=(9, 5.5))

    # Exact recovery vs. compression dim, real formulas,
    # PCA (default) vs. NMF, faceted by embedding.
    for emb in ["substitution", "mattervial"]:
        for method, ls in [("pca", "-"), ("nmf", "--")]:
            sub = df3[
                (df3["embedding"] == emb)
                & (df3["method"] == method)
                & (df3["formula_source"] == "real")
            ].sort_values("dim_num")
            if sub.empty:
                continue
            ax.plot(
                sub["dim_num"], sub["exact_recovery_rate"],
                linestyle=ls, marker="o",
                color=METHOD_COLORS[method],
                alpha=0.9 if emb == "mattervial" else 0.55,
                label=f"{EMB_LABEL[emb]}, {METHOD_LABEL[method]}",
            )
    ax.axvline(PCA_DEFAULT_DIM, color="gray", linestyle=":", alpha=0.7)
    ax.text(PCA_DEFAULT_DIM + 0.8, 0.15, "PCA-15\n($R$)", fontsize=9, color="gray")
    ax.axvline(NMF_DEFAULT_DIM, color="gray", linestyle=":", alpha=0.7)
    ax.text(NMF_DEFAULT_DIM + 0.8, 0.15, "NMF-30\n($R^{\\mathrm{ext}}$)", fontsize=9, color="gray")
    ax.set_xlabel("Compression dimension")
    ax.set_ylabel("Exact recovery rate")
    ax.set_ylim(-0.03, 1.05)
    ax.set_xlim(3, 52)
    ax.set_title("Composition-vector recovery\n(real Alexandria formulas)")
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), fontsize=8.5,
              framealpha=0.9, borderaxespad=0.)

    fig.tight_layout()
    _save(fig, "e5_task3_task4_composition_injectivity.pdf")


# ──────────────────────────────────────────────────────────
# Supplementary figure 1: full compression-method grid (Task 3c)
# ──────────────────────────────────────────────────────────

def make_supp_compression_grid():
    df3 = pd.read_csv(TASK3_RESULTS / "task3c_compression_sweep.csv")
    df3["dim_num"] = pd.to_numeric(df3["dim"], errors="coerce")

    fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharey=True)
    for col, source in enumerate(["synthetic", "real"]):
        for row, emb in enumerate(["substitution", "mattervial"]):
            ax = axes[row, col]
            for method in ["pca", "jl", "jl_sparse", "nmf"]:
                sub = df3[
                    (df3["embedding"] == emb)
                    & (df3["method"] == method)
                    & (df3["formula_source"] == source)
                ].sort_values("dim_num")
                if sub.empty:
                    continue
                ax.plot(
                    sub["dim_num"], sub["exact_recovery_rate"],
                    marker="o", color=METHOD_COLORS[method], label=METHOD_LABEL[method],
                )
            full = df3[
                (df3["embedding"] == emb) & (df3["method"] == "full")
                & (df3["formula_source"] == source)
            ]
            if not full.empty:
                ax.axhline(full["exact_recovery_rate"].iloc[0], color=METHOD_COLORS["full"],
                           linestyle="--", alpha=0.6, label=METHOD_LABEL["full"])
            ax.set_ylim(-0.03, 1.05)
            ax.set_title(f"{EMB_LABEL[emb]} — {source}")
            if row == 1:
                ax.set_xlabel("Compression dimension")
            if col == 0:
                ax.set_ylabel("Exact recovery rate")
            if row == 0 and col == 0:
                ax.legend(fontsize=8.5, loc="lower right")
    fig.tight_layout()
    _save(fig, "e5_supp_task3c_compression_grid.pdf")


# ──────────────────────────────────────────────────────────
# Supplementary figure 2: coherence-projection per-formula-type breakdown
# ──────────────────────────────────────────────────────────

def make_supp_coherence_breakdown():
    df = pd.read_csv(TASK3_RESULTS / "task3d_coherence.csv")
    ftypes = ["binary", "ternary", "quaternary", "pentanary", "senary"]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    for ax, emb in zip(axes, ["substitution", "mattervial"]):
        x = np.arange(len(ftypes))
        width = 0.25
        for i, k in enumerate([15, 25, 50]):
            sub = df[(df["embedding"] == emb) & (df["k"] == k)]
            vals = [
                sub[sub["subset"] == ft]["exact_recovery_rate"].mean() for ft in ftypes
            ]
            ax.bar(x + (i - 1) * width, vals, width, label=f"k={k}")
        ax.set_xticks(x)
        ax.set_xticklabels([f.capitalize() for f in ftypes], rotation=20)
        ax.set_title(f"{EMB_LABEL[emb]}: coherence-optimized projection")
        if emb == "substitution":
            ax.set_ylabel("Exact recovery rate")
        ax.set_ylim(0, 1.05)
        ax.legend(fontsize=9)
    fig.tight_layout()
    _save(fig, "e5_supp_task3d_coherence_by_formula_type.pdf")


# ──────────────────────────────────────────────────────────
# Supplementary figure 3: vacancy recovery, full method x dim grid
# ──────────────────────────────────────────────────────────

def make_supp_vacancy_grid():
    df4 = pd.read_csv(TASK4_RESULTS / "task4_results.csv")

    fig, axes = plt.subplots(2, 4, figsize=(16, 7.5), sharey=True)
    for row, emb in enumerate(["substitution", "mattervial"]):
        full = df4[(df4["embedding"] == emb) & (df4["method"] == "full")].sort_values("vacancy_fraction")
        for col, dim in enumerate([15, 25, 30, 50]):
            ax = axes[row, col]
            for method in ["pca", "jl", "jl_sparse", "nmf", "coherence"]:
                sub = df4[
                    (df4["embedding"] == emb) & (df4["method"] == method) & (df4["dim"] == dim)
                ].sort_values("vacancy_fraction")
                if sub.empty:
                    continue
                ax.plot(
                    sub["vacancy_fraction"], sub["exact_recovery_rate"],
                    marker="o", color=METHOD_COLORS[method],
                    linewidth=3 if method == "pca" else 1.4,
                    label=METHOD_LABEL[method],
                )
            if not full.empty:
                ax.plot(full["vacancy_fraction"], full["exact_recovery_rate"],
                        color=METHOD_COLORS["full"], linestyle="--", label=METHOD_LABEL["full"])
            ax.set_ylim(-0.03, 1.05)
            ax.set_title(f"{EMB_LABEL[emb]}, dim={dim}")
            if row == 1:
                ax.set_xlabel("Vacancy fraction")
            if col == 0:
                ax.set_ylabel("Exact recovery rate")
            if row == 0 and col == 3:
                ax.legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    _save(fig, "e5_supp_task4_vacancy_grid.pdf")


# ──────────────────────────────────────────────────────────
# Supplementary figure 4: vacancy recovery per formula type (dim=50, full-D)
# ──────────────────────────────────────────────────────────

def make_supp_vacancy_by_formula_type():
    df4 = pd.read_csv(TASK4_RESULTS / "task4_results.csv")
    ftypes = ["binary", "ternary", "quaternary", "pentanary", "senary"]
    ftype_cols = [f"{ft}_exact_rate" for ft in ftypes]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    for ax, emb in zip(axes, ["substitution", "mattervial"]):
        sub = df4[(df4["embedding"] == emb) & (df4["method"] == "full")].sort_values("vacancy_fraction")
        if sub.empty:
            continue
        for ft, col in zip(ftypes, ftype_cols):
            if col not in sub.columns:
                continue
            ax.plot(sub["vacancy_fraction"], sub[col], marker="o", label=ft.capitalize())
        ax.set_title(f"{EMB_LABEL[emb]} (full-D)")
        ax.set_xlabel("Vacancy fraction")
        if emb == "substitution":
            ax.set_ylabel("Exact recovery rate")
        ax.set_ylim(-0.03, 1.05)
        ax.legend(fontsize=9)
    fig.tight_layout()
    _save(fig, "e5_supp_task4_by_formula_type.pdf")


def main():
    print("=== E5: generating publication-quality paper figures ===")
    print(f"Output directory: {FIGURES_DIR}")
    make_main_composition_figure()
    make_supp_compression_grid()
    make_supp_coherence_breakdown()
    make_supp_vacancy_grid()
    make_supp_vacancy_by_formula_type()
    print("Done.")


if __name__ == "__main__":
    main()
