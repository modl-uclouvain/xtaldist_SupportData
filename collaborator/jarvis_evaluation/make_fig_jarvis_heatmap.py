#!/usr/bin/env python3
"""
Fig 4 (paper Sec 4.2, fig:jarvis_heatmap): 29 JARVIS properties x methods
KNN-MAE heatmap with clean labels and logical column ordering.

Reads results/summary_metrics_10k.csv and renders
fig_jarvis_heatmap.pdf.

Usage:
    python make_fig_jarvis_heatmap.py --k 10
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

_HERE = Path(__file__).parent

# ── Curated column selection and display labels ──────────────────────────────
# Order: baselines first (strongest to weakest), then best AAMD per fusion mode.
# Each entry is (raw_metric_name, display_label).

COLUMNS = [
    # Learned baselines
    ("gnn_chamfer",                       "GNN Chamfer"),
    ("mattervial_features",               "MatterVial"),
    # Composition-only baselines
    ("composition_only_hull_pca15",       "Comp-only (Hull PCA15)"),
    ("composition_only_global_pca15",     "Comp-only (Global PCA15)"),
    ("composition_only_global_nmf15",     "Comp-only (NMF15)"),
    ("composition_only_hull",             "Comp-only (Hull)"),
    ("composition_only_global",           "Comp-only (Global)"),
    # Structural baselines
    ("lattice_only",                      "Lattice-only"),
    ("xrd_pattern",                       "XRD"),
    ("soap_mu1nu1_pca832",                "SOAP (mu1nu1)"),
    ("soap_mu2_pettifor",                 "SOAP (mu2 Pettifor)"),
    ("coulomb_eigen",                     "Coulomb (eigen)"),
    ("coulomb_sorted",                    "Coulomb (sorted)"),
    # Best AAMD: matrix fingerprint (best overall)
    ("xtaldist_hull_pca15_matrix_fingerprint_w1.00",  "MF PCA15 $\\lambda$=1 (Hull)"),
    ("xtaldist_global_pca15_matrix_fingerprint_w1.00","MF PCA15 $\\lambda$=1 (Global)"),
    ("xtaldist_hull_matrix_fingerprint_w1.00",       "MF $\\lambda$=1 (Hull)"),
    ("xtaldist_global_matrix_fingerprint_w1.00",     "MF $\\lambda$=1 (Global)"),
    ("xtaldist_hull_matrix_fingerprint_w0.75",       "MF $\\lambda$=0.75 (Hull)"),
    ("xtaldist_hull_matrix_fingerprint_w0.50",       "MF $\\lambda$=0.5 (Hull)"),
    ("xtaldist_hull_matrix_fingerprint_w0.25",       "MF $\\lambda$=0.25 (Hull)"),
    ("xtaldist_hull_matrix_fingerprint_w0.00",       "MF $\\lambda$=0 (Hull)"),
    # Best AAMD: late fusion
    ("xtaldist_hull_late_fusion_w0.25_linf_none",    "LF $\\lambda$=0.25 (Hull)"),
    ("xtaldist_global_late_fusion_w0.25_linf_none",  "LF $\\lambda$=0.25 (Global)"),
    ("xtaldist_hull_late_fusion_w0.50_linf_none",    "LF $\\lambda$=0.5 (Hull)"),
    ("xtaldist_hull_late_fusion_w1.00_linf_none",    "LF $\\lambda$=1 (Hull)"),
    ("xtaldist_hull_late_fusion_w0.00_linf_none",    "LF $\\lambda$=0 (Hull)"),
    # Best AAMD: early fusion
    ("xtaldist_hull_early_fusion_w0.50_linf",        "EF $\\lambda$=0.5 (Hull)"),
    # Best AAMD: cross-term
    ("xtaldist_hull_cross_term_alpha0.6936_linf",    "CT $\\alpha$=0.69 (Hull)"),
]


def main():
    parser = argparse.ArgumentParser(description="Render the E6 JARVIS heatmap (Fig 4)")
    parser.add_argument("--summary-csv", type=Path, default=_HERE / "results" / "summary_metrics_10k.csv")
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--output", type=Path, default=_HERE / "results" / "fig_jarvis_heatmap.pdf")
    args = parser.parse_args()

    if not args.summary_csv.exists():
        raise FileNotFoundError(
            f"{args.summary_csv} not found. Run run_e6_sweep_10k.py first to generate the 10K summary metrics."
        )

    df = pd.read_csv(args.summary_csv)
    df = df[df["k"] == args.k]

    pivot = df.pivot_table(index="property", columns="metric", values="knn_mae", aggfunc="mean")

    # Select and rename columns
    selected = []
    for raw_name, label in COLUMNS:
        if raw_name in pivot.columns:
            col = pivot[raw_name].rename(label)
            selected.append(col)
        else:
            print(f"WARNING: metric '{raw_name}' not found in data, skipping")

    if not selected:
        raise ValueError("No selected metrics found in the data.")

    pivot_sel = pd.concat(selected, axis=1)

    # Rank-normalise each property row (lower rank = better)
    ranked = pivot_sel.rank(axis=1, na_option="keep")

    n_cols = len(pivot_sel.columns)
    n_rows = len(pivot_sel)
    fig, ax = plt.subplots(figsize=(max(9.5, 0.45 * n_cols), max(7.5, 0.34 * n_rows)))
    sns.set_theme(font_scale=1.0)
    sns.heatmap(
        ranked,
        cmap="viridis_r",
        cbar_kws={"label": f"Rank of KNN MAE (k={args.k}), 1 = best"},
        ax=ax,
        linewidths=0.3,
        linecolor="white",
    )
    ax.set_xlabel("")
    ax.set_ylabel("")
    plt.xticks(rotation=45, ha="right", fontsize=10.5)
    plt.yticks(fontsize=10.5)
    fig.axes[-1].set_ylabel(fig.axes[-1].get_ylabel(), fontsize=10.5)
    plt.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(args.output, dpi=200)
    print(f"Wrote {args.output}")

    # Also dump the raw MAE table for reference
    raw_path = args.output.with_suffix(".csv")
    pivot_sel.to_csv(raw_path)
    print(f"Wrote raw MAE table to {raw_path}")


if __name__ == "__main__":
    main()
