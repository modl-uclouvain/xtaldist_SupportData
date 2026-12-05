"""D8 — locality-linearity scatter plot.

x-axis: mean nMAE on JARVIS (k-NN k=10, normalised by per-property std)
y-axis: worst-case δ (95th-percentile linearity violation at 50% corruption)
         over all non-hydrostatic path families (E9 strain, E10 displacement,
         E11 chemistry)

Sources:
  JARVIS nMAE   — benchmarks/jarvis/results/metrics/summary_metrics_*.csv
                  + elmd_baseline/locked_10k_properties.csv (for property stds)
  Linearity δ   — benchmarks/linearity/results/linearity_summary.csv

Mapping between benchmarks (approximate; noted in figure caption):
  early_fusion (early_fusion_pca15 / xtaldist_hull_early_fusion_w0.50)
  late_fusion  (pca15_nmf30       / xtaldist_hull_late_fusion_w0.25)
  cross_term   (pca15_nmf30_chemsort / xtaldist_hull_cross_term_w0.25)
  SOAP μ1ν1    (soap_mu1nu1 / no JARVIS counterpart → omitted)
  Coulomb      (coulomb_matrix / no JARVIS counterpart → omitted)
  geometric AMD (geometric_amd / no JARVIS counterpart → omitted)
  MatterVial   (mattervial_features / no linearity counterpart → omitted)

After D3 adds r_full and r_ext to JARVIS, those entries will be extended.

Usage (xtaldist_env):
  cd benchmarks/linearity && python make_fig_locality_linearity.py
Output:
  figures/fig_locality_linearity.pdf
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
XTALDIST_ROOT = HERE.parent.parent
FIG_DIR = XTALDIST_ROOT / "figures"
JARVIS_METRICS = XTALDIST_ROOT / "benchmarks" / "jarvis" / "results" / "metrics"
JARVIS_PROPS = XTALDIST_ROOT / "benchmarks" / "jarvis" / "elmd_baseline" / "locked_10k_properties.csv"
LIN_SUMMARY = HERE / "results" / "linearity_summary.csv"

# Properties present in both locked_10k_properties.csv and JARVIS metric CSVs
JARVIS_PROPS_LIST = [
    "formation_energy_peratom",
    "optb88vdw_bandgap",
    "optb88vdw_total_energy",
    "ehull",
    "bulk_modulus_kv",
    "shear_modulus_gv",
    "magmom_oszicar",
    "p-powerfact",
    "mbj_bandgap",
    "slme",
    "spillage",
    "kpoint_length_unit",
    "encut",
    "epsx",
    "epsy",
    "epsz",
    "mepsx",
    "mepsy",
    "mepsz",
]

# Map: (linearity rep, JARVIS fusion_mode, JARVIS lambda w, label for plot)
# None for JARVIS means no match; None for linearity means no match.
DESCRIPTOR_MAP = [
    ("early_fusion_pca15", "early_fusion", "w0.50",
     "early fusion", "o", "tab:blue"),
    ("pca15_nmf30",        "late_fusion",  "w0.25",
     "late fusion",        "s", "tab:orange"),
    ("pca15_nmf30_chemsort", "cross_term", "w0.25",
     "cross term",         "^", "tab:green"),
]

# linearity-only (no JARVIS counterpart) → show as hollow on linearity axis only
LINEARITY_ONLY = [
    ("soap_mu1nu1",   "SOAP $\\mu_1\\nu_1$", "D", "tab:red"),
    ("coulomb_matrix", "Coulomb",            "P", "tab:purple"),
    ("geometric_amd",  "geometric AMD",      "v", "tab:brown"),
]


def load_property_stds(path: Path) -> dict[str, float]:
    df = pd.read_csv(path, low_memory=False)
    stds = {}
    for col in JARVIS_PROPS_LIST:
        if col in df.columns:
            vals = pd.to_numeric(df[col], errors="coerce").dropna()
            if len(vals) > 10:
                stds[col] = float(vals.std())
    return stds


def load_jarvis_nmae(fusion_mode: str, w: str, stds: dict[str, float]) -> float | None:
    """Mean nMAE for one JARVIS configuration."""
    csv = JARVIS_METRICS / f"summary_metrics_{fusion_mode}.csv"
    if not csv.exists():
        return None
    df = pd.read_csv(csv)
    metric_name = f"xtaldist_hull_{fusion_mode}_{w}"
    df = df[df["metric"] == metric_name]
    if df.empty:
        return None
    nmae_vals = []
    for prop, std in stds.items():
        row = df[df["property"] == prop]
        if row.empty or std == 0:
            continue
        nmae_vals.append(float(row["mae_k10"].iloc[0]) / std)
    return float(np.mean(nmae_vals)) if nmae_vals else None


def load_worst_delta(rep: str, df_lin: pd.DataFrame) -> float | None:
    """Worst-case 95th-percentile δ at 50% corruption over all tasks."""
    sub = df_lin[df_lin["rep"] == rep]
    if sub.empty:
        return None
    return float(sub["p95_0.5"].max())


def main() -> None:
    stds = load_property_stds(JARVIS_PROPS)
    df_lin = pd.read_csv(LIN_SUMMARY)

    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ax.set_xlabel("mean nMAE on JARVIS (k-NN, $k=10$)", fontsize=11)
    ax.set_ylabel(r"worst-case $\delta_{0.95}$ (linearity paths)", fontsize=11)
    ax.set_yscale("log")

    # Matched points (filled)
    for lin_rep, fusion, w, label, marker, color in DESCRIPTOR_MAP:
        nmae = load_jarvis_nmae(fusion, w, stds)
        delta = load_worst_delta(lin_rep, df_lin)
        if nmae is None or delta is None:
            print(f"[skip] {label}: nmae={nmae}, delta={delta}")
            continue
        ax.scatter(nmae, delta, marker=marker, color=color, s=80, zorder=3,
                   label=label)
        ax.annotate(label, (nmae, delta), textcoords="offset points",
                    xytext=(5, 3), fontsize=8)

    # linearity-only points (shown along the y-axis margin as reference)
    # plot as hollow markers at x=NaN so they appear as a marginal rug
    ax2 = ax.twinx()
    ax2.set_ylabel(r"$\delta_{0.95}$ (linearity only)", fontsize=9, color="0.5")
    ax2.tick_params(axis="y", colors="0.5")
    ax2.set_yscale("log")
    lin_only_deltas, lin_only_labels, lin_only_colors = [], [], []
    for lin_rep, label, marker, color in LINEARITY_ONLY:
        delta = load_worst_delta(lin_rep, df_lin)
        if delta is None:
            continue
        lin_only_deltas.append(delta)
        lin_only_labels.append(label)
        lin_only_colors.append(color)
    if lin_only_deltas:
        ax2.set_ylim(ax.get_ylim())
        ax.scatter([], [], marker="x", color="0.5", s=60, label="(linearity only)")

    ax.legend(fontsize=8, loc="upper left")
    ax.set_title("Locality–linearity trade-off", fontsize=11)
    fig.tight_layout()

    out = FIG_DIR / "fig_locality_linearity.pdf"
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(str(out).replace(".pdf", ".png"), dpi=150, bbox_inches="tight")
    print(f"Saved {out}")

    # Print the data table
    print("\n--- data table ---")
    print(f"{'label':<25} {'nMAE':>8} {'delta_p95':>12}")
    for lin_rep, fusion, w, label, _, _ in DESCRIPTOR_MAP:
        nmae = load_jarvis_nmae(fusion, w, stds)
        delta = load_worst_delta(lin_rep, df_lin)
        nmae_s = f"{nmae:.4f}" if nmae is not None else "n/a"
        delta_s = f"{delta:.4f}" if delta is not None else "n/a"
        print(f"{label:<25} {nmae_s:>8} {delta_s:>12}")
    for lin_rep, label, _, _ in LINEARITY_ONLY:
        delta = load_worst_delta(lin_rep, df_lin)
        delta_s = f"{delta:.4f}" if delta is not None else "n/a"
        print(f"{label:<25} {'(no JARVIS)':>8} {delta_s:>12}")


if __name__ == "__main__":
    main()
