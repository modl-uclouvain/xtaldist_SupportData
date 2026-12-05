#!/usr/bin/env python3
"""Generate a summary metrics overview plot for the JARVIS evaluation overview page."""
import csv
import os
from pathlib import Path
from collections import defaultdict

import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")
import numpy as np

RESULTS_DIR = Path(__file__).parent / "results"
METRICS_DIR = RESULTS_DIR / "metrics"
OUTPUT_DIR = RESULTS_DIR / "figures"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FUSION_MODES = {
    "early_fusion": ("summary_metrics_early_fusion.csv", "Early Fusion"),
    "late_fusion": ("summary_metrics_late_fusion.csv", "Late Fusion"),
    "cross_term": ("summary_metrics_cross_term.csv", "Cross-term"),
}

ALL_PROPERTIES = [
    "formation_energy_peratom", "optb88vdw_bandgap", "ehull", "mbj_bandgap",
    "bulk_modulus_kv", "shear_modulus_gv", "magmom_oszicar", "slme",
    "spillage", "exfoliation_energy", "max_efg", "avg_elec_mass",
    "avg_hole_mass", "n-Seebeck", "n-powerfact", "p-Seebeck",
    "p-powerfact", "optb88vdw_total_energy", "epsx", "epsy", "epsz",
    "mepsx", "mepsy", "mepsz", "dfpt_piezo_max_dielectric",
    "dfpt_piezo_max_dij", "dfpt_piezo_max_eij", "kpoint_length_unit", "encut",
]

# Short display names
PROP_SHORT = {
    "formation_energy_peratom": "form_E",
    "optb88vdw_bandgap": "bandgap",
    "ehull": "E_hull",
    "mbj_bandgap": "mbj_gap",
    "bulk_modulus_kv": "bulk_mod",
    "shear_modulus_gv": "shear_mod",
    "magmom_oszicar": "magmom",
    "slme": "SLME",
    "spillage": "spillage",
    "exfoliation_energy": "exfol_E",
    "max_efg": "max_EFG",
    "avg_elec_mass": "e_mass",
    "avg_hole_mass": "h_mass",
    "n-Seebeck": "n-Seeb",
    "n-powerfact": "n-PF",
    "p-Seebeck": "p-Seeb",
    "p-powerfact": "p-PF",
    "optb88vdw_total_energy": "tot_E",
    "epsx": "eps_x",
    "epsy": "eps_y",
    "epsz": "eps_z",
    "mepsx": "meps_x",
    "mepsy": "meps_y",
    "mepsz": "meps_z",
    "dfpt_piezo_max_dielectric": "piezo_diel",
    "dfpt_piezo_max_dij": "piezo_dij",
    "dfpt_piezo_max_eij": "piezo_eij",
    "kpoint_length_unit": "kpt_len",
    "encut": "encut",
}


def load_csv(filepath):
    rows = []
    with open(filepath, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)
    return rows


def extract_wchem(metric_str):
    if "_w" in metric_str:
        return metric_str.split("_w")[-1]
    return None


def build_data():
    """Build: mode -> prop -> wchem -> row."""
    data = {}
    for mode, (csv_file, _) in FUSION_MODES.items():
        csv_path = METRICS_DIR / csv_file
        if not csv_path.exists():
            continue
        rows = load_csv(csv_path)
        data[mode] = defaultdict(dict)
        for row in rows:
            prop = row["property"]
            wchem = extract_wchem(row["metric"])
            if wchem:
                data[mode][prop][wchem] = row
    return data


def generate_overview_plot(data):
    """Generate a 2x2 panel figure with key metrics across properties for w_chem=0.50."""
    target_w = "0.50"
    
    fig, axes = plt.subplots(2, 2, figsize=(18, 12))
    fig.suptitle("JARVIS Evaluation: Key Metrics Summary (k=10, $w_{chem}=0.50$)", 
                 fontsize=14, fontweight="bold", y=0.98)
    
    metrics_config = [
        ("mae_k10", "MAE (k=10)", axes[0, 0]),
        ("morans_i", "Moran's I", axes[0, 1]),
        ("spearman_rho", "Spearman ρ (Global Monotonicity)", axes[1, 0]),
        ("neigh_var_k10", "Neighborhood Variance (k=10)", axes[1, 1]),
    ]
    
    colors = {"early_fusion": "#1f77b4", "late_fusion": "#ff7f0e", "cross_term": "#2ca02c"}
    
    for metric_key, metric_label, ax in metrics_config:
        x = np.arange(len(ALL_PROPERTIES))
        width = 0.25
        
        for i, (mode, (_, display_name)) in enumerate(FUSION_MODES.items()):
            vals = []
            for prop in ALL_PROPERTIES:
                if mode in data and prop in data[mode] and target_w in data[mode][prop]:
                    try:
                        vals.append(float(data[mode][prop][target_w][metric_key]))
                    except (ValueError, KeyError):
                        vals.append(np.nan)
                else:
                    vals.append(np.nan)
            
            ax.bar(x + i * width - width, vals, width, label=display_name, 
                   color=colors[mode], alpha=0.8)
        
        ax.set_xlabel("Property", fontsize=9)
        ax.set_ylabel(metric_label, fontsize=10)
        ax.set_title(metric_label, fontsize=11, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels([PROP_SHORT.get(p, p) for p in ALL_PROPERTIES], 
                          rotation=45, ha="right", fontsize=7)
        ax.legend(fontsize=8, loc="upper right")
        ax.grid(axis="y", alpha=0.3)
        ax.axhline(y=0, color="black", linewidth=0.5, alpha=0.3)
    
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    outpath = OUTPUT_DIR / "metrics_summary_overview.png"
    plt.savefig(outpath, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"Written: {outpath}")


if __name__ == "__main__":
    data = build_data()
    generate_overview_plot(data)
