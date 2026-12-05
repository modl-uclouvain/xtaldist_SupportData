#!/usr/bin/env python3
"""Generate UMAPs.md and FULL_METRICS.md from JARVIS evaluation results."""
import csv
import os
from pathlib import Path
from collections import defaultdict

RESULTS_DIR = Path(__file__).parent / "results"
METRICS_DIR = RESULTS_DIR / "metrics"
UMAP_DIR = RESULTS_DIR / "umap_plots"
OUTPUT_DIR = Path(__file__).parent

# Fusion modes and their CSV files
FUSION_MODES = {
    "early_fusion": "summary_metrics_early_fusion.csv",
    "late_fusion": "summary_metrics_late_fusion.csv",
    "cross_term": "summary_metrics_cross_term.csv",
    "mattervial_features": "summary_metrics_mattervial_features.csv",
}

FUSION_DISPLAY = {
    "early_fusion": "Early Fusion",
    "late_fusion": "Late Fusion",
    "cross_term": "Cross-term",
    "mattervial_features": "MatterVial Features",
}

# All 29 properties in display order
ALL_PROPERTIES = [
    "formation_energy_peratom", "optb88vdw_bandgap", "ehull", "mbj_bandgap",
    "bulk_modulus_kv", "shear_modulus_gv", "magmom_oszicar", "slme",
    "spillage", "exfoliation_energy", "max_efg", "avg_elec_mass",
    "avg_hole_mass", "n-Seebeck", "n-powerfact", "p-Seebeck",
    "p-powerfact", "optb88vdw_total_energy", "epsx", "epsy", "epsz",
    "mepsx", "mepsy", "mepsz", "dfpt_piezo_max_dielectric",
    "dfpt_piezo_max_dij", "dfpt_piezo_max_eij", "kpoint_length_unit", "encut",
]

WCHEM_VALUES = ["0.00", "0.10", "0.25", "0.50", "0.75"]


def load_csv(filepath):
    """Load CSV and return list of dicts."""
    rows = []
    with open(filepath, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)
    return rows


def extract_wchem(metric_str):
    """Extract w_chem value from metric string like 'xtaldist_hull_cross_term_w0.50'."""
    if "_w" in metric_str:
        return metric_str.split("_w")[-1]
    return None


def build_data_index():
    """Build nested dict: fusion_mode -> property -> wchem -> row_data."""
    data = {}
    for mode, csv_file in FUSION_MODES.items():
        csv_path = METRICS_DIR / csv_file
        if not csv_path.exists():
            continue
        rows = load_csv(csv_path)
        data[mode] = defaultdict(dict)
        for row in rows:
            prop = row["property"]
            wchem = extract_wchem(row["metric"])
            if wchem is None:
                wchem = "N/A"
            data[mode][prop][wchem] = row
    return data


def fmt(val, decimals=4):
    """Format a numeric value."""
    try:
        v = float(val)
        if abs(v) > 100:
            return f"{v:.1f}"
        elif abs(v) > 1:
            return f"{v:.3f}"
        else:
            return f"{v:.{decimals}f}"
    except (ValueError, TypeError):
        return str(val)


def generate_umaps_md(data):
    """Generate UMAPs.md content."""
    lines = []
    lines.append("# UMAP Visualizations\n")
    lines.append("UMAP 2D embeddings of JARVIS crystal structures colored by property values.")
    lines.append("Each fusion mode is shown with varying chemical weight ($w_{\\text{chem}}$).\n")
    lines.append("---\n")

    for mode in ["early_fusion", "late_fusion", "cross_term", "mattervial_features"]:
        display_name = FUSION_DISPLAY[mode]
        lines.append(f"## {display_name}\n")

        if mode == "mattervial_features":
            # Special case: only p-powerfact, no w_chem
            lines.append("MatterVial features baseline (no chemical weight parameter).\n")
            umap_path = f"results/umap_plots/{mode}/p-powerfact/mattervial_features.png"
            if (UMAP_DIR / mode / "p-powerfact" / "mattervial_features.png").exists():
                lines.append("### p-powerfact\n")
                lines.append(f"![p-powerfact]({umap_path})\n")
            lines.append("!!! info \"Coming soon\"\n")
            lines.append("    UMAPs for the remaining 28 properties are being computed.\n")

            # Summarized metrics
            if mode in data and "p-powerfact" in data[mode]:
                lines.append("### Summarized Metrics\n")
                lines.append("| Property | MAE (k=10) | RMSE (k=10) | Moran's I | Cluster Purity |")
                lines.append("|----------|-----------|------------|----------|---------------|")
                for wchem_key, row in data[mode]["p-powerfact"].items():
                    lines.append(f"| p-powerfact | {fmt(row['mae_k10'])} | {fmt(row['rmse_k10'])} | {fmt(row['morans_i'])} | {fmt(row['cluster_purity'])} |")
                lines.append("")
            lines.append("---\n")
            continue

        # Standard fusion modes with w_chem
        for wchem in WCHEM_VALUES:
            lines.append(f"### $w_{{\\text{{chem}}}} = {wchem}$\n")

            # Generate tabs for all 29 properties
            has_any = False
            for prop in ALL_PROPERTIES:
                filename = f"xtaldist_hull_{mode}_w{wchem}.png"
                umap_file = UMAP_DIR / mode / prop / filename
                if umap_file.exists():
                    has_any = True
                    lines.append(f'=== "{prop}"')
                    lines.append("")
                    lines.append(f"    ![{prop} w{wchem}](results/umap_plots/{mode}/{prop}/{filename})")
                    lines.append("")
                else:
                    lines.append(f'=== "{prop}"')
                    lines.append("")
                    lines.append(f"    !!! info \"Coming soon\"")
                    lines.append(f"        UMAP for `{prop}` at $w_{{\\text{{chem}}}} = {wchem}$ is being computed.")
                    lines.append("")

            if not has_any:
                lines.append("!!! info \"Coming soon\"\n")
                lines.append(f"    No UMAPs available yet for {display_name} at $w_{{\\text{{chem}}}} = {wchem}$.\n")

        # Summarized metrics table for this fusion mode
        lines.append(f"### Summarized Metrics (k=10)\n")
        lines.append("| Property | $w_{\\text{chem}}$ | MAE | RMSE | Moran's I | Cluster Purity |")
        lines.append("|----------|------|-----|------|----------|---------------|")

        if mode in data:
            for prop in ALL_PROPERTIES:
                if prop in data[mode]:
                    for wchem in WCHEM_VALUES:
                        if wchem in data[mode][prop]:
                            row = data[mode][prop][wchem]
                            lines.append(f"| {prop} | {wchem} | {fmt(row['mae_k10'])} | {fmt(row['rmse_k10'])} | {fmt(row['morans_i'])} | {fmt(row['cluster_purity'])} |")
                else:
                    lines.append(f"| {prop} | - | *coming soon* | *coming soon* | *coming soon* | *coming soon* |")

        lines.append("")
        lines.append("---\n")

    return "\n".join(lines)


def generate_full_metrics_md(data):
    """Generate FULL_METRICS.md content with all k-value tabs."""
    lines = []
    lines.append("# Full Metrics\n")
    lines.append("Comprehensive evaluation metrics for all 29 JARVIS properties across fusion modes and chemical weights.")
    lines.append("Use the tabs to select different k values for KNN-based metrics.\n")
    lines.append("---\n")

    K_VALUES = ["2", "3", "5", "8", "10", "20", "30"]

    def _gen_knn_metric_section(metric_prefix, metric_label, metric_desc):
        """Generate a metric section with k-value tabs."""
        sec = []
        sec.append(f"## {metric_label}\n")
        sec.append(f"{metric_desc}\n")

        for mode in ["early_fusion", "late_fusion", "cross_term", "mattervial_features"]:
            display_name = FUSION_DISPLAY[mode]
            sec.append(f"### {display_name}\n")

            if mode == "mattervial_features":
                if mode in data and "p-powerfact" in data[mode]:
                    sec.append("| Property | Value (k=10) |")
                    sec.append("|----------|-------------|")
                    for wchem_key, row in data[mode]["p-powerfact"].items():
                        sec.append(f"| p-powerfact | {fmt(row.get(f'{metric_prefix}_k10', '-'))} |")
                sec.append("\n!!! info \"Coming soon\"\n    Only p-powerfact available for MatterVial features.\n")
                continue

            # Tabs for k values
            for k in K_VALUES:
                col_key = f"{metric_prefix}_k{k}"
                sec.append(f'=== "k={k}"')
                sec.append("")
                wchem_list = WCHEM_VALUES
                sec.append(f"    | Property | " + " | ".join([f"w={w}" for w in wchem_list]) + " |")
                sec.append(f"    |----------|" + "|".join(["------" for _ in wchem_list]) + "|")
                for prop in ALL_PROPERTIES:
                    row_vals = []
                    if mode in data and prop in data[mode]:
                        for w in wchem_list:
                            if w in data[mode][prop]:
                                row_vals.append(fmt(data[mode][prop][w].get(col_key, "-")))
                            else:
                                row_vals.append("-")
                    else:
                        row_vals = ["-"] * len(wchem_list)
                    sec.append(f"    | {prop} | " + " | ".join(row_vals) + " |")
                sec.append("")
            sec.append("")
        return sec

    # --- MAE ---
    lines.extend(_gen_knn_metric_section("mae", "KNN Regression Error (MAE)", 
        "Mean Absolute Error of KNN regression. Select k value with tabs."))
    lines.append("---\n")

    # --- RMSE ---
    lines.extend(_gen_knn_metric_section("rmse", "KNN Regression Error (RMSE)",
        "Root Mean Squared Error of KNN regression. Select k value with tabs."))
    lines.append("---\n")

    # --- Neighborhood Variance ---
    lines.extend(_gen_knn_metric_section("neigh_var", "Neighborhood Variance",
        "Property variance within k nearest neighbors. Lower is better. Select k value with tabs."))
    lines.append("---\n")

    # --- Moran's I (no k dependence) ---
    lines.append("## Moran's I\n")
    lines.append("Spatial autocorrelation of property values in embedding space. Higher values indicate stronger spatial clustering of similar property values.\n")
    for mode in ["early_fusion", "late_fusion", "cross_term", "mattervial_features"]:
        display_name = FUSION_DISPLAY[mode]
        lines.append(f"### {display_name}\n")
        if mode == "mattervial_features":
            if mode in data and "p-powerfact" in data[mode]:
                lines.append("| Property | Moran's I | p-value |")
                lines.append("|----------|----------|---------|")
                for wchem_key, row in data[mode]["p-powerfact"].items():
                    lines.append(f"| p-powerfact | {fmt(row['morans_i'])} | {row['morans_p']} |")
            lines.append("\n!!! info \"Coming soon\"\n    Only p-powerfact available for MatterVial features.\n")
            continue

        wchem_list = WCHEM_VALUES
        header = "| Property | " + " | ".join([f"w={w}" for w in wchem_list]) + " |"
        sep = "|----------|" + "|".join(["------" for _ in wchem_list]) + "|"
        lines.append(header)
        lines.append(sep)
        for prop in ALL_PROPERTIES:
            row_vals = []
            if mode in data and prop in data[mode]:
                for w in wchem_list:
                    if w in data[mode][prop]:
                        row_vals.append(fmt(data[mode][prop][w]["morans_i"]))
                    else:
                        row_vals.append("-")
            else:
                row_vals = ["-"] * len(wchem_list)
            lines.append(f"| {prop} | " + " | ".join(row_vals) + " |")
        lines.append("")

    lines.append("---\n")

    # --- Hubness Skewness ---
    lines.append("## Hubness Skewness\n")
    lines.append("Skewness of the k-occurrence distribution. Higher values indicate problematic hub structures. This is a global metric (same for all properties within a fusion mode/weight).\n")
    for mode in ["early_fusion", "late_fusion", "cross_term", "mattervial_features"]:
        display_name = FUSION_DISPLAY[mode]
        lines.append(f"### {display_name}\n")
        if mode == "mattervial_features":
            if mode in data and "p-powerfact" in data[mode]:
                lines.append("| $w_{\\text{chem}}$ | Hubness Skewness |")
                lines.append("|------|-----------------|")
                for wchem_key, row in data[mode]["p-powerfact"].items():
                    lines.append(f"| {wchem_key} | {fmt(row['hubness_skewness'])} |")
            lines.append("\n!!! info \"Coming soon\"\n    Only p-powerfact available for MatterVial features.\n")
            continue

        lines.append("| $w_{\\text{chem}}$ | Hubness Skewness |")
        lines.append("|------|-----------------|")
        if mode in data:
            seen = set()
            for prop in ALL_PROPERTIES:
                if prop in data[mode]:
                    for w in WCHEM_VALUES:
                        if w in data[mode][prop] and w not in seen:
                            seen.add(w)
                            lines.append(f"| {w} | {fmt(data[mode][prop][w]['hubness_skewness'])} |")
                    break
        lines.append("")

    lines.append("---\n")

    # --- Cluster Purity ---
    lines.append("## Cluster Purity\n")
    lines.append("Fraction of k nearest neighbors sharing the same crystal system. This is a global metric (same for all properties within a fusion mode/weight).\n")
    for mode in ["early_fusion", "late_fusion", "cross_term", "mattervial_features"]:
        display_name = FUSION_DISPLAY[mode]
        lines.append(f"### {display_name}\n")
        if mode == "mattervial_features":
            if mode in data and "p-powerfact" in data[mode]:
                lines.append("| $w_{\\text{chem}}$ | Cluster Purity |")
                lines.append("|------|---------------|")
                for wchem_key, row in data[mode]["p-powerfact"].items():
                    lines.append(f"| {wchem_key} | {fmt(row['cluster_purity'])} |")
            lines.append("\n!!! info \"Coming soon\"\n    Only p-powerfact available for MatterVial features.\n")
            continue

        lines.append("| $w_{\\text{chem}}$ | Cluster Purity |")
        lines.append("|------|---------------|")
        if mode in data:
            seen = set()
            for prop in ALL_PROPERTIES:
                if prop in data[mode]:
                    for w in WCHEM_VALUES:
                        if w in data[mode][prop] and w not in seen:
                            seen.add(w)
                            lines.append(f"| {w} | {fmt(data[mode][prop][w]['cluster_purity'])} |")
                    break
        lines.append("")

    lines.append("---\n")

    # --- Global Monotonicity ---
    lines.append("## Global Monotonicity (Spearman $\\rho$)\n")
    lines.append("Spearman rank correlation between embedding distances and property differences. Positive values indicate monotonic distance-property relationship.\n")
    for mode in ["early_fusion", "late_fusion", "cross_term", "mattervial_features"]:
        display_name = FUSION_DISPLAY[mode]
        lines.append(f"### {display_name}\n")
        if mode == "mattervial_features":
            if mode in data and "p-powerfact" in data[mode]:
                lines.append("| Property | Spearman ρ | p-value |")
                lines.append("|----------|-----------|---------|")
                for wchem_key, row in data[mode]["p-powerfact"].items():
                    lines.append(f"| p-powerfact | {fmt(row['spearman_rho'])} | {row['spearman_p']} |")
            lines.append("\n!!! info \"Coming soon\"\n    Only p-powerfact available for MatterVial features.\n")
            continue

        wchem_list = WCHEM_VALUES
        header = "| Property | " + " | ".join([f"w={w}" for w in wchem_list]) + " |"
        sep = "|----------|" + "|".join(["------" for _ in wchem_list]) + "|"
        lines.append(header)
        lines.append(sep)
        for prop in ALL_PROPERTIES:
            row_vals = []
            if mode in data and prop in data[mode]:
                for w in wchem_list:
                    if w in data[mode][prop]:
                        row_vals.append(fmt(data[mode][prop][w]["spearman_rho"]))
                    else:
                        row_vals.append("-")
            else:
                row_vals = ["-"] * len(wchem_list)
            lines.append(f"| {prop} | " + " | ".join(row_vals) + " |")
        lines.append("")

    lines.append("---\n")
    lines.append("## Citation\n")
    lines.append("Choudhary, K., Garrity, K. F., Reid, A. C. E., et al. (2020). The joint automated repository for various integrated simulations (JARVIS) for data-driven materials design. *npj Computational Materials*, 6. https://doi.org/10.1038/s41524-020-00440-1\n")

    return "\n".join(lines)


if __name__ == "__main__":
    data = build_data_index()

    umaps_content = generate_umaps_md(data)
    with open(OUTPUT_DIR / "UMAPs.md", "w") as f:
        f.write(umaps_content)
    print(f"Written: {OUTPUT_DIR / 'UMAPs.md'}")

    metrics_content = generate_full_metrics_md(data)
    with open(OUTPUT_DIR / "FULL_METRICS.md", "w") as f:
        f.write(metrics_content)
    print(f"Written: {OUTPUT_DIR / 'FULL_METRICS.md'}")
