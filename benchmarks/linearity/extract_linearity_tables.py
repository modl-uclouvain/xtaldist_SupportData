#!/usr/bin/env python3
"""Extract linearity experiment results into paper-ready tables.

Outputs:
  - results/linearity_summary.csv   : one row per (task, rep), median & p95 delta_total at x=0.5
  - results/linearity_perx.csv      : median delta_total at every x for every (task, rep)
  - results/linearity_perblock.csv  : per-block median & p95 delta at x=0.5 for AAMD reps
  - results/linearity_table_main.tex : LaTeX table for the main paper (Table tab:linearity_summary)
  - results/linearity_table_supp.tex : LaTeX table for supplementary (all baselines)

Usage:
  python extract_linearity_tables.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pandas as pd
import numpy as np

BASE = Path(__file__).resolve().parent

TASKS = [
    ("E9", "task_e9_strain", "e9_strain",
     ["hydrostatic", "uniaxial", "shear"]),
    ("E10", "task_e10_displacement", "e10_displacement", None),
    ("E11", "task_e11ext_chemistry", "e11ext_chemistry", None),
]

# Display order for representations
REP_ORDER = [
    "early_fusion_pca15",
    "matrix_fingerprint_pca15",
    "pca15_nmf30",
    "pca15_nmf30_chemsort",
    "pca15_nmf30_csfc",
    "orb",
    "roost_oqmd",
    "roost_mpgap",
    "random",
    "soap",
    "soap_mu1nu1",
    "soap_mu2",
    "soap_mu2_z",
    "soap_crossover",
    "soap_geo",
    "coulomb_matrix",
    "coulomb_matrix_sorted",
    "geometric_amd",
]

# Some result files use different names — map them to canonical names
REP_ALIASES = {
    "chemsort": "pca15_nmf30_chemsort",
    "pca15_nmf30_chemsort_fixedcell": "pca15_nmf30_csfc",
    "matrix_fingerprint_pca15": "matrix_fingerprint_pca15",
    "soap_mu2_pettifor": "soap_mu2_z",   # pre-rename result files
}

REP_LABELS = {
    "early_fusion_pca15":      r"$R$ ($\lambda{=}0.5$)",
    "matrix_fingerprint_pca15": r"MF ($\wchem{=}0.5$)",
    "pca15_nmf30":             r"LF (spatial)",
    "pca15_nmf30_chemsort":    r"LF (chem-sort)",
    "pca15_nmf30_csfc":        r"LF (fixed-cell)",
    "orb":                     "ORB v3",
    "roost_oqmd":              "Roost (OQMD)",
    "roost_mpgap":             "Roost (MPGAP)",
    "random":                  "Random null",
    "soap":                    "SOAP (full)",
    "soap_mu1nu1":             "SOAP mu1nu1",
    "soap_mu2":                "SOAP mu2",
    "soap_mu2_z":              "SOAP mu2+$Z$",
    "soap_crossover":          "SOAP crossover",
    "soap_geo":                "SOAP (geo-only)",
    "coulomb_matrix":          "Coulomb (eigen)",
    "coulomb_matrix_sorted":   "Coulomb (sorted)",
    "geometric_amd":           "Geometric AMD",
}

# Reps that are geometry-only / chemistry-blind
GEO_ONLY = {"soap_mu2", "soap_geo", "geometric_amd"}
# Reps that are composition-only / geometry-blind
COMP_ONLY = {"roost_oqmd", "roost_mpgap"}


def _delta_col(df: pd.DataFrame) -> str:
    """Return the column to use for total delta."""
    if "delta_total" in df.columns:
        return "delta_total"
    dcols = [c for c in df.columns if c.startswith("delta_")]
    if not dcols:
        raise ValueError(f"No delta_ columns in {list(df.columns)}")
    return dcols[0]


def _all_delta_cols(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c.startswith("delta_")]


def load_task(task_name: str, task_dir: str, prefix: str) -> dict[str, pd.DataFrame]:
    """Load all result CSVs for one task. Returns {rep_name: df}.
    For E11, filters to single_element scope only (matching the paper)."""
    results_dir = BASE / task_dir / "results"
    out = {}
    if not results_dir.is_dir():
        return out
    for f in sorted(results_dir.iterdir()):
        if not f.name.startswith(f"{prefix}_results_") or not f.name.endswith(".csv"):
            continue
        rep = f.name.replace(f"{prefix}_results_", "").replace(".csv", "")
        rep = REP_ALIASES.get(rep, rep)
        df = pd.read_csv(f)
        if task_name == "E11" and "scope" in df.columns:
            df = df[df["scope"] == "single_element"].copy()
        out[rep] = df
    return out


def build_summary(dfs: dict[str, pd.DataFrame], task_name: str) -> pd.DataFrame:
    """One row per rep: median, p95, max of delta_total at x=0.5."""
    rows = []
    for rep, df in dfs.items():
        col = _delta_col(df)
        mid = df[df["x"] == 0.5]
        if len(mid) == 0:
            continue
        rows.append({
            "task": task_name,
            "rep": rep,
            "n_paths": df["path_id"].nunique(),
            "n_rows": len(df),
            "n_x": df["x"].nunique(),
            "delta_col": col,
            "median_0.5": mid[col].median(),
            "p95_0.5": mid[col].quantile(0.95),
            "max": df[col].max(),
            "nonzero": int((df[col] > 1e-10).sum()),
        })
    return pd.DataFrame(rows)


def build_perx(dfs: dict[str, pd.DataFrame], task_name: str) -> pd.DataFrame:
    """Median delta_total at every x for every rep."""
    rows = []
    for rep, df in dfs.items():
        col = _delta_col(df)
        for x in sorted(df["x"].unique()):
            sub = df[df["x"] == x]
            rows.append({
                "task": task_name,
                "rep": rep,
                "x": x,
                "median_delta": sub[col].median(),
                "p95_delta": sub[col].quantile(0.95),
            })
    return pd.DataFrame(rows)


def build_perblock(dfs: dict[str, pd.DataFrame], task_name: str) -> pd.DataFrame:
    """Per-block median & p95 delta at x=0.5 for reps with multiple blocks."""
    rows = []
    for rep, df in dfs.items():
        dcols = _all_delta_cols(df)
        if len(dcols) <= 1:
            continue
        mid = df[df["x"] == 0.5]
        for col in dcols:
            rows.append({
                "task": task_name,
                "rep": rep,
                "block": col.replace("delta_", ""),
                "median_0.5": mid[col].median(),
                "p95_0.5": mid[col].quantile(0.95),
            })
    return pd.DataFrame(rows)


def _fmt(val: float, geo_only: bool = False, comp_only: bool = False,
         task: str = "") -> str:
    """Format a value for the LaTeX table."""
    if geo_only and task == "E11":
        return "—"
    if comp_only and task in ("E9", "E10"):
        return "—"
    if abs(val) < 1e-10:
        return "0.0000"
    return f"{val:.4f}"


def generate_main_latex(summaries: dict[str, pd.DataFrame],
                         e9_modes: pd.DataFrame | None = None) -> str:
    """Generate the main paper table (selected reps).
    Uses e9_modes for per-mode E9 values if available."""
    main_reps = [
        "early_fusion_pca15",
        "pca15_nmf30",
        "pca15_nmf30_csfc",
        "orb",
        "roost_oqmd",
        "random",
        "soap",
        "soap_mu1nu1",
        "coulomb_matrix",
        "geometric_amd",
    ]

    # (label, task, mode_key) — mode_key matches e9_modes 'mode' column
    row_labels = [
        ("E9 hydrostatic", "E9", "hydro"),
        ("E9 uniaxial", "E9", "uniaxial"),
        ("E9 shear", "E9", "shear"),
        ("E10 displacement", "E10", None),
        ("E11 single-element", "E11", None),
    ]

    lines = []
    lines.append(r"\begin{tabular}{l" + "c" * len(main_reps) + "}")
    lines.append(r"\toprule")
    header = "Experiment & " + " & ".join(
        REP_LABELS.get(r, r) for r in main_reps
    ) + r" \\"
    lines.append(header)
    lines.append(r"\midrule")

    for label, task, mode_key in row_labels:
        df = summaries.get(task)
        if df is None:
            continue
        vals = []
        for rep in main_reps:
            if mode_key is not None and e9_modes is not None:
                # Use per-mode E9 data
                mask = (e9_modes["rep"] == rep) & (e9_modes["mode"] == mode_key)
                mode_rows = e9_modes[mask]
                if len(mode_rows) == 0:
                    vals.append("—")
                    continue
                v = mode_rows["median_0.5"].iloc[0]
            else:
                row = df[df["rep"] == rep]
                if len(row) == 0:
                    vals.append("—")
                    continue
                v = row["median_0.5"].iloc[0]
            vals.append(_fmt(v, geo_only=rep in GEO_ONLY,
                            comp_only=rep in COMP_ONLY, task=task))
        lines.append(f"  {label} & " + " & ".join(vals) + r" \\")

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    return "\n".join(lines)


def generate_supp_latex(summaries: dict[str, pd.DataFrame],
                         e9_modes: pd.DataFrame | None = None) -> str:
    """Generate supplementary table with ALL reps.
    Uses e9_modes for per-mode E9 values if available."""
    all_reps_set = set()
    for task_df in summaries.values():
        all_reps_set.update(task_df["rep"].tolist())
    all_reps = [r for r in REP_ORDER if r in all_reps_set]
    for r in sorted(all_reps_set):
        if r not in all_reps:
            all_reps.append(r)

    row_labels = [
        ("E9 hydrostatic", "E9", "hydro"),
        ("E9 uniaxial", "E9", "uniaxial"),
        ("E9 shear", "E9", "shear"),
        ("E10 displacement", "E10", None),
        ("E11 single-element", "E11", None),
    ]

    lines = []
    lines.append(r"\begin{tabular}{l" + "c" * len(all_reps) + "}")
    lines.append(r"\toprule")
    header = "Experiment & " + " & ".join(
        REP_LABELS.get(r, r) for r in all_reps
    ) + r" \\"
    lines.append(header)
    lines.append(r"\midrule")

    for label, task, mode_key in row_labels:
        df = summaries.get(task)
        if df is None:
            continue
        vals = []
        for rep in all_reps:
            if mode_key is not None and e9_modes is not None:
                mask = (e9_modes["rep"] == rep) & (e9_modes["mode"] == mode_key)
                mode_rows = e9_modes[mask]
                if len(mode_rows) == 0:
                    vals.append("—")
                    continue
                v = mode_rows["median_0.5"].iloc[0]
            else:
                row = df[df["rep"] == rep]
                if len(row) == 0:
                    vals.append("—")
                    continue
                v = row["median_0.5"].iloc[0]
            vals.append(_fmt(v, geo_only=rep in GEO_ONLY,
                            comp_only=rep in COMP_ONLY, task=task))
        lines.append(f"  {label} & " + " & ".join(vals) + r" \\")

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    return "\n".join(lines)


def generate_e9_mode_split(task_dir: str, prefix: str) -> pd.DataFrame:
    """For E9, split by strain mode and compute per-rep median delta_total at x=0.5."""
    results_dir = BASE / task_dir / "results"
    rows = []
    if not results_dir.is_dir():
        return pd.DataFrame()
    for f in sorted(results_dir.iterdir()):
        if not f.name.startswith(f"{prefix}_results_") or not f.name.endswith(".csv"):
            continue
        rep = f.name.replace(f"{prefix}_results_", "").replace(".csv", "")
        rep = REP_ALIASES.get(rep, rep)
        df = pd.read_csv(f)
        col = _delta_col(df)
        mid = df[df["x"] == 0.5]
        if "mode" in mid.columns:
            for mode in mid["mode"].unique():
                sub = mid[mid["mode"] == mode]
                rows.append({
                    "rep": rep,
                    "mode": mode,
                    "median_0.5": sub[col].median(),
                    "p95_0.5": sub[col].quantile(0.95),
                    "n_paths": sub["path_id"].nunique(),
                })
        elif "strain_mode" in mid.columns:
            for mode in mid["strain_mode"].unique():
                sub = mid[mid["strain_mode"] == mode]
                rows.append({
                    "rep": rep,
                    "mode": mode,
                    "median_0.5": sub[col].median(),
                    "p95_0.5": sub[col].quantile(0.95),
                    "n_paths": sub["path_id"].nunique(),
                })
        else:
            # No mode column — try to infer from path_id or amplitude
            rows.append({
                "rep": rep,
                "mode": "all",
                "median_0.5": mid[col].median(),
                "p95_0.5": mid[col].quantile(0.95),
                "n_paths": mid["path_id"].nunique(),
            })
    return pd.DataFrame(rows)


def main():
    out_dir = BASE / "results"
    out_dir.mkdir(exist_ok=True)

    summaries = {}
    all_perx = []
    all_perblock = []

    for task_name, task_dir, prefix, modes in TASKS:
        print(f"Loading {task_name}...")
        dfs = load_task(task_name, task_dir, prefix)
        if not dfs:
            print(f"  WARNING: no results found in {task_dir}/results/")
            continue

        summary = build_summary(dfs, task_name)
        summaries[task_name] = summary
        print(f"  {len(summary)} representations found")

        perx = build_perx(dfs, task_name)
        all_perx.append(perx)

        perblock = build_perblock(dfs, task_name)
        all_perblock.append(perblock)

        # Print quick summary
        for _, row in summary.iterrows():
            rep = row["rep"]
            med = row["median_0.5"]
            p95 = row["p95_0.5"]
            tag = ""
            if rep in GEO_ONLY and task_name == "E11":
                tag = " [geo-only: N/A on chemistry]"
            elif rep in COMP_ONLY and task_name in ("E9", "E10"):
                tag = " [comp-only: N/A on structural]"
            print(f"    {rep:35s}  med={med:.4f}  p95={p95:.4f}{tag}")

    # Save CSVs
    all_summary = pd.concat(summaries.values(), ignore_index=True)
    all_summary.to_csv(out_dir / "linearity_summary.csv", index=False)
    print(f"\nWrote {out_dir / 'linearity_summary.csv'}")

    if all_perx:
        pd.concat(all_perx, ignore_index=True).to_csv(
            out_dir / "linearity_perx.csv", index=False
        )
        print(f"Wrote {out_dir / 'linearity_perx.csv'}")

    if all_perblock:
        pd.concat(all_perblock, ignore_index=True).to_csv(
            out_dir / "linearity_perblock.csv", index=False
        )
        print(f"Wrote {out_dir / 'linearity_perblock.csv'}")

    # E9 mode split
    e9_modes = generate_e9_mode_split("task_e9_strain", "e9_strain")
    if len(e9_modes) > 0:
        e9_modes.to_csv(out_dir / "linearity_e9_modes.csv", index=False)
        print(f"Wrote {out_dir / 'linearity_e9_modes.csv'}")
        print("\nE9 mode split:")
        for mode in e9_modes["mode"].unique():
            sub = e9_modes[e9_modes["mode"] == mode]
            print(f"  {mode}:")
            for _, row in sub.iterrows():
                print(f"    {row['rep']:35s}  med={row['median_0.5']:.4f}  p95={row['p95_0.5']:.4f}")

    # Generate LaTeX tables
    main_tex = generate_main_latex(summaries, e9_modes if len(e9_modes) > 0 else None)
    (out_dir / "linearity_table_main.tex").write_text(main_tex)
    print(f"\nWrote {out_dir / 'linearity_table_main.tex'}")

    supp_tex = generate_supp_latex(summaries, e9_modes if len(e9_modes) > 0 else None)
    (out_dir / "linearity_table_supp.tex").write_text(supp_tex)
    print(f"Wrote {out_dir / 'linearity_table_supp.tex'}")

    print("\nDone.")


if __name__ == "__main__":
    main()
