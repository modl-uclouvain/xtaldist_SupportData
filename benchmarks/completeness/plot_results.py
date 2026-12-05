#!/usr/bin/env python3
"""
E5 Completeness: generate plots for all tasks.

Reads result CSVs from task1, task2, task3 and produces publication-quality
figures in the respective results/ directories.

Usage:
    python plot_results.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

_HERE = Path(__file__).resolve().parent
E5_DIR = _HERE

plt.rcParams.update({
    "figure.dpi": 150,
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "legend.fontsize": 9,
    "lines.linewidth": 2,
    "lines.markersize": 5,
})

# Colour palette
COLORS = {
    "substitution": "#2196F3",
    "mattervial": "#FF5722",
    "synthetic": "#4CAF50",
    "real": "#9C27B0",
}
METHOD_COLORS = {
    "pca": "#2196F3",
    "jl": "#4CAF50",
    "jl_sparse": "#FF9800",
    "nmf": "#F44336",
    "full": "#9C27B0",
    "coherence": "#00BCD4",
}
CS_ORDER = ["cubic", "hexagonal", "trigonal", "tetragonal", "orthorhombic", "monoclinic", "triclinic"]


def _save(fig, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {path}")


def _safe_legend(ax, **kwargs):
    """ax.legend() that skips the call (and the associated matplotlib
    warning) when no labeled artists were plotted on this axis."""
    handles, labels = ax.get_legend_handles_labels()
    if handles:
        ax.legend(**kwargs)


# ──────────────────────────────────────────────────────────
# Task 1: Schiemann lattice recovery
# ──────────────────────────────────────────────────────────

def plot_task1():
    csv = E5_DIR / "task1_schiemann_recovery" / "results" / "task1_results.csv"
    if not csv.exists():
        print("  [skip] task1 results not found")
        return
    df = pd.read_csv(csv)
    out = E5_DIR / "task1_schiemann_recovery" / "results" / "plots"
    out.mkdir(parents=True, exist_ok=True)

    residuals = df["residual"].dropna()
    recovered = (residuals < 1e-2).sum()
    total = len(residuals)

    # 1a. Recovery rate by crystal system
    fig, ax = plt.subplots(figsize=(8, 4))
    cs_present = [c for c in CS_ORDER if c in df["crystal_system"].values]
    rates = []
    for cs in cs_present:
        sub = df[df["crystal_system"] == cs]
        r = (sub["residual"] < 1e-2).sum()
        rates.append(r / len(sub) * 100)
    bars = ax.bar(cs_present, rates, color="#2196F3", edgecolor="black", linewidth=0.5)
    for bar, rate in zip(bars, rates):
        ax.text(bar.get_x() + bar.get_width() / 2, rate + 0.05,
                f"{rate:.2f}%", ha="center", va="bottom", fontsize=8)
    ax.set_ylabel("Recovery rate (%)")
    ax.set_title(f"Task 1: Lattice recovery rate by crystal system\n({total} structures, {recovered} recovered)")
    ax.set_ylim(99.5, 100.05)
    ax.axhline(100, color="red", linestyle="--", alpha=0.5)
    _save(fig, out / "task1_recovery_by_cs.png")

    # 1b. Residual distribution (log scale)
    fig, ax = plt.subplots(figsize=(7, 4))
    good = residuals[residuals < 1e-2]
    bad = residuals[residuals >= 1e-2]
    ax.hist(np.log10(good + 1e-20), bins=60, color="#4CAF50", alpha=0.8, label=f"recovered (<1e-2)  n={len(good)}")
    if len(bad) > 0:
        ax.hist(np.log10(bad + 1e-20), bins=20, color="#F44336", alpha=0.8, label=f"failed (>=1e-2)  n={len(bad)}")
    ax.set_xlabel("log10(residual)")
    ax.set_ylabel("count")
    ax.set_title("Task 1: Residual distribution")
    _safe_legend(ax)
    _save(fig, out / "task1_residual_hist.png")

    # 1c. Residual vs anisotropy
    fig, ax = plt.subplots(figsize=(7, 4))
    aniso = df["anisotropy_ratio"].dropna()
    res = df.loc[aniso.index, "residual"]
    colors = np.where(res < 1e-2, "#4CAF50", "#F44336")
    ax.scatter(aniso, res, c=colors, s=8, alpha=0.4)
    ax.set_yscale("log")
    ax.set_xlabel("Anisotropy ratio (max/min axis)")
    ax.set_ylabel("Residual (L2)")
    ax.set_title("Task 1: Residual vs anisotropy ratio")
    ax.axhline(1e-2, color="red", linestyle="--", alpha=0.5, label="threshold")
    _safe_legend(ax)
    _save(fig, out / "task1_residual_vs_aniso.png")

    # 1d. Timing distribution
    fig, ax = plt.subplots(figsize=(7, 4))
    times = df["time_s"].dropna()
    ax.hist(times, bins=60, color="#2196F3", alpha=0.8)
    ax.set_xlabel("Time per structure (s)")
    ax.set_ylabel("count")
    ax.set_title(f"Task 1: Timing (median={times.median():.2f}s, mean={times.mean():.2f}s)")
    _save(fig, out / "task1_timing.png")

    # 1e. Retry usage
    if "retry_used" in df.columns:
        fig, ax = plt.subplots(figsize=(5, 4))
        retry_counts = df["retry_used"].value_counts()
        ax.bar(["no retry", "retry"], [retry_counts.get(False, 0), retry_counts.get(True, 0)],
               color=["#4CAF50", "#FF9800"], edgecolor="black", linewidth=0.5)
        ax.set_ylabel("count")
        ax.set_title("Task 1: Retry usage")
        for i, v in enumerate([retry_counts.get(False, 0), retry_counts.get(True, 0)]):
            ax.text(i, v + 50, str(v), ha="center", va="bottom")
        _save(fig, out / "task1_retry_usage.png")

    # 1f. Exceptions
    exc_csv = E5_DIR / "task1_schiemann_recovery" / "results" / "task1_exceptions.csv"
    if exc_csv.exists():
        exc = pd.read_csv(exc_csv)
        fig, ax = plt.subplots(figsize=(8, 4))
        mids = [m.replace("alex<agm", "…") for m in exc["material_id"]]
        res_vals = exc["residual"].values
        strategies = exc["best_strategy"].values
        colors = [COLORS.get("synthetic", "#4CAF50") if r < 1e-6 else "#FF9800" for r in res_vals]
        ax.barh(range(len(mids)), np.log10(res_vals + 1e-20), color=colors, edgecolor="black", linewidth=0.5)
        ax.set_yticks(range(len(mids)))
        ax.set_yticklabels([f"{m} ({s})" for m, s in zip(mids, strategies)], fontsize=8)
        ax.set_xlabel("log10(residual)")
        ax.set_title("Task 1: Exceptions — residual by strategy")
        ax.axvline(-6, color="red", linestyle="--", alpha=0.5, label="1e-6")
        ax.axvline(-2, color="orange", linestyle="--", alpha=0.5, label="1e-2")
        ax.legend()
        _save(fig, out / "task1_exceptions.png")


# ──────────────────────────────────────────────────────────
# Task 2: Density-atom-count relation
# ──────────────────────────────────────────────────────────

def plot_task2():
    csv = E5_DIR / "task2_density_atom_count" / "results" / "task2_results.csv"
    if not csv.exists():
        print("  [skip] task2 results not found")
        return
    df = pd.read_csv(csv)
    out = E5_DIR / "task2_density_atom_count" / "results" / "plots"
    out.mkdir(parents=True, exist_ok=True)

    # 2a. (AMD_lat/AMD)^3 vs k — convergence to n
    k_cols = [c for c in df.columns if c.startswith("ratio_k")]
    if k_cols:
        fig, ax = plt.subplots(figsize=(8, 5))
        sample = df.sample(min(500, len(df)), random_state=42)
        for _, row in sample.iterrows():
            vals = [row[c] for c in k_cols]
            ks = [int(c.replace("ratio_k", "")) for c in k_cols]
            n_true = row.get("n_atoms", np.nan)
            ax.plot(ks, vals, alpha=0.15, color="#2196F3", linewidth=0.5)
        # Median line
        medians = [df[c].median() for c in k_cols]
        ax.plot(ks, medians, color="#F44336", linewidth=2, label="median")
        if "n_atoms" in df.columns and not df["n_atoms"].isna().all():
            ax.axhline(df["n_atoms"].median(), color="green", linestyle="--", alpha=0.7, label=f"median n={df['n_atoms'].median():.0f}")
        ax.set_xlabel("k (AMD shell)")
        ax.set_ylabel("(AMD_lat / AMD)^3")
        ax.set_title("Task 2: Ratio convergence to atom count n")
        _safe_legend(ax)
        _save(fig, out / "task2_ratio_convergence.png")

    # 2b. Volume ratio vs n
    if "vol_ratio" in df.columns and "n_atoms" in df.columns:
        fig, ax = plt.subplots(figsize=(7, 5))
        valid = df.dropna(subset=["vol_ratio", "n_atoms"])
        ax.scatter(valid["n_atoms"], valid["vol_ratio"], s=5, alpha=0.3, color="#2196F3")
        lim = max(valid["n_atoms"].max(), valid["vol_ratio"].max()) + 1
        ax.plot([0, lim], [0, lim], "r--", alpha=0.5, label="y=x")
        ax.set_xlabel("True n (atoms in primitive cell)")
        ax.set_ylabel("V_cell / V_prim_lattice")
        ax.set_title("Task 2: Volume ratio vs true atom count")
        _safe_legend(ax)
        _save(fig, out / "task2_vol_ratio.png")

    # 2c. Ratio error at selected k values
    if k_cols:
        fig, ax = plt.subplots(figsize=(8, 4))
        selected_ks = [10, 50, 100, 500, 1000]
        for k in selected_ks:
            col = f"ratio_k{k}"
            if col in df.columns and "n_atoms" in df.columns:
                err = (df[col] - df["n_atoms"]).abs()
                ax.hist(err, bins=50, alpha=0.5, label=f"k={k} (med={err.median():.2f})")
        ax.set_xlabel("|ratio - n|")
        ax.set_ylabel("count")
        ax.set_title("Task 2: Ratio error at selected k values")
        _safe_legend(ax)
        _save(fig, out / "task2_ratio_error.png")


# ──────────────────────────────────────────────────────────
# Task 3: Composition injectivity
# ──────────────────────────────────────────────────────────

def plot_task3():
    out = E5_DIR / "task3_composition_injectivity" / "results" / "plots"
    out.mkdir(parents=True, exist_ok=True)

    # 3c: Compression sweep
    csv3c = E5_DIR / "task3_composition_injectivity" / "results" / "task3c_compression_sweep.csv"
    if csv3c.exists():
        df = pd.read_csv(csv3c)
        df = df[df["error"].isna() if "error" in df.columns else slice(None)]
        df["dim_num"] = pd.to_numeric(df["dim"], errors="coerce")

        # 3c-1. Exact recovery rate vs dim, by embedding & method
        for source in ["synthetic", "real"]:
            fig, ax = plt.subplots(figsize=(9, 5))
            for emb in ["substitution", "mattervial"]:
                for method in ["pca", "jl", "jl_sparse", "nmf"]:
                    sub = df[(df["embedding"] == emb) & (df["method"] == method) &
                             (df["formula_source"] == source) & df["dim_num"].notna()]
                    if sub.empty:
                        continue
                    sub = sub.sort_values("dim_num")
                    label = f"{emb}/{method}"
                    ax.plot(sub["dim_num"], sub["exact_recovery_rate"],
                            marker="o", color=METHOD_COLORS.get(method, "gray"),
                            label=label, alpha=0.8)
            ax.set_xlabel("Compressed dimension")
            ax.set_ylabel("Exact recovery rate")
            ax.set_title(f"Task 3c: Recovery rate vs dimension ({source})")
            ax.set_ylim(-0.02, 1.05)
            ax.axhline(1.0, color="red", linestyle="--", alpha=0.3)
            ax.legend(ncol=2)
            ax.grid(alpha=0.3)
            _save(fig, out / f"task3c_recovery_vs_dim_{source}.png")

        # 3c-2. Method comparison at selected dims
        for emb in ["substitution", "mattervial"]:
            fig, ax = plt.subplots(figsize=(8, 5))
            for method in ["pca", "jl", "jl_sparse", "nmf"]:
                for source in ["synthetic", "real"]:
                    sub = df[(df["embedding"] == emb) & (df["method"] == method) &
                             (df["formula_source"] == source) & df["dim_num"].notna()]
                    if sub.empty:
                        continue
                    sub = sub.sort_values("dim_num")
                    ls = "--" if source == "real" else "-"
                    ax.plot(sub["dim_num"], sub["exact_recovery_rate"],
                            marker="o", linestyle=ls,
                            color=METHOD_COLORS.get(method, "gray"),
                            label=f"{method} ({source})", alpha=0.8)
            ax.set_xlabel("Compressed dimension")
            ax.set_ylabel("Exact recovery rate")
            ax.set_title(f"Task 3c: {emb} — method comparison")
            ax.set_ylim(-0.02, 1.05)
            ax.axhline(1.0, color="red", linestyle="--", alpha=0.3)
            ax.legend(ncol=2)
            ax.grid(alpha=0.3)
            _save(fig, out / f"task3c_method_comparison_{emb}.png")

        # 3c-3. Mean error vs dim
        for emb in ["substitution", "mattervial"]:
            fig, ax = plt.subplots(figsize=(8, 5))
            for method in ["pca", "jl", "jl_sparse", "nmf"]:
                sub = df[(df["embedding"] == emb) & (df["method"] == method) &
                         (df["formula_source"] == "synthetic") & df["dim_num"].notna()]
                if sub.empty:
                    continue
                sub = sub.sort_values("dim_num")
                ax.plot(sub["dim_num"], sub["mean_max_abs_error"],
                        marker="s", color=METHOD_COLORS.get(method, "gray"),
                        label=method, alpha=0.8)
            ax.set_xlabel("Compressed dimension")
            ax.set_ylabel("Mean max abs error")
            ax.set_title(f"Task 3c: {emb} — recovery error vs dimension (synthetic)")
            ax.set_yscale("log")
            ax.legend()
            ax.grid(alpha=0.3)
            _save(fig, out / f"task3c_error_vs_dim_{emb}.png")

    # 3d: Coherence-optimized projection
    csv3d = E5_DIR / "task3_composition_injectivity" / "results" / "task3d_coherence.csv"
    if csv3d.exists():
        df = pd.read_csv(csv3d)

        # 3d-1. Coherence vs k
        fig, ax = plt.subplots(figsize=(8, 5))
        for emb in ["substitution", "mattervial"]:
            sub = df[(df["embedding"] == emb) & (df["subset"] == "all")]
            if sub.empty:
                continue
            sub = sub.sort_values("k")
            ax.plot(sub["k"], sub["coherence"], marker="o", color=COLORS.get(emb, "gray"),
                    label=f"{emb} (optimized)")
            ax.plot(sub["k"], sub["pca_coherence"], marker="x", linestyle="--",
                    color=COLORS.get(emb, "gray"), alpha=0.5, label=f"{emb} (PCA baseline)")
        ax.set_xlabel("k (compressed dimension)")
        ax.set_ylabel("Coherence (max |cos θ|)")
        ax.set_title("Task 3d: Coherence vs dimension")
        _safe_legend(ax)
        ax.grid(alpha=0.3)
        _save(fig, out / "task3d_coherence_vs_k.png")

        # 3d-2. Recovery rate vs k (coherence vs PCA)
        fig, ax = plt.subplots(figsize=(8, 5))
        for emb in ["substitution", "mattervial"]:
            sub = df[(df["embedding"] == emb) & (df["subset"] == "all")]
            if sub.empty:
                continue
            sub = sub.sort_values("k")
            ax.plot(sub["k"], sub["exact_recovery_rate"], marker="o",
                    color=COLORS.get(emb, "gray"), label=f"{emb} (coherence-optimized)")
        # Add PCA baseline from 3c
        if csv3c.exists():
            df3c = pd.read_csv(csv3c)
            df3c["dim_num"] = pd.to_numeric(df3c["dim"], errors="coerce")
            for emb in ["substitution", "mattervial"]:
                pca = df3c[(df3c["embedding"] == emb) & (df3c["method"] == "pca") &
                           (df3c["formula_source"] == "synthetic") & df3c["dim_num"].notna()]
                if not pca.empty:
                    pca = pca.sort_values("dim_num")
                    ax.plot(pca["dim_num"], pca["exact_recovery_rate"], marker="x",
                            linestyle="--", color=COLORS.get(emb, "gray"), alpha=0.5,
                            label=f"{emb} (PCA)")
        ax.set_xlabel("k (compressed dimension)")
        ax.set_ylabel("Exact recovery rate")
        ax.set_title("Task 3d: Recovery rate — coherence-optimized vs PCA")
        ax.set_ylim(-0.02, 1.05)
        ax.axhline(1.0, color="red", linestyle="--", alpha=0.3)
        _safe_legend(ax)
        ax.grid(alpha=0.3)
        _save(fig, out / "task3d_recovery_vs_k.png")

        # 3d-3. Recovery by formula type
        fig, ax = plt.subplots(figsize=(9, 5))
        ftypes = ["binary", "ternary", "quaternary", "pentanary", "senary"]
        for emb in ["substitution", "mattervial"]:
            for ft in ftypes:
                sub = df[(df["embedding"] == emb) & (df["subset"] == ft)]
                if sub.empty:
                    continue
                sub = sub.sort_values("k")
                ax.plot(sub["k"], sub["exact_recovery_rate"], marker="o", markersize=4,
                        alpha=0.7, label=f"{emb}/{ft}")
        ax.set_xlabel("k (compressed dimension)")
        ax.set_ylabel("Exact recovery rate")
        ax.set_title("Task 3d: Recovery rate by formula type")
        ax.set_ylim(-0.02, 1.05)
        ax.axhline(1.0, color="red", linestyle="--", alpha=0.3)
        ax.legend(ncol=2, fontsize=8)
        ax.grid(alpha=0.3)
        _save(fig, out / "task3d_recovery_by_type.png")


# ──────────────────────────────────────────────────────────
# Task 4: Vacancy/disorder composition recovery
# ──────────────────────────────────────────────────────────

def plot_task4():
    csv = E5_DIR / "task4_vacancy_retrieval" / "results" / "task4_results.csv"
    if not csv.exists():
        print("  [skip] task4 results not found")
        return
    df = pd.read_csv(csv)
    out = E5_DIR / "task4_vacancy_retrieval" / "results" / "plots"
    out.mkdir(parents=True, exist_ok=True)

    df["dim_num"] = pd.to_numeric(df["dim"], errors="coerce")
    df["vacancy_fraction"] = pd.to_numeric(df["vacancy_fraction"], errors="coerce")

    # 4a. Exact recovery rate vs vacancy fraction, by embedding & method
    for emb in ["substitution", "mattervial"]:
        fig, ax = plt.subplots(figsize=(9, 5))
        for method in ["pca", "jl", "jl_sparse", "nmf", "coherence", "full"]:
            sub = df[(df["embedding"] == emb) & (df["method"] == method)]
            if sub.empty:
                continue
            # Average across dims for this method (or use full)
            if method == "full":
                sub = sub.sort_values("vacancy_fraction")
                ax.plot(sub["vacancy_fraction"], sub["exact_recovery_rate"],
                        marker="o", color=METHOD_COLORS.get(method, "gray"),
                        label=method, linewidth=2)
            else:
                # Best dim per vacancy fraction
                best = sub.loc[sub.groupby("vacancy_fraction")["exact_recovery_rate"].idxmax()]
                best = best.sort_values("vacancy_fraction")
                ax.plot(best["vacancy_fraction"], best["exact_recovery_rate"],
                        marker="o", color=METHOD_COLORS.get(method, "gray"),
                        label=f"{method} (best dim)", alpha=0.8)
        ax.set_xlabel("Vacancy fraction")
        ax.set_ylabel("Exact recovery rate")
        ax.set_title(f"Task 4: {emb} — recovery vs vacancy fraction")
        ax.set_ylim(-0.02, 1.05)
        ax.axhline(1.0, color="red", linestyle="--", alpha=0.3)
        _safe_legend(ax)
        ax.grid(alpha=0.3)
        _save(fig, out / f"task4_recovery_vs_vacancy_{emb}.png")

    # 4b. Method comparison at fixed dim=50 (or full)
    for emb in ["substitution", "mattervial"]:
        fig, ax = plt.subplots(figsize=(9, 5))
        for method in ["pca", "jl", "jl_sparse", "nmf", "coherence"]:
            sub = df[(df["embedding"] == emb) & (df["method"] == method) &
                     (df["dim_num"] == 50)]
            if sub.empty:
                # Try dim=25 as fallback
                sub = df[(df["embedding"] == emb) & (df["method"] == method) &
                         (df["dim_num"] == 25)]
            if sub.empty:
                continue
            sub = sub.sort_values("vacancy_fraction")
            ax.plot(sub["vacancy_fraction"], sub["exact_recovery_rate"],
                    marker="o", color=METHOD_COLORS.get(method, "gray"),
                    label=method, alpha=0.8)
        # Add full
        full = df[(df["embedding"] == emb) & (df["method"] == "full")]
        if not full.empty:
            full = full.sort_values("vacancy_fraction")
            ax.plot(full["vacancy_fraction"], full["exact_recovery_rate"],
                    marker="s", color=METHOD_COLORS.get("full", "gray"),
                    label="full", linewidth=2)
        ax.set_xlabel("Vacancy fraction")
        ax.set_ylabel("Exact recovery rate")
        ax.set_title(f"Task 4: {emb} — method comparison at dim=50")
        ax.set_ylim(-0.02, 1.05)
        ax.axhline(1.0, color="red", linestyle="--", alpha=0.3)
        _safe_legend(ax)
        ax.grid(alpha=0.3)
        _save(fig, out / f"task4_method_comparison_{emb}.png")

    # 4c. Recovery vs dim for selected vacancy fractions
    for emb in ["substitution", "mattervial"]:
        for vf in [0.05, 0.15, 0.30]:
            fig, ax = plt.subplots(figsize=(8, 5))
            for method in ["pca", "jl", "jl_sparse", "nmf", "coherence"]:
                sub = df[(df["embedding"] == emb) & (df["method"] == method) &
                         (df["vacancy_fraction"] == vf) & df["dim_num"].notna()]
                if sub.empty:
                    continue
                sub = sub.sort_values("dim_num")
                ax.plot(sub["dim_num"], sub["exact_recovery_rate"],
                        marker="o", color=METHOD_COLORS.get(method, "gray"),
                        label=method, alpha=0.8)
            ax.set_xlabel("Compressed dimension")
            ax.set_ylabel("Exact recovery rate")
            ax.set_title(f"Task 4: {emb} — recovery vs dim (vf={vf})")
            ax.set_ylim(-0.02, 1.05)
            ax.axhline(1.0, color="red", linestyle="--", alpha=0.3)
            _safe_legend(ax)
            ax.grid(alpha=0.3)
            _save(fig, out / f"task4_recovery_vs_dim_{emb}_vf{vf}.png")

    # 4d. Per-formula-type breakdown (at best config)
    ftype_cols = [c for c in df.columns if c.endswith("_exact_rate") and c.startswith(("binary", "ternary", "quaternary", "pentanary", "senary"))]
    if ftype_cols:
        for emb in ["substitution", "mattervial"]:
            fig, ax = plt.subplots(figsize=(9, 5))
            # Use full-d or coherence as the best case
            sub = df[(df["embedding"] == emb) & (df["method"] == "full")]
            if sub.empty:
                sub = df[(df["embedding"] == emb) & (df["method"] == "coherence") & (df["dim_num"] == 50)]
            if sub.empty:
                continue
            sub = sub.sort_values("vacancy_fraction")
            for col, ft in zip(ftype_cols, [c.replace("_exact_rate", "") for c in ftype_cols]):
                if col in sub.columns:
                    vals = sub[col].values
                    ax.plot(sub["vacancy_fraction"], vals, marker="o", markersize=4,
                            alpha=0.7, label=ft)
            ax.set_xlabel("Vacancy fraction")
            ax.set_ylabel("Exact recovery rate")
            ax.set_title(f"Task 4: {emb} — recovery by formula type (full-d)")
            ax.set_ylim(-0.02, 1.05)
            ax.axhline(1.0, color="red", linestyle="--", alpha=0.3)
            _safe_legend(ax)
            ax.grid(alpha=0.3)
            _save(fig, out / f"task4_recovery_by_type_{emb}.png")

    # 4e. Mean error vs vacancy fraction
    for emb in ["substitution", "mattervial"]:
        fig, ax = plt.subplots(figsize=(8, 5))
        for method in ["pca", "jl", "nmf", "coherence", "full"]:
            sub = df[(df["embedding"] == emb) & (df["method"] == method)]
            if sub.empty:
                continue
            if method != "full":
                best = sub.loc[sub.groupby("vacancy_fraction")["mean_max_abs_error"].idxmin()]
                best = best.sort_values("vacancy_fraction")
                ax.plot(best["vacancy_fraction"], best["mean_max_abs_error"],
                        marker="o", color=METHOD_COLORS.get(method, "gray"),
                        label=f"{method} (best dim)", alpha=0.8)
            else:
                sub = sub.sort_values("vacancy_fraction")
                ax.plot(sub["vacancy_fraction"], sub["mean_max_abs_error"],
                        marker="s", color=METHOD_COLORS.get(method, "gray"),
                        label=method, linewidth=2)
        ax.set_xlabel("Vacancy fraction")
        ax.set_ylabel("Mean max abs error")
        ax.set_title(f"Task 4: {emb} — error vs vacancy fraction")
        ax.set_yscale("log")
        _safe_legend(ax)
        ax.grid(alpha=0.3)
        _save(fig, out / f"task4_error_vs_vacancy_{emb}.png")


# ──────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────

def main():
    print("=== E5 Completeness: generating plots ===")
    print("\n--- Task 1: Schiemann lattice recovery ---")
    plot_task1()
    print("\n--- Task 2: Density-atom-count relation ---")
    plot_task2()
    print("\n--- Task 3: Composition injectivity ---")
    plot_task3()
    print("\n--- Task 4: Vacancy/disorder recovery ---")
    plot_task4()
    print("\nDone.")


if __name__ == "__main__":
    main()
