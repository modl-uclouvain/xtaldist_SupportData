#!/usr/bin/env python3
"""
Phase 3 – xtaldist Geometry-Aware Assessment
=============================================
Tests whether the full xtaldist AMD metric (geometry + chemistry) better
captures property differences than the "bag-of-atoms" compositional proxy.

The key question: do structures that are **close in xtaldist space** also
have **similar band gaps and thermodynamic stability**?

Method:
  1. Draw a balanced sample (metals vs non-metals).
  2. Parse crystal structures from parquet structure_json.
  3. Compute the AMD distance matrix using the MatterVial Global embeddings.
  4. Compute the "bag-of-atoms" distance matrix (mean elemental vector) for comparison.
  5. Compute property difference matrices: |ΔBandGap|, |Δe_above_hull|.
  6. Run Mantel test (Spearman + Pearson) correlating structural distance vs |ΔProperty|.
  7. Plot scatter + heatmap comparisons.

Usage:
    python phase3_xtaldist_assessment.py [--n-per-class 75] [--k-amd 50]
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

_HERE = Path(__file__).parent
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_HERE.parent / "xtaldist-dev" / "src"))

from utils.embedding_utils import load_embeddings_h5
from utils.plotting_utils import _save_figure_multi_format

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s",
                    stream=sys.stdout)
logger = logging.getLogger(__name__)

BASE = Path(__file__).parent.parent
DEFAULT_PARQUET_DIR = BASE / "alexandria_parquet"
DEFAULT_OUTPUT_DIR  = _HERE / "elemental_embeddings"
DEFAULT_FIGURES_DIR = _HERE / "figures"


# ── Balanced sampling with structure_json ─────────────────────────────────────

def sample_balanced_with_structures(
    parquet_dir: Path,
    n_per_class: int = 75,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Sample equal numbers of metals and non-metals, requiring structure_json to be valid.
    Returns DataFrame with mat_id, formula, band_gap_ind, e_above_hull, elements, structure_json.
    """
    rng = np.random.default_rng(seed)
    parquets = sorted(parquet_dir.glob("alexandria_*.parquet"))

    metals, non_metals = [], []
    for f in parquets:
        try:
            df = pd.read_parquet(
                f, columns=["mat_id", "formula", "band_gap_ind", "e_above_hull",
                             "elements", "structure_json"],
            )
        except Exception as e:
            logger.warning("Skipping %s: %s", f.name, e)
            continue

        df = df[df["structure_json"].notna()]
        metals.append(df[df["band_gap_ind"] <= 0.01])
        non_metals.append(df[df["band_gap_ind"] > 0.01])

    metals_all    = pd.concat(metals,     ignore_index=True)
    nonmetals_all = pd.concat(non_metals, ignore_index=True)

    n = min(n_per_class, len(metals_all), len(nonmetals_all))
    df_bal = pd.concat([
        metals_all.sample(n=n, random_state=seed),
        nonmetals_all.sample(n=n, random_state=seed),
    ], ignore_index=True)

    logger.info("Balanced sample: %d metals + %d non-metals = %d structures", n, n, len(df_bal))
    return df_bal


# ── Structure parsing ─────────────────────────────────────────────────────────

def parse_structures(df: pd.DataFrame) -> tuple[list, list[str]]:
    """Parse structure_json column into pymatgen Structure objects."""
    from pymatgen.core import Structure

    structs, valid_ids = [], []
    for _, row in df.iterrows():
        try:
            s = Structure.from_dict(json.loads(row["structure_json"]))
            structs.append(s)
            valid_ids.append(row["mat_id"])
        except Exception as e:
            logger.debug("Failed to parse %s: %s", row["mat_id"], e)

    logger.info("Parsed %d/%d structures successfully", len(structs), len(df))
    return structs, valid_ids


# ── AMD distance matrix using custom embeddings ───────────────────────────────

def compute_amd_matrix(
    structures: list,
    emb_dict: dict[str, np.ndarray],
    k: int = 50,
    w_chem: float = 0.5,
) -> np.ndarray:
    """
    Compute pairwise AMD L∞ distance matrix using the provided elemental embeddings.
    Replicates xtaldist.distance_matrix but injects our MatterVial H5 embeddings.
    """
    from xtaldist.amd import compute_amd, amd_distance
    from xtaldist.augmented import build_augmented
    from xtaldist.io import standardize, structure_site_embeddings

    n = len(structures)
    amds = []
    failed = []

    for i, s in enumerate(structures):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                s_std = standardize(s)
            site_emb = structure_site_embeddings(s_std, emb_dict)
            aug = build_augmented(s_std.cart_coords, site_emb, w_chem)
            amd_vec = compute_amd(s_std, aug, k, w_chem=w_chem)
            amds.append(amd_vec)
        except Exception as e:
            logger.warning("AMD failed for structure %d: %s", i, e)
            amds.append(None)
            failed.append(i)

    # Build distance matrix (skip failed structures — set to NaN row/col)
    D = np.full((n, n), np.nan)
    valid_idx = [i for i in range(n) if amds[i] is not None]
    for ii, i in enumerate(valid_idx):
        for jj, j in enumerate(valid_idx):
            if i == j:
                D[i, j] = 0.0
            elif i < j:
                d = amd_distance(amds[i], amds[j])
                D[i, j] = d
                D[j, i] = d

    logger.info("AMD matrix: %d/%d structures computed (%d failed)", len(valid_idx), n, len(failed))
    return D, valid_idx


# ── Bag-of-atoms distance matrix ─────────────────────────────────────────────

def compute_boa_matrix(
    mat_ids: list[str],
    df: pd.DataFrame,
    emb_dict: dict[str, np.ndarray],
) -> tuple[np.ndarray, list[int]]:
    """
    Mean-elemental-vector (bag-of-atoms) pairwise L2 distance matrix.
    """
    id_to_elements = {}
    for _, row in df.iterrows():
        els = row["elements"]
        if isinstance(els, str):
            try:
                els = json.loads(els)
            except Exception:
                els = els.split(",")
        id_to_elements[row["mat_id"]] = els

    vecs = []
    valid_idx = []
    for i, mid in enumerate(mat_ids):
        els = id_to_elements.get(mid, [])
        ev = [emb_dict[e] for e in els if e in emb_dict]
        if ev:
            vecs.append(np.mean(ev, axis=0))
            valid_idx.append(i)
        else:
            vecs.append(None)

    n = len(mat_ids)
    D = np.full((n, n), np.nan)
    vi = [i for i in range(n) if vecs[i] is not None]
    for i in vi:
        for j in vi:
            if i <= j:
                d = float(np.linalg.norm(vecs[i] - vecs[j]))
                D[i, j] = d
                D[j, i] = d

    return D, vi


# ── Property difference matrices ─────────────────────────────────────────────

def property_diff_matrix(values: np.ndarray) -> np.ndarray:
    """Compute |P_i - P_j| for all pairs."""
    return np.abs(values[:, None] - values[None, :])


# ── Mantel test (upper-triangle correlation) ──────────────────────────────────

def mantel_test(D_struct: np.ndarray, D_prop: np.ndarray, valid_idx: list[int]) -> dict:
    """
    Pearson and Spearman correlation of upper triangle of two distance matrices,
    restricted to valid_idx.
    """
    from scipy.stats import pearsonr, spearmanr

    idx = np.array(valid_idx)
    D_s = D_struct[np.ix_(idx, idx)]
    D_p = D_prop[np.ix_(idx, idx)]

    # Upper triangle (exclude diagonal)
    mask = np.triu(np.ones_like(D_s, dtype=bool), k=1)
    x = D_s[mask]
    y = D_p[mask]

    # Drop any NaN pairs
    finite = np.isfinite(x) & np.isfinite(y)
    x, y = x[finite], y[finite]

    if len(x) < 10:
        return {"n_pairs": int(len(x)), "pearson_r": None, "pearson_p": None,
                "spearman_r": None, "spearman_p": None}

    pr, pp = pearsonr(x, y)
    sr, sp = spearmanr(x, y)
    logger.info("  Mantel: n=%d  Pearson r=%.4f (p=%.2e)  Spearman r=%.4f (p=%.2e)",
                len(x), pr, pp, sr, sp)
    return {
        "n_pairs": int(len(x)),
        "pearson_r": float(pr), "pearson_p": float(pp),
        "spearman_r": float(sr), "spearman_p": float(sp),
    }


# ── Plots ─────────────────────────────────────────────────────────────────────

def plot_distance_vs_property(
    D_struct: np.ndarray,
    D_prop: np.ndarray,
    valid_idx: list[int],
    xlabel: str,
    ylabel: str,
    title: str,
    save_path: Path,
    mantel: dict,
):
    """Scatter plot: structural distance vs property difference."""
    idx = np.array(valid_idx)
    D_s = D_struct[np.ix_(idx, idx)]
    D_p = D_prop[np.ix_(idx, idx)]
    mask = np.triu(np.ones_like(D_s, dtype=bool), k=1)
    x = D_s[mask]
    y = D_p[mask]
    finite = np.isfinite(x) & np.isfinite(y)
    x, y = x[finite], y[finite]

    fig, ax = plt.subplots(figsize=(8, 7))
    ax.scatter(x, y, alpha=0.15, s=8, c="#1f77b4", rasterized=True)

    # Regression line
    try:
        from scipy.stats import linregress
        slope, intercept, *_ = linregress(x, y)
        xr = np.linspace(x.min(), x.max(), 200)
        ax.plot(xr, slope * xr + intercept, color="#d62728", linewidth=2, linestyle="--",
                label=f"Linear fit (slope={slope:.3f})")
    except Exception:
        pass

    r_label = f"Pearson r = {mantel.get('pearson_r', float('nan')):.3f}\n"
    r_label += f"Spearman ρ = {mantel.get('spearman_r', float('nan')):.3f}\n"
    r_label += f"n = {mantel.get('n_pairs', 0):,} pairs"
    ax.text(0.97, 0.97, r_label, transform=ax.transAxes, ha="right", va="top",
            fontsize=11, bbox=dict(boxstyle="round,pad=0.4", facecolor="lightyellow", alpha=0.9))

    ax.set_xlabel(xlabel, fontsize=13, fontweight="bold")
    ax.set_ylabel(ylabel, fontsize=13, fontweight="bold")
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    _save_figure_multi_format(fig, save_path)
    plt.close(fig)


def plot_property_sorted_heatmap(
    D_struct: np.ndarray,
    prop_values: np.ndarray,
    valid_idx: list[int],
    prop_name: str,
    save_path: Path,
):
    """Heatmap of AMD distances, structures sorted by property value."""
    idx = np.array(valid_idx)
    D_sub = D_struct[np.ix_(idx, idx)]
    pv = prop_values[idx]

    # Sort by property
    sort_order = np.argsort(pv)
    D_sorted = D_sub[np.ix_(sort_order, sort_order)]

    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(D_sorted, aspect="auto", cmap="viridis", interpolation="nearest")
    plt.colorbar(im, ax=ax, label="AMD L∞ distance")
    ax.set_title(f"AMD Distance Matrix (sorted by {prop_name})\n"
                 f"Block structure = property cluster separation", fontsize=12, fontweight="bold")
    ax.set_xlabel(f"Structure index (sorted by {prop_name})", fontsize=11)
    ax.set_ylabel(f"Structure index (sorted by {prop_name})", fontsize=11)
    plt.tight_layout()
    _save_figure_multi_format(fig, save_path)
    plt.close(fig)


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Phase 3 – xtaldist geometry-aware assessment")
    parser.add_argument("--parquet-dir",  type=Path, default=DEFAULT_PARQUET_DIR)
    parser.add_argument("--output-dir",   type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--figures-dir",  type=Path, default=DEFAULT_FIGURES_DIR)
    parser.add_argument("--n-per-class",  type=int,  default=75,
                        help="Structures per class (metal / non-metal) for balanced sample")
    parser.add_argument("--k-amd",        type=int,  default=50,
                        help="Number of AMD nearest neighbours (default 50)")
    parser.add_argument("--w-chem",       type=float, default=0.5,
                        help="Chemical weight w_chem in [0,1] (default 0.5)")
    args = parser.parse_args()

    args.figures_dir.mkdir(parents=True, exist_ok=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # ── Load embeddings ───────────────────────────────────────────────────────
    global_h5 = args.output_dir / "global_mean_embeddings.h5"
    if not global_h5.exists():
        logger.error("Global embeddings not found at %s", global_h5)
        sys.exit(1)

    logger.info("Loading MatterVial Global embeddings from %s", global_h5)
    emb_dict = load_embeddings_h5(global_h5)

    # ── Sample structures ─────────────────────────────────────────────────────
    df = sample_balanced_with_structures(args.parquet_dir, n_per_class=args.n_per_class)

    # ── Parse pymatgen structures ─────────────────────────────────────────────
    logger.info("Parsing crystal structures ...")
    structures, valid_mat_ids = parse_structures(df)

    if len(structures) < 10:
        logger.error("Too few structures parsed (%d). Exiting.", len(structures))
        sys.exit(1)

    # Align properties to parsed structures
    df_idx = df.set_index("mat_id")
    bg_all    = np.array([df_idx.loc[mid, "band_gap_ind"]  if mid in df_idx.index else np.nan
                          for mid in valid_mat_ids])
    ehull_all = np.array([df_idx.loc[mid, "e_above_hull"]  if mid in df_idx.index else np.nan
                          for mid in valid_mat_ids])
    is_metal  = (bg_all <= 0.01)

    n = len(valid_mat_ids)
    logger.info("Working with %d structures (%d metals, %d non-metals)",
                n, int(is_metal.sum()), int((~is_metal).sum()))

    # ── Compute AMD distance matrix ───────────────────────────────────────────
    logger.info("Computing AMD distance matrix (k=%d, w_chem=%.2f) — this may take ~15-30 min ...",
                args.k_amd, args.w_chem)
    D_amd, amd_valid = compute_amd_matrix(structures, emb_dict, k=args.k_amd, w_chem=args.w_chem)
    logger.info("AMD matrix complete.")

    # ── Bag-of-atoms distance matrix ─────────────────────────────────────────
    logger.info("Computing bag-of-atoms distance matrix ...")
    D_boa, boa_valid = compute_boa_matrix(valid_mat_ids, df, emb_dict)

    # ── Property difference matrices ─────────────────────────────────────────
    D_bg    = property_diff_matrix(bg_all)
    D_ehull = property_diff_matrix(ehull_all)

    # ── Mantel tests ─────────────────────────────────────────────────────────
    logger.info("=== Mantel tests: AMD vs properties ===")
    mantel_results = {}

    logger.info("AMD vs |ΔBandGap|:")
    mantel_results["amd_vs_bandgap"] = mantel_test(D_amd, D_bg, amd_valid)

    logger.info("AMD vs |Δe_above_hull|:")
    mantel_results["amd_vs_ehull"] = mantel_test(D_amd, D_ehull, amd_valid)

    logger.info("=== Mantel tests: BagOfAtoms vs properties ===")
    logger.info("BoA vs |ΔBandGap|:")
    mantel_results["boa_vs_bandgap"] = mantel_test(D_boa, D_bg, boa_valid)

    logger.info("BoA vs |Δe_above_hull|:")
    mantel_results["boa_vs_ehull"] = mantel_test(D_boa, D_ehull, boa_valid)

    # Save JSON
    out_json = args.figures_dir / "phase3_xtaldist_mantel.json"
    with open(out_json, "w") as f:
        json.dump(mantel_results, f, indent=2)
    logger.info("Mantel results saved to %s", out_json)

    # ── Scatter plots ─────────────────────────────────────────────────────────
    logger.info("Generating plots ...")

    plot_distance_vs_property(
        D_amd, D_bg, amd_valid,
        xlabel="xtaldist AMD L∞ distance",
        ylabel="|ΔBand Gap| (eV)",
        title="AMD Distance vs Band Gap Difference\n(geometry + chemistry — balanced sample)",
        save_path=args.figures_dir / "phase3_amd_vs_bandgap",
        mantel=mantel_results["amd_vs_bandgap"],
    )

    plot_distance_vs_property(
        D_amd, D_ehull, amd_valid,
        xlabel="xtaldist AMD L∞ distance",
        ylabel="|Δe_above_hull| (eV/atom)",
        title="AMD Distance vs Stability Difference\n(geometry + chemistry — balanced sample)",
        save_path=args.figures_dir / "phase3_amd_vs_ehull",
        mantel=mantel_results["amd_vs_ehull"],
    )

    plot_distance_vs_property(
        D_boa, D_bg, boa_valid,
        xlabel="Bag-of-atoms L² distance",
        ylabel="|ΔBand Gap| (eV)",
        title="Bag-of-Atoms Distance vs Band Gap Difference\n(composition only — baseline)",
        save_path=args.figures_dir / "phase3_boa_vs_bandgap",
        mantel=mantel_results["boa_vs_bandgap"],
    )

    # ── Heatmaps ──────────────────────────────────────────────────────────────
    plot_property_sorted_heatmap(
        D_amd, bg_all, amd_valid,
        prop_name="Band Gap",
        save_path=args.figures_dir / "phase3_amd_heatmap_bandgap",
    )

    plot_property_sorted_heatmap(
        D_boa, bg_all, boa_valid,
        prop_name="Band Gap",
        save_path=args.figures_dir / "phase3_boa_heatmap_bandgap",
    )

    # ── Summary ───────────────────────────────────────────────────────────────
    logger.info("=" * 60)
    logger.info("SUMMARY")
    logger.info("=" * 60)
    for key, res in mantel_results.items():
        if res.get("pearson_r") is not None:
            logger.info("  %-28s  Pearson r=%.4f  Spearman ρ=%.4f  (n=%d pairs)",
                        key, res["pearson_r"], res["spearman_r"], res["n_pairs"])

    logger.info("Phase 3 xtaldist assessment complete.")


if __name__ == "__main__":
    main()
