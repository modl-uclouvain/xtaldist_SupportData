#!/usr/bin/env python3
"""
Phase 4 – HEA Phase Formation Test
====================================
Test whether elements in experimentally confirmed single-phase HEAs carry
a higher GNN flexibility signal than elements in multi-phase HEAs, using
five different aggregation metrics to capture different failure modes:

  1. mean_flex      – Arithmetic mean (baseline)
  2. min_flex       – Weakest-link minimum (rigid outlier dominates)
  3. harmonic_flex  – Harmonic mean (mathematically penalises small values)
  4. mismatch_flex  – max − min (Hume-Rothery compatibility mismatch)
  5. min_cosine     – Min pairwise cosine similarity of full σ vectors
                      (elements flexible in orthogonal directions clash)

Strategy (the "Min Phase" rule):
    Multiple papers may report conflicting phase counts for the same alloy
    because slow cooling causes kinetic segregation. We take the minimum
    reported phase count: if ANY paper ever observed a single-phase solid
    solution, the composition is thermodynamically capable of forming one.

Usage:
    python phase4_hea_test.py [--hea-db PATH] [--output-dir DIR] [--figures-dir DIR]
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ttest_ind, mannwhitneyu

_HERE = Path(__file__).parent
sys.path.insert(0, str(_HERE))

from utils.embedding_utils import load_embeddings_h5
from utils.plotting_utils import _save_figure_multi_format

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    stream=sys.stdout,
)
logger = logging.getLogger(__name__)

BASE = Path(__file__).parent.parent
DEFAULT_OUTPUT_DIR = _HERE / "elemental_embeddings"
DEFAULT_FIGURES_DIR = _HERE / "figures"
DEFAULT_HEA_DB = Path(__file__).parent / "data" / "HEA_database.csv"


# ── Core test ────────────────────────────────────────────────────────────────

def _cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    pooled = np.sqrt((np.std(a, ddof=1)**2 + np.std(b, ddof=1)**2) / 2)
    return float((np.mean(a) - np.mean(b)) / (pooled + 1e-12))


def _run_stats(single: np.ndarray, multi: np.ndarray) -> dict:
    t_stat, t_p = ttest_ind(single, multi, equal_var=False)
    u_stat, u_p = mannwhitneyu(single, multi, alternative="two-sided")
    return {
        "mean_single": float(np.mean(single)),
        "std_single":  float(np.std(single, ddof=1)),
        "mean_multi":  float(np.mean(multi)),
        "std_multi":   float(np.std(multi, ddof=1)),
        "welch_t": float(t_stat), "welch_p": float(t_p),
        "mwu_u":   float(u_stat), "mwu_p":   float(u_p),
        "cohens_d": _cohens_d(single, multi),
        "direction": "single>multi" if np.mean(single) > np.mean(multi) else "single<multi",
        "significant": bool(t_p < 0.05 and u_p < 0.05),
    }


def test_hea_solid_solution(
    std_emb: dict[str, np.ndarray],
    hea_db_path: Path,
    figures_dir: Path,
) -> dict:
    """
    Test whether single-phase HEAs score higher on five GNN-flexibility metrics
    than multi-phase HEAs.

    Metrics:
      1. mean_flex      – Arithmetic mean (baseline)
      2. min_flex       – Weakest-link minimum
      3. harmonic_flex  – Harmonic mean (penalises rigid outliers)
      4. mismatch_flex  – max − min (Hume-Rothery compatibility)
      5. min_cosine     – Minimum pairwise cosine similarity of σ vectors
    """
    from pymatgen.core import Composition
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    logger.info("[HEA] Loading HEA database from %s ...", hea_db_path)
    df = pd.read_csv(hea_db_path)

    # ── 1. Clean & apply Min-Phase strategy ─────────────────────────────────
    df = df.dropna(subset=["Nb of phase", "Alloy"])
    df = df[df["Alloy"].astype(str).str.strip().str.lower() != "not specified"]

    df_clean = (
        df.groupby("Alloy")["Nb of phase"]
        .min()
        .reset_index()
        .rename(columns={"Nb of phase": "min_phases"})
    )
    df_clean["is_single_phase"] = (df_clean["min_phases"] == 1).astype(int)

    n_total = len(df_clean)
    logger.info("[HEA] Unique alloys: %d | single: %d | multi: %d",
                n_total, df_clean["is_single_phase"].sum(),
                n_total - df_clean["is_single_phase"].sum())

    # ── 2. Compute all five metrics per alloy ────────────────────────────────
    flex = {sym: float(np.linalg.norm(vec)) for sym, vec in std_emb.items()}

    rows: list[dict] = []
    valid_idx: list[int] = []

    for idx, row in df_clean.iterrows():
        try:
            comp = Composition(row["Alloy"])
            elems = [el.symbol for el in comp.elements]

            if len(elems) < 4:                          # must be HEA (4+ elements)
                continue
            if not all(e in flex for e in elems):       # need embeddings for all
                continue

            fv = np.array([flex[e] for e in elems])    # scalar norms
            vecs = np.stack([std_emb[e] for e in elems])  # (n_el, d)

            # metric 1 – arithmetic mean
            mean_f = float(np.mean(fv))
            # metric 2 – weakest link
            min_f  = float(np.min(fv))
            # metric 3 – harmonic mean
            harm_f = float(len(fv) / np.sum(1.0 / fv))
            # metric 4 – flexibility mismatch (range)
            mis_f  = float(np.max(fv) - np.min(fv))
            # metric 5 – min pairwise cosine similarity of full σ vectors
            norms = np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-12
            vecs_n = vecs / norms
            cos_mat = vecs_n @ vecs_n.T                # (n_el, n_el)
            np.fill_diagonal(cos_mat, 1.0)
            n_el = len(elems)
            if n_el > 1:
                min_cos = float(cos_mat[np.triu_indices(n_el, k=1)].min())
            else:
                min_cos = 1.0

            rows.append({
                "idx": idx,
                "mean_flex": mean_f,
                "min_flex": min_f,
                "harmonic_flex": harm_f,
                "mismatch_flex": mis_f,
                "min_cosine": min_cos,
                "n_elements": n_el,
            })
            valid_idx.append(idx)
        except Exception:
            continue

    metric_df = pd.DataFrame(rows).set_index("idx")
    df_valid = df_clean.loc[valid_idx].copy().join(metric_df)

    n_valid = len(df_valid)
    n_vs = int(df_valid["is_single_phase"].sum())
    n_vm = n_valid - n_vs
    logger.info("[HEA] Parseable HEA alloys: %d | single: %d | multi: %d",
                n_valid, n_vs, n_vm)

    # ── 3. Per-metric statistics ─────────────────────────────────────────────
    METRICS = {
        "mean_flex":     "Arithmetic Mean Flexibility",
        "min_flex":      "Weakest-Link Minimum",
        "harmonic_flex": "Harmonic Mean Flexibility",
        "mismatch_flex": "Flexibility Mismatch (max−min)",
        "min_cosine":    "Min Pairwise Cosine Similarity",
    }

    mask_s = df_valid["is_single_phase"] == 1
    stats_all: dict[str, dict] = {}
    for col, label in METRICS.items():
        s = df_valid.loc[mask_s, col].dropna().values
        m = df_valid.loc[~mask_s, col].dropna().values
        st = _run_stats(s, m)
        stats_all[col] = {"label": label, **st}
        logger.info("[HEA] %-20s  single=%.3f  multi=%.3f  d=%.3f  p(t)=%.2e  sig=%s",
                    col, st["mean_single"], st["mean_multi"],
                    st["cohens_d"], st["welch_p"],
                    "YES" if st["significant"] else "no")

    # ── 4. Figures ───────────────────────────────────────────────────────────
    figures_dir.mkdir(parents=True, exist_ok=True)
    colors = ["#2ecc71", "#e74c3c"]
    rng = np.random.default_rng(42)

    # 4a. One violin per metric (3 × 2 grid)
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    axes_flat = axes.flatten()

    for ax, (col, label) in zip(axes_flat, METRICS.items()):
        s = df_valid.loc[mask_s, col].dropna().values
        m = df_valid.loc[~mask_s, col].dropna().values
        groups = [s, m]
        lbs = [f"Single\n(n={len(s)})", f"Multi\n(n={len(m)})"]

        parts = ax.violinplot(groups, positions=[1, 2], showmedians=True, showextrema=True)
        for pc, col_ in zip(parts["bodies"], colors):
            pc.set_facecolor(col_)
            pc.set_alpha(0.6)
        for key in ("cmedians", "cmins", "cmaxes", "cbars"):
            if key in parts:
                parts[key].set_color("black")
                parts[key].set_linewidth(1.2)
        for i, (grp, c) in enumerate(zip(groups, colors)):
            jitter = rng.uniform(-0.07, 0.07, size=len(grp))
            ax.scatter(np.full(len(grp), i + 1) + jitter, grp,
                       s=5, alpha=0.3, color=c, zorder=3)

        st = stats_all[col]
        sign = ">" if st["direction"] == "single>multi" else "<"
        txt = (f"Single {sign} Multi\nt-p={st['welch_p']:.1e}\n"
               f"MWU-p={st['mwu_p']:.1e}\nd={st['cohens_d']:.3f}")
        ax.text(0.97, 0.97, txt, transform=ax.transAxes, ha="right", va="top",
                fontsize=8.5,
                bbox=dict(boxstyle="round,pad=0.3",
                          facecolor="#d4efdf" if st["significant"] else "#fadbd8",
                          alpha=0.9))
        ax.set_xticks([1, 2])
        ax.set_xticklabels(lbs, fontsize=10)
        ax.set_title(label, fontsize=11, fontweight="bold")
        ax.grid(True, alpha=0.3)

    # 4b. Summary bar chart of Cohen's d in the 6th panel
    ax6 = axes_flat[5]
    d_vals  = [stats_all[c]["cohens_d"] for c in METRICS]
    d_labels = ["Mean", "Min", "Harmonic", "Mismatch", "Cosine"]
    bar_colors = ["#27ae60" if d > 0 else "#e74c3c" for d in d_vals]
    bars = ax6.barh(d_labels, d_vals, color=bar_colors, edgecolor="black", linewidth=0.7)
    ax6.axvline(0, color="black", linewidth=1)
    ax6.axvline(0.2,  color="gray", linewidth=0.8, linestyle="--", label="small (0.2)")
    ax6.axvline(0.5,  color="gray", linewidth=0.8, linestyle=":",  label="medium (0.5)")
    ax6.set_xlabel("Cohen's d  (positive = single > multi)", fontsize=10)
    ax6.set_title("Effect Size Summary", fontsize=11, fontweight="bold")
    ax6.legend(fontsize=8)
    ax6.grid(True, alpha=0.3, axis="x")
    for bar, d in zip(bars, d_vals):
        ax6.text(d + 0.005 * np.sign(d), bar.get_y() + bar.get_height() / 2,
                 f"{d:+.3f}", va="center", fontsize=9)

    fig.suptitle(
        "HEA Phase Formation: GNN Flexibility Metrics\n"
        f"(single-phase n={n_vs}, multi-phase n={n_vm})",
        fontsize=14, fontweight="bold"
    )
    plt.tight_layout()
    _save_figure_multi_format(fig, figures_dir / "phase4_hea_phase_formation")
    plt.close(fig)

    # ── 5. JSON results ──────────────────────────────────────────────────────
    best = max(stats_all, key=lambda c: abs(stats_all[c]["cohens_d"]))
    results = {
        "n_alloys_total": int(n_total),
        "n_alloys_parsed": int(n_valid),
        "n_single_phase": n_vs,
        "n_multi_phase": n_vm,
        "best_metric": best,
        "metrics": stats_all,
        "top_single_phase": (
            df_valid[mask_s]
            .nlargest(10, "mean_flex")[["Alloy", "mean_flex", "min_flex", "min_phases"]]
            .to_dict(orient="records")
        ),
        "top_multi_phase": (
            df_valid[~mask_s]
            .nlargest(10, "mean_flex")[["Alloy", "mean_flex", "min_flex", "min_phases"]]
            .to_dict(orient="records")
        ),
    }

    out_path = figures_dir / "phase4_hea_phase_formation.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    logger.info("[HEA] Results saved → %s", out_path)
    logger.info("[HEA] Best metric by |Cohen d|: %s  (d=%.3f)",
                best, stats_all[best]["cohens_d"])

    return results


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Phase 4 HEA test: does GNN flexibility predict single-phase formation?"
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--figures-dir", type=Path, default=DEFAULT_FIGURES_DIR)
    parser.add_argument("--hea-db", type=Path, default=DEFAULT_HEA_DB,
                        help="Path to HEA_database.csv")
    parser.add_argument("--use-hull", action="store_true",
                        help="Use hull embeddings instead of global")
    args = parser.parse_args()

    args.figures_dir.mkdir(parents=True, exist_ok=True)

    prefix = "hull" if args.use_hull else "global"
    std_path = args.output_dir / f"{prefix}_std_embeddings.h5"

    if not std_path.exists():
        logger.error("Missing std embedding file: %s", std_path)
        logger.error("Run phase1 (and optionally phase2) first.")
        sys.exit(1)

    if not args.hea_db.exists():
        logger.error("HEA database not found: %s", args.hea_db)
        sys.exit(1)

    std_emb = load_embeddings_h5(std_path)
    test_hea_solid_solution(std_emb, args.hea_db, args.figures_dir)
    logger.info("Phase 4 HEA test complete.")


if __name__ == "__main__":
    main()
