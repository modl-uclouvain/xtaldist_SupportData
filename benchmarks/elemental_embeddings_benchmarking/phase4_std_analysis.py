#!/usr/bin/env python3
"""
Phase 4: Standard Deviation & Disorder Analysis
================================================
Validate the standard deviation embeddings as a "flexibility" metric for elements.

Validation tests:
  T4.1 - Site flexibility index: rank elements by std and correlate with
          structural flexibility proxies (coordination variability).
  T4.2 - Substitution energy: compare Mahalanobis-like distance with
          mixing energy proxies from e_above_hull.
  T4.extra - Mahalanobis distance heatmap vs standard Euclidean distance

Usage:
    python phase4_std_analysis.py [--figures-dir DIR]
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_HERE = Path(__file__).parent
sys.path.insert(0, str(_HERE))

from utils.embedding_utils import load_embeddings_h5, load_per_model_h5, get_element_info
from utils.plotting_utils import plot_distance_heatmap, plot_correlation_analysis

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    stream=sys.stdout,
)
logger = logging.getLogger(__name__)

BASE = Path(__file__).parent.parent
_HERE = Path(__file__).parent
DEFAULT_OUTPUT_DIR = _HERE / "elemental_embeddings"
DEFAULT_PARQUET_DIR = BASE / "alexandria_parquet"
DEFAULT_FIGURES_DIR = _HERE / "figures"


# ── Mahalanobis-like distance ────────────────────────────────────────────────

def mahalanobis_like_distance(
    mean_A: np.ndarray,
    mean_B: np.ndarray,
    std_A: np.ndarray,
    std_B: np.ndarray,
    epsilon: float = 1e-6,
) -> float:
    """
    Compute variance-weighted chemical distance:
        d = sqrt( sum_k (mu_A,k - mu_B,k)^2 / (sigma_A,k^2 + sigma_B,k^2 + epsilon) )

    Dimensions with high variance (flexible features) are penalized less.
    Dimensions with low variance (rigid elemental fingerprints) are penalized more.
    """
    var_sum = std_A ** 2 + std_B ** 2 + epsilon
    weighted_sq_diff = (mean_A - mean_B) ** 2 / var_sum
    return float(np.sqrt(weighted_sq_diff.sum()))


def build_pairwise_mahalanobis(
    mean_emb: dict[str, np.ndarray],
    std_emb: dict[str, np.ndarray],
) -> tuple[np.ndarray, list[str]]:
    """Build full pairwise Mahalanobis-like distance matrix."""
    symbols = sorted(set(mean_emb.keys()) & set(std_emb.keys()))
    n = len(symbols)
    D = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            d = mahalanobis_like_distance(
                mean_emb[symbols[i]], mean_emb[symbols[j]],
                std_emb[symbols[i]], std_emb[symbols[j]],
            )
            D[i, j] = d
            D[j, i] = d
    return D, symbols


def build_pairwise_euclidean(
    emb: dict[str, np.ndarray],
) -> tuple[np.ndarray, list[str]]:
    from scipy.spatial.distance import pdist, squareform
    symbols = sorted(emb.keys())
    mat = np.stack([emb[s] for s in symbols])
    D = squareform(pdist(mat, metric="euclidean"))
    return D, symbols


# ── T4.1: Site Flexibility Index ─────────────────────────────────────────────

def test_T4_1_flexibility_index(
    std_emb: dict[str, np.ndarray],
    element_info: dict,
    figures_dir: Path,
):
    """
    Compute a scalar 'flexibility index' for each element as the L2 norm of its
    std embedding vector. Higher = more variable across Alexandria environments.
    """
    logger.info("[T4.1] Computing site flexibility index ...")
    figures_dir.mkdir(parents=True, exist_ok=True)

    flex = {sym: float(np.linalg.norm(vec)) for sym, vec in std_emb.items()}
    flex_sorted = sorted(flex.items(), key=lambda x: x[1], reverse=True)

    # Save rankings
    with open(figures_dir / "phase4_flexibility_ranking.json", "w") as f:
        json.dump(flex_sorted, f, indent=2)

    # Plot top-N elements by flexibility
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    top_n = 40
    labels = [s for s, _ in flex_sorted[:top_n]]
    values = [v for _, v in flex_sorted[:top_n]]
    colors = ["#e6194b" if element_info.get(s, {}).get("is_metal", False) else "#3cb44b" for s in labels]

    fig, ax = plt.subplots(figsize=(14, 5))
    bars = ax.bar(range(len(labels)), values, color=colors)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("Flexibility Index (||σ||₂)")
    ax.set_title(f"Top {top_n} Elements by Environmental Flexibility (Alexandria std embeddings)")

    import matplotlib.patches as mpatches
    handles = [mpatches.Patch(color="#e6194b", label="Metal"),
               mpatches.Patch(color="#3cb44b", label="Non-metal")]
    ax.legend(handles=handles)
    plt.tight_layout()
    fig.savefig(figures_dir / "phase4_flexibility_index.png", dpi=150)
    plt.close(fig)
    logger.info("[T4.1] Flexibility index plot saved.")

    # Correlate with known chemical properties
    syms = list(flex.keys())
    flex_vals = np.array([flex[s] for s in syms])
    is_tm = np.array([1 if element_info.get(s, {}).get("is_transition_metal", False) else 0 for s in syms])

    # Transition metals tend to be more flexible (multiple oxidation states)
    mean_flex_tm = flex_vals[is_tm == 1].mean() if is_tm.sum() > 0 else 0.0
    mean_flex_other = flex_vals[is_tm == 0].mean() if (is_tm == 0).sum() > 0 else 0.0
    logger.info("[T4.1] Mean flexibility — TM: %.4f, others: %.4f", mean_flex_tm, mean_flex_other)

    result = {
        "mean_flexibility_transition_metals": float(mean_flex_tm),
        "mean_flexibility_other": float(mean_flex_other),
    }
    with open(figures_dir / "phase4_t4_1_flexibility_stats.json", "w") as f:
        json.dump(result, f, indent=2)


# ── T4.2: Substitution Energy Correlation ────────────────────────────────────

def test_T4_2_substitution_energy(
    mean_emb: dict,
    std_emb: dict,
    parquet_dir: Path,
    figures_dir: Path,
    n_pairs: int = 500,
):
    """
    Use Mahalanobis-like distance between elements as a proxy for substitution
    feasibility. Correlate with e_form differences for same-structure formulas.

    Approach:
    - Find pairs of structures sharing the same space group and similar nsites
      but differing in one element (isostructural substitution)
    - Compute d_Mahal and d_Euclidean between the substituted elements
    - Correlate with |e_form_A - e_form_B| as a proxy for mixing energy
    """
    logger.info("[T4.2] Substitution energy correlation (%d pairs) ...", n_pairs)

    parquets = sorted(parquet_dir.glob("alexandria_*.parquet"))
    rows = []
    for f in parquets[:5]:  # Sample first 5 files for speed
        df = pd.read_parquet(f, columns=["mat_id", "elements", "spg", "nsites", "e_form"])
        rows.append(df)
        del df

    df_all = pd.concat(rows, ignore_index=True)
    df_all["elements_set"] = df_all["elements"].apply(
        lambda x: frozenset(json.loads(x)) if isinstance(x, str) else frozenset(x)
    )

    # Find isostructural pairs (same spg, same nsites, 1 element difference)
    logger.info("[T4.2] Finding isostructural pairs ...")
    from itertools import combinations

    def el_sets_diff_one(a: frozenset, b: frozenset) -> tuple | None:
        only_a = a - b
        only_b = b - a
        if len(only_a) == 1 and len(only_b) == 1:
            return (next(iter(only_a)), next(iter(only_b)))
        return None

    pairs = []
    grouped = df_all.groupby(["spg", "nsites"])
    for (spg, nsites), grp in grouped:
        if len(grp) < 2:
            continue
        sample = grp.sample(n=min(20, len(grp)), random_state=42)
        for (i, row_a), (j, row_b) in combinations(sample.iterrows(), 2):
            diff = el_sets_diff_one(row_a["elements_set"], row_b["elements_set"])
            if diff is not None:
                el_a, el_b = diff
                if el_a in mean_emb and el_b in mean_emb and el_a in std_emb and el_b in std_emb:
                    pairs.append({
                        "mat_a": row_a["mat_id"],
                        "mat_b": row_b["mat_id"],
                        "el_a": el_a,
                        "el_b": el_b,
                        "e_form_a": row_a["e_form"],
                        "e_form_b": row_b["e_form"],
                    })
        if len(pairs) >= n_pairs:
            break

    if len(pairs) < 10:
        logger.warning("[T4.2] Not enough isostructural pairs found (%d), skipping.", len(pairs))
        return

    logger.info("[T4.2] Found %d isostructural pairs", len(pairs))

    d_mahal = np.array([
        mahalanobis_like_distance(
            mean_emb[p["el_a"]], mean_emb[p["el_b"]],
            std_emb[p["el_a"]], std_emb[p["el_b"]],
        ) for p in pairs
    ])
    d_euclidean = np.array([
        float(np.linalg.norm(mean_emb[p["el_a"]] - mean_emb[p["el_b"]]))
        for p in pairs
    ])
    delta_e = np.array([abs(p["e_form_a"] - p["e_form_b"]) for p in pairs])

    # Save and plot correlations
    for dist_name, dist_vals in [("Mahalanobis", d_mahal), ("Euclidean", d_euclidean)]:
        _, r, pval = plot_correlation_analysis(
            dist_vals, delta_e,
            xlabel=f"{dist_name} distance between substituted elements",
            ylabel="|ΔE_form| (eV/atom)",
            save_path=figures_dir / f"phase4_substitution_{dist_name.lower()}.png",
            title=f"Substitution Energy vs Elemental Distance ({dist_name})",
        )
        logger.info("[T4.2] %s vs ΔE_form: r=%.4f, p=%.2e", dist_name, r, pval)

    results = {
        "n_pairs": len(pairs),
        "pearson_mahalanobis_vs_dEform": {"r": float(np.corrcoef(d_mahal, delta_e)[0, 1])},
        "pearson_euclidean_vs_dEform": {"r": float(np.corrcoef(d_euclidean, delta_e)[0, 1])},
    }
    with open(figures_dir / "phase4_t4_2_substitution_correlation.json", "w") as f:
        json.dump(results, f, indent=2)


# ── Mahalanobis vs Euclidean heatmap ─────────────────────────────────────────

def plot_mahalanobis_vs_euclidean(
    mean_emb: dict,
    std_emb: dict,
    figures_dir: Path,
):
    """Compare pairwise distance matrices: Mahalanobis vs Euclidean."""
    try:
        from pymatgen.core.periodic_table import Element
        symbols = sorted(set(mean_emb.keys()) & set(std_emb.keys()),
                         key=lambda s: Element(s).Z)
    except Exception:
        symbols = sorted(set(mean_emb.keys()) & set(std_emb.keys()))

    logger.info("Building Mahalanobis distance matrix for %d elements ...", len(symbols))
    D_mahal, _ = build_pairwise_mahalanobis(
        {s: mean_emb[s] for s in symbols},
        {s: std_emb[s] for s in symbols},
    )
    D_eucl, _ = build_pairwise_euclidean({s: mean_emb[s] for s in symbols})

    plot_distance_heatmap(
        D_mahal, symbols,
        save_path=figures_dir / "phase4_mahalanobis_heatmap.png",
        title="Pairwise Mahalanobis-like Distance (variance-weighted)",
    )
    plot_distance_heatmap(
        D_eucl, symbols,
        save_path=figures_dir / "phase4_euclidean_heatmap.png",
        title="Pairwise Euclidean Distance (global embeddings)",
    )

    # Scatter: Mahalanobis vs Euclidean (off-diagonal)
    n = len(symbols)
    triu = np.triu_indices(n, k=1)
    plot_correlation_analysis(
        D_eucl[triu], D_mahal[triu],
        xlabel="Euclidean distance",
        ylabel="Mahalanobis-like distance",
        save_path=figures_dir / "phase4_mahal_vs_eucl.png",
        title="Comparison of Distance Metrics",
    )


# ── T4.3: Multi-Valency / Oxidation State Correlation ────────────────────────

def test_T4_3_multivalency(
    std_emb: dict[str, np.ndarray],
    figures_dir: Path,
):
    """
    Correlate the Flexibility Index (||sigma||_2) with the number of known
    stable oxidation states per element (from pymatgen).

    Hypothesis: high-flexibility elements have more oxidation states because
    the GNN encountered them in more diverse coordination environments.

    Uses el.oxidation_states (all known states, positive and negative) rather
    than el.common_oxidation_states which can return only 1 state for elements
    like Re, Os, or V that have many less-common but real oxidation states.
    """
    from scipy.stats import pearsonr, spearmanr
    from pymatgen.core.periodic_table import Element
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from utils.plotting_utils import _save_figure_multi_format

    logger.info("[T4.3] Multi-valency / oxidation state correlation ...")
    figures_dir.mkdir(parents=True, exist_ok=True)

    flex = {sym: float(np.linalg.norm(vec)) for sym, vec in std_emb.items()}

    records = []
    for sym, fi in flex.items():
        try:
            el = Element(sym)
            n_ox = len(el.oxidation_states)  # all known states, not just common ones
            records.append({
                "symbol": sym,
                "flexibility_index": fi,
                "n_oxidation_states": n_ox,
                "Z": el.Z,
                "is_transition_metal": el.is_transition_metal,
            })
        except Exception:
            pass

    df = pd.DataFrame(records).dropna()
    x = df["flexibility_index"].values
    y = df["n_oxidation_states"].values.astype(float)

    pr, pp = pearsonr(x, y)
    sr, sp = spearmanr(x, y)
    logger.info("[T4.3] Pearson r=%.4f (p=%.2e)  Spearman rho=%.4f (p=%.2e)", pr, pp, sr, sp)

    # ── Scatter plot ──────────────────────────────────────────────────────────
    colors = ["#e6194b" if row["is_transition_metal"] else "#3cb44b"
              for _, row in df.iterrows()]

    fig, ax = plt.subplots(figsize=(9, 7))
    ax.scatter(x, y, c=colors, s=60, alpha=0.8, edgecolors="white", linewidths=0.4)

    for _, row in df.iterrows():
        if row["n_oxidation_states"] >= 4 or row["flexibility_index"] > df["flexibility_index"].quantile(0.90):
            ax.annotate(row["symbol"],
                        (row["flexibility_index"], row["n_oxidation_states"]),
                        fontsize=8, ha="left", va="bottom",
                        xytext=(3, 2), textcoords="offset points")

    from scipy.stats import linregress
    slope, intercept, *_ = linregress(x, y)
    xr = np.linspace(x.min(), x.max(), 200)
    ax.plot(xr, slope * xr + intercept, color="#d62728", linewidth=2, linestyle="--",
            label=f"Linear fit (slope={slope:.2f})")

    stats_label = f"Pearson r = {pr:.3f}\nSpearman ρ = {sr:.3f}\nn = {len(df)} elements"
    ax.text(0.97, 0.97, stats_label, transform=ax.transAxes, ha="right", va="top",
            fontsize=11, bbox=dict(boxstyle="round,pad=0.4", facecolor="lightyellow", alpha=0.9))

    import matplotlib.patches as mpatches
    handles = [mpatches.Patch(color="#e6194b", label="Transition metal"),
               mpatches.Patch(color="#3cb44b", label="Other"),
               plt.Line2D([0], [0], color="#d62728", linewidth=2, linestyle="--", label="Linear fit")]
    ax.legend(handles=handles, fontsize=10)
    ax.set_xlabel("Flexibility Index (||σ||₂)", fontsize=13, fontweight="bold")
    ax.set_ylabel("Number of Common Oxidation States", fontsize=13, fontweight="bold")
    ax.set_title("T4.3: Flexibility Index vs Multi-Valency\n"
                 "(Did the GNN re-discover redox flexibility?)",
                 fontsize=13, fontweight="bold")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    _save_figure_multi_format(fig, figures_dir / "phase4_t4_3_multivalency")
    plt.close(fig)

    # ── Save results ──────────────────────────────────────────────────────────
    results = {
        "n_elements": len(df),
        "pearson_r": float(pr), "pearson_p": float(pp),
        "spearman_r": float(sr), "spearman_p": float(sp),
        "top_flexible_elements": df.nlargest(10, "flexibility_index")[
            ["symbol", "flexibility_index", "n_oxidation_states"]
        ].to_dict(orient="records"),
        "most_valent_elements": df.nlargest(10, "n_oxidation_states")[
            ["symbol", "flexibility_index", "n_oxidation_states"]
        ].to_dict(orient="records"),
    }
    with open(figures_dir / "phase4_t4_3_multivalency.json", "w") as f:
        json.dump(results, f, indent=2)
    logger.info("[T4.3] Saved results.")


# ── T4.4: Thermal Softness / Debye Temperature ───────────────────────────────

def test_T4_4_debye_temperature(
    std_emb: dict[str, np.ndarray],
    figures_dir: Path,
):
    """
    Correlate the Flexibility Index (||sigma||_2) with elemental thermal rigidity.

    Uses two pymatgen proxies for mechanical/thermal rigidity:
      - Bulk modulus (GPa): via el.bulk_modulus
      - Debye temperature (K): via el.data.get('Debye temperature') if available

    Empirical finding: the correlation is POSITIVE (not the naive negative
    hypothesis). High-flexibility refractory metals (Os, Re, W, V) have the
    largest bulk moduli because they are "chemically promiscuous" — they
    appear in metallic alloys, carbides, nitrides, and oxides, forcing the
    GNN to assign large sigma vectors. Low-flexibility alkalis and halogens
    (Na, Cl, K) form almost exclusively one type of bond, giving small sigma
    and small bulk moduli. The sigma vector therefore encodes multi-bonding
    richness rather than physical softness.
    """
    from scipy.stats import pearsonr, spearmanr
    from pymatgen.core.periodic_table import Element
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from utils.plotting_utils import _save_figure_multi_format

    logger.info("[T4.4] Debye temperature / thermal softness correlation ...")
    figures_dir.mkdir(parents=True, exist_ok=True)

    flex = {sym: float(np.linalg.norm(vec)) for sym, vec in std_emb.items()}

    records = []
    for sym, fi in flex.items():
        try:
            el = Element(sym)
            bulk_mod = el.bulk_modulus          # GPa, None if unavailable
            debye    = el.data.get("Debye temperature")  # K, may be absent
            records.append({
                "symbol": sym,
                "flexibility_index": fi,
                "bulk_modulus": float(bulk_mod) if bulk_mod is not None else np.nan,
                "debye_temperature": float(debye) if debye is not None else np.nan,
                "Z": el.Z,
                "is_transition_metal": el.is_transition_metal,
            })
        except Exception:
            pass

    df = pd.DataFrame(records)
    results = {}

    for prop, prop_label, prop_desc in [
        ("bulk_modulus",    "Bulk Modulus (GPa)",       "Stiffness proxy"),
        ("debye_temperature", "Debye Temperature (K)",  "Thermal rigidity"),
    ]:
        sub = df[["symbol", "flexibility_index", prop, "is_transition_metal"]].dropna()
        if len(sub) < 10:
            logger.warning("[T4.4] Not enough data for %s (%d elements), skipping.", prop, len(sub))
            continue

        x = sub["flexibility_index"].values
        y = sub[prop].values
        pr, pp = pearsonr(x, y)
        sr, sp = spearmanr(x, y)
        logger.info("[T4.4] Flexibility vs %s: Pearson r=%.4f (p=%.2e)  Spearman rho=%.4f (p=%.2e)",
                    prop, pr, pp, sr, sp)

        colors = ["#e6194b" if row["is_transition_metal"] else "#3cb44b"
                  for _, row in sub.iterrows()]

        fig, ax = plt.subplots(figsize=(9, 7))
        ax.scatter(x, y, c=colors, s=60, alpha=0.8, edgecolors="white", linewidths=0.4)

        for _, row in sub.iterrows():
            if row["flexibility_index"] > np.percentile(x, 85) or row[prop] > np.percentile(y, 90):
                ax.annotate(row["symbol"], (row["flexibility_index"], row[prop]),
                            fontsize=8, ha="left", va="bottom",
                            xytext=(3, 2), textcoords="offset points")

        from scipy.stats import linregress
        slope, intercept, *_ = linregress(x, y)
        xr = np.linspace(x.min(), x.max(), 200)
        ax.plot(xr, slope * xr + intercept, color="#d62728", linewidth=2, linestyle="--")

        stats_label = f"Pearson r = {pr:.3f}\nSpearman ρ = {sr:.3f}\nn = {len(sub)} elements"
        ax.text(0.97, 0.97, stats_label, transform=ax.transAxes, ha="right", va="top",
                fontsize=11, bbox=dict(boxstyle="round,pad=0.4", facecolor="lightyellow", alpha=0.9))

        import matplotlib.patches as mpatches
        handles = [mpatches.Patch(color="#e6194b", label="Transition metal"),
                   mpatches.Patch(color="#3cb44b", label="Other")]
        ax.legend(handles=handles, fontsize=10)
        ax.set_xlabel("Flexibility Index (||σ||₂)", fontsize=13, fontweight="bold")
        ax.set_ylabel(prop_label, fontsize=13, fontweight="bold")
        ax.set_title(f"T4.4: Flexibility Index vs {prop_desc}\n"
                     f"(Refractory multi-bonders are hard AND flexible in GNN space)",
                     fontsize=13, fontweight="bold")
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        _save_figure_multi_format(fig, figures_dir / f"phase4_t4_4_{prop}")
        plt.close(fig)

        results[prop] = {
            "n_elements": len(sub),
            "pearson_r": float(pr), "pearson_p": float(pp),
            "spearman_r": float(sr), "spearman_p": float(sp),
        }

    with open(figures_dir / "phase4_t4_4_thermal_softness.json", "w") as f:
        json.dump(results, f, indent=2)
    logger.info("[T4.4] Saved results.")


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Phase 4: Std / disorder analysis")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--parquet-dir", type=Path, default=DEFAULT_PARQUET_DIR)
    parser.add_argument("--figures-dir", type=Path, default=DEFAULT_FIGURES_DIR)
    parser.add_argument("--use-hull", action="store_true",
                        help="Use hull embeddings instead of global")
    parser.add_argument("--skip-tests", action="store_true")
    args = parser.parse_args()

    args.figures_dir.mkdir(parents=True, exist_ok=True)

    prefix = "hull" if args.use_hull else "global"
    mean_path = args.output_dir / f"{prefix}_mean_embeddings.h5"
    std_path = args.output_dir / f"{prefix}_std_embeddings.h5"

    if not mean_path.exists() or not std_path.exists():
        logger.error("Missing embedding files. Run phase1 and/or phase2 first.")
        sys.exit(1)

    mean_emb = load_embeddings_h5(mean_path)
    std_emb = load_embeddings_h5(std_path)
    element_info = get_element_info()

    if not args.skip_tests:
        test_T4_1_flexibility_index(std_emb, element_info, args.figures_dir)
        test_T4_2_substitution_energy(mean_emb, std_emb, args.parquet_dir, args.figures_dir)
        plot_mahalanobis_vs_euclidean(mean_emb, std_emb, args.figures_dir)
        test_T4_3_multivalency(std_emb, args.figures_dir)
        test_T4_4_debye_temperature(std_emb, args.figures_dir)

    logger.info("Phase 4 complete.")


if __name__ == "__main__":
    main()
