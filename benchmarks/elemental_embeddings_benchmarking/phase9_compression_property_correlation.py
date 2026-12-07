#!/usr/bin/env python3
"""
Phase 9: Compression-Method Property Correlation
==================================================
Extends the Phase 3 property analysis to ALL compression methods:
PCA, JL (dense), JL-sparse, NMF, and coherence-optimised projection.

For each (embedding, method, dimension) combination, tests:
  T3.1 - Band gap correlation: Pearson r between PC1 of structure
         embeddings and band_gap_ind.
  T3.2 - Metal/insulator classification: 5-fold CV balanced accuracy
         of a 5-NN classifier on structure-level embeddings.

Structure-level embeddings are computed as the mean of elemental vectors
(bag-of-atoms), mirroring the Phase 3 protocol.

Usage:
    python phase9_compression_property_correlation.py [--n-structures 2000]
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr

_HERE = Path(__file__).parent
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_HERE.parent / "xtaldist-dev" / "src"))

from utils.embedding_utils import load_embeddings_h5, FEAT_COLS
from utils.plotting_utils import (
    _save_figure_multi_format,
    FONT_SIZE_TITLE,
    FONT_SIZE_LABEL,
    FONT_SIZE_TICK,
    FONT_SIZE_LEGEND,
)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    stream=sys.stdout,
)
logger = logging.getLogger(__name__)

BASE = Path(__file__).parent.parent
DEFAULT_PARQUET_DIR = BASE / "alexandria_parquet"
DEFAULT_OUTPUT_DIR = _HERE / "elemental_embeddings"
DEFAULT_FIGURES_DIR = _HERE / "figures"
DEFAULT_COHERENCE_DIR = BASE / "xtaldist_experiments" / "E5_completeness" / "task3_composition_injectivity" / "results"

K_VALUES: list[int] = [5, 10, 15, 20, 25, 30, 35, 40, 45, 50]

COMPRESSION_METHODS: list[str] = ["pca", "jl", "jl_sparse", "nmf", "coherence"]

EMBEDDING_SOURCES: list[str] = ["mattervial", "substitution"]

METHOD_LABELS = {
    "pca": "PCA",
    "jl": "JL",
    "jl_sparse": "JL-sparse",
    "nmf": "NMF",
    "coherence": "Coherence-opt",
}

METHOD_COLORS = {
    "pca": "#2980b9",
    "jl": "#27ae60",
    "jl_sparse": "#16a085",
    "nmf": "#e67e22",
    "coherence": "#c0392b",
}

METHOD_MARKERS = {
    "pca": "o",
    "jl": "s",
    "jl_sparse": "D",
    "nmf": "^",
    "coherence": "v",
}


# ── Embedding loaders ──────────────────────────────────────────────────────────

def _load_full_embeddings(emb_source: str) -> dict[str, np.ndarray]:
    if emb_source == "mattervial":
        h5_path = DEFAULT_OUTPUT_DIR / "global_mean_embeddings.h5"
        if h5_path.exists():
            return load_embeddings_h5(h5_path)
        from xtaldist.embeddings import load_embeddings, Embedding
        return load_embeddings(Embedding.MATTERVIAL)
    elif emb_source == "substitution":
        from xtaldist.embeddings import load_embeddings, Embedding
        return load_embeddings(Embedding.SUBSTITUTION)
    raise ValueError(f"Unknown embedding source: {emb_source}")


def _load_compressed(
    emb_source: str, method: str, k: int,
    coherence_dir: Path | None = None,
) -> dict[str, np.ndarray]:
    if method == "pca":
        from xtaldist.embeddings import load_embeddings, Embedding
        if emb_source == "mattervial":
            return load_embeddings(Embedding.MATTERVIAL_PCA, pca_dim=k)
        else:
            return load_embeddings(Embedding.SUBSTITUTION_PCA, pca_dim=k)
    elif method == "jl":
        from xtaldist.embeddings import load_embeddings, Embedding
        if emb_source == "mattervial":
            return load_embeddings(Embedding.MATTERVIAL_JL, jl_dim=k, sparse=False)
        else:
            return load_embeddings(Embedding.SUBSTITUTION_JL, jl_dim=k, sparse=False)
    elif method == "jl_sparse":
        from xtaldist.embeddings import load_embeddings, Embedding
        if emb_source == "mattervial":
            return load_embeddings(Embedding.MATTERVIAL_JL, jl_dim=k, sparse=True)
        else:
            return load_embeddings(Embedding.SUBSTITUTION_JL, jl_dim=k, sparse=True)
    elif method == "nmf":
        from xtaldist.embeddings import load_embeddings, Embedding
        if emb_source == "mattervial":
            return load_embeddings(Embedding.MATTERVIAL_NMF, nmf_dim=k)
        else:
            return load_embeddings(Embedding.SUBSTITUTION_NMF, nmf_dim=k)
    elif method == "coherence":
        if coherence_dir is None:
            coherence_dir = DEFAULT_COHERENCE_DIR
        path = coherence_dir / f"coherence_projection_{emb_source}_k{k}.npz"
        if not path.exists():
            raise FileNotFoundError(f"Coherence projection not found: {path}")
        data = np.load(path, allow_pickle=True)
        M = data["M_compressed"]
        symbols = sorted(_load_full_embeddings(emb_source).keys())
        n = min(len(symbols), M.shape[0])
        return {symbols[i]: M[i] for i in range(n)}
    raise ValueError(f"Unknown method: {method}")


# ── Structure sampling ────────────────────────────────────────────────────────

def sample_structures_with_properties(
    parquet_dir: Path,
    n_structures: int = 2000,
    seed: int = 42,
    balanced: bool = True,
) -> pd.DataFrame:
    """Sample structures from Alexandria with band_gap_ind and e_above_hull."""
    parquets = sorted(parquet_dir.glob("alexandria_*.parquet"))
    rng = np.random.default_rng(seed)
    n_per_file = max(1, n_structures // len(parquets))

    parts = []
    for f in parquets:
        df = pd.read_parquet(f, columns=["mat_id", "e_above_hull", "band_gap_ind", "elements"])
        idx = rng.choice(len(df), size=min(n_per_file, len(df)), replace=False)
        parts.append(df.iloc[idx])
        del df

    df_all = pd.concat(parts, ignore_index=True)

    if balanced:
        metals = df_all[df_all["band_gap_ind"] <= 0.01]
        non_metals = df_all[df_all["band_gap_ind"] > 0.01]
        n_each = min(len(metals), len(non_metals), n_structures // 2)
        df_all = pd.concat([
            metals.sample(n=n_each, random_state=seed),
            non_metals.sample(n=n_each, random_state=seed),
        ], ignore_index=True)
        logger.info("Balanced sample: %d metals + %d non-metals", n_each, n_each)
    else:
        logger.info("Sampled %d structures (unbalanced)", len(df_all))

    return df_all


def build_structure_embeddings(
    df: pd.DataFrame,
    emb_dict: dict[str, np.ndarray],
) -> tuple[np.ndarray, list[str]]:
    """Compute mean-of-elements structure-level embeddings."""
    mat_ids, features = [], []
    for _, row in df.iterrows():
        elements = row["elements"]
        if isinstance(elements, str):
            try:
                elements = json.loads(elements)
            except Exception:
                elements = elements.split(",")
        vecs = [emb_dict[el] for el in elements if el in emb_dict]
        if not vecs:
            continue
        features.append(np.mean(vecs, axis=0))
        mat_ids.append(row["mat_id"])
    return np.array(features), mat_ids


# ── T3.1: Band gap correlation ────────────────────────────────────────────────

def test_bandgap_correlation(
    features: np.ndarray,
    band_gaps: np.ndarray,
) -> dict:
    """Pearson r between PC1 and band gap."""
    from sklearn.decomposition import PCA
    valid = np.isfinite(band_gaps)
    if valid.sum() < 10:
        return {"pc1_r": float("nan"), "pc1_p": float("nan")}

    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(features[valid])
    r, p = pearsonr(coords[:, 0], band_gaps[valid])
    return {"pc1_r": float(r), "pc1_p": float(p)}


# ── T3.2: Metal/insulator classification ──────────────────────────────────────

def test_metal_classification(
    features: np.ndarray,
    band_gaps: np.ndarray,
) -> dict:
    """5-fold CV balanced accuracy of 5-NN metal/insulator classifier."""
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.model_selection import cross_val_score, StratifiedKFold

    valid = np.isfinite(band_gaps)
    if valid.sum() < 20:
        return {"balanced_accuracy": float("nan"), "f1_macro": float("nan")}

    X = features[valid]
    y = (band_gaps[valid] > 0.01).astype(int)

    if len(np.unique(y)) < 2:
        return {"balanced_accuracy": float("nan"), "f1_macro": float("nan")}

    knn = KNeighborsClassifier(n_neighbors=5)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    bal = cross_val_score(knn, X, y, cv=cv, scoring="balanced_accuracy")
    f1 = cross_val_score(knn, X, y, cv=cv, scoring="f1_macro")
    return {
        "balanced_accuracy": float(bal.mean()),
        "balanced_accuracy_std": float(bal.std()),
        "f1_macro": float(f1.mean()),
        "f1_macro_std": float(f1.std()),
    }


# ── Plotting ──────────────────────────────────────────────────────────────────

def _plot_property_sweep(
    results: dict, k_values: list[int], figures_dir: Path,
    emb_source: str,
) -> None:
    """2-panel line chart: band gap r and metal classification accuracy vs k."""
    methods_present = [m for m in COMPRESSION_METHODS if m in results]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    panels = [
        (
            "bandgap_r",
            "PC1–Band Gap Pearson r",
            lambda entry: entry.get("bandgap", {}).get("pc1_r", float("nan")),
        ),
        (
            "metal_acc",
            "Metal/Insulator Balanced Accuracy",
            lambda entry: entry.get("metal_cls", {}).get("balanced_accuracy", float("nan")),
        ),
    ]

    for ax, (key, ylabel, extract_fn) in zip(axes, panels):
        for method in methods_present:
            ks = sorted(results[method].keys())
            vals = [extract_fn(results[method][k]) for k in ks]
            ax.plot(
                ks, vals,
                marker=METHOD_MARKERS.get(method, "o"),
                linewidth=2, markersize=6,
                color=METHOD_COLORS.get(method, "gray"),
                label=METHOD_LABELS.get(method, method),
            )

        ax.set_xlabel("Compression dimension (k)", fontsize=FONT_SIZE_LABEL)
        ax.set_ylabel(ylabel, fontsize=FONT_SIZE_LABEL)
        ax.set_xticks(k_values)
        ax.tick_params(labelsize=FONT_SIZE_TICK)
        ax.legend(fontsize=FONT_SIZE_LEGEND)
        ax.grid(True, alpha=0.3)

    plt.tight_layout(rect=[0, 0, 1, 1])
    _save_figure_multi_format(fig, figures_dir / f"phase9_property_{emb_source}")
    plt.close(fig)
    logger.info("[Phase9-Prop] Plot saved for %s", emb_source)


def _json_safe(obj):
    if isinstance(obj, (np.floating, np.integer)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_json_safe(v) for v in obj]
    return obj


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Phase 9: Compression-method property correlation"
    )
    parser.add_argument("--parquet-dir", type=Path, default=DEFAULT_PARQUET_DIR)
    parser.add_argument("--figures-dir", type=Path, default=DEFAULT_FIGURES_DIR)
    parser.add_argument("--coherence-dir", type=Path, default=DEFAULT_COHERENCE_DIR)
    parser.add_argument("--n-structures", type=int, default=2000)
    parser.add_argument("--embeddings", nargs="+", default=EMBEDDING_SOURCES)
    parser.add_argument("--methods", nargs="+", default=COMPRESSION_METHODS)
    parser.add_argument("--k-values", nargs="+", type=int, default=K_VALUES)
    args = parser.parse_args()
    args.figures_dir.mkdir(parents=True, exist_ok=True)

    # Sample structures once
    logger.info("Sampling %d structures from Alexandria ...", args.n_structures)
    df_props = sample_structures_with_properties(
        args.parquet_dir, n_structures=args.n_structures,
    )
    logger.info("Sampled %d structures", len(df_props))

    # Extract band gaps aligned to mat_ids
    props = df_props.set_index("mat_id")
    bg_all = np.array([
        props.loc[mid, "band_gap_ind"] if mid in props.index else np.nan
        for mid in df_props["mat_id"]
    ])

    all_results: dict = {}

    for emb_source in args.embeddings:
        logger.info("=== Phase 9-Prop: %s embeddings ===", emb_source)
        results: dict[str, dict] = {}

        for method in args.methods:
            results[method] = {}
            for k in args.k_values:
                label = f"{emb_source}_{method}_k{k}"
                try:
                    emb_dict = _load_compressed(
                        emb_source, method, k, args.coherence_dir,
                    )
                except FileNotFoundError as e:
                    logger.warning("  Skipping %s: %s", label, e)
                    continue
                except Exception as e:
                    logger.warning("  Skipping %s: %s", label, e)
                    continue

                features, mat_ids = build_structure_embeddings(df_props, emb_dict)
                if len(features) < 20:
                    logger.warning("  Too few structures for %s (%d)", label, len(features))
                    continue

                bg = np.array([
                    props.loc[mid, "band_gap_ind"] if mid in props.index else np.nan
                    for mid in mat_ids
                ])

                bg_result = test_bandgap_correlation(features, bg)
                metal_result = test_metal_classification(features, bg)

                results[method][k] = {
                    "bandgap": bg_result,
                    "metal_cls": metal_result,
                    "n_structures": len(mat_ids),
                }

                logger.info(
                    "  %-12s k=%-3d  PC1_r=%+.4f  metal_acc=%.3f  (n=%d)",
                    METHOD_LABELS.get(method, method), k,
                    bg_result["pc1_r"],
                    metal_result["balanced_accuracy"],
                    len(mat_ids),
                )

        results["_n_structures"] = len(df_props)
        all_results[emb_source] = results
        _plot_property_sweep(results, args.k_values, args.figures_dir, emb_source)

    # Save JSON
    out_json = args.figures_dir / "phase9_property_correlation.json"
    with open(out_json, "w") as fh:
        json.dump(_json_safe(all_results), fh, indent=2)
    logger.info("[Phase9-Prop] Results saved → %s", out_json)

    # Save CSV
    rows = []
    for emb_source, results in all_results.items():
        for method, method_results in results.items():
            if method == "_n_structures":
                continue
            for k, entry in method_results.items():
                rows.append({
                    "embedding": emb_source,
                    "method": method,
                    "k": k,
                    "pc1_bandgap_r": entry.get("bandgap", {}).get("pc1_r", float("nan")),
                    "pc1_bandgap_p": entry.get("bandgap", {}).get("pc1_p", float("nan")),
                    "metal_balanced_acc": entry.get("metal_cls", {}).get("balanced_accuracy", float("nan")),
                    "metal_f1_macro": entry.get("metal_cls", {}).get("f1_macro", float("nan")),
                    "n_structures": entry.get("n_structures", 0),
                })
    df = pd.DataFrame(rows)
    csv_path = args.figures_dir / "phase9_property_correlation.csv"
    df.to_csv(csv_path, index=False)
    logger.info("[Phase9-Prop] CSV saved → %s", csv_path)

    logger.info("Phase 9-Prop complete.")


if __name__ == "__main__":
    main()
