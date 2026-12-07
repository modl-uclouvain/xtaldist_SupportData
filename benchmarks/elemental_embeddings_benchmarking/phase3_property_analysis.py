#!/usr/bin/env python3
"""
Phase 3: Property Clustering — Band Gap and Stability Analysis
==============================================================
Use xtaldist + Alexandria embeddings to analyze how well the metric space
encodes electronic and thermodynamic properties.

Validation tests:
  T3.1 - Band gap gradient: project sample structures, color by band gap
  T3.2 - Metal-insulator boundary classification

The phase uses structure-level embeddings (mean over sites) rather than
computing full AMD distances (too expensive for large datasets).

Usage:
    python phase3_property_analysis.py [--n-structures 2000]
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
sys.path.insert(0, str(_HERE.parent / "xtaldist-dev" / "src"))

from utils.embedding_utils import load_embeddings_h5, FEAT_COLS
from utils.plotting_utils import (
    plot_property_projection,
    plot_metal_insulator_boundary,
    plot_correlation_analysis,
    project_embeddings,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    stream=sys.stdout,
)
logger = logging.getLogger(__name__)

BASE = Path(__file__).parent.parent
_HERE = Path(__file__).parent
DEFAULT_PARQUET_DIR = BASE / "alexandria_parquet"
DEFAULT_OUTPUT_DIR = _HERE / "elemental_embeddings"
DEFAULT_FIGURES_DIR = _HERE / "figures"


# ── Sampling ─────────────────────────────────────────────────────────────────

def sample_structures_with_properties(
    parquet_dir: Path,
    n_structures: int = 2000,
    seed: int = 42,
    balanced: bool = True,
) -> pd.DataFrame:
    """
    Sample structures from Alexandria with their properties.
    Returns DataFrame with mat_id, e_above_hull, band_gap_ind, elements.

    If balanced=True, ensures equal representation of metals (band_gap<=0.01)
    and non-metals to prevent classification metrics from being dominated by
    the majority metal class.
    """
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
        logger.info(
            "Balanced sample: %d metals + %d non-metals = %d total",
            n_each, n_each, len(df_all),
        )
    else:
        logger.info("Sampled %d structures (unbalanced) for property analysis", len(df_all))

    return df_all


# ── Structure-level embedding via elemental mean ─────────────────────────────

def build_structure_embeddings(
    df: pd.DataFrame,
    emb_dict: dict[str, np.ndarray],
) -> tuple[np.ndarray, list[str]]:
    """
    For each structure, compute the mean of its elemental embeddings.

    Returns (feature_matrix, mat_ids) where feature_matrix is (n, d).
    """
    mat_ids, features = [], []

    for _, row in df.iterrows():
        elements = row["elements"]
        if isinstance(elements, str):
            import json as _json
            try:
                elements = _json.loads(elements)
            except Exception:
                elements = elements.split(",")

        vecs = [emb_dict[el] for el in elements if el in emb_dict]
        if not vecs:
            continue
        features.append(np.mean(vecs, axis=0))
        mat_ids.append(row["mat_id"])

    logger.info("Built structure-level embeddings for %d/%d structures", len(mat_ids), len(df))
    return np.array(features), mat_ids


# ── T3.1: Band Gap Gradient ──────────────────────────────────────────────────

def test_T3_1_bandgap_gradient(
    features: np.ndarray,
    mat_ids: list[str],
    df_props: pd.DataFrame,
    emb_label: str,
    figures_dir: Path,
):
    """Project structures in embedding space and color by band gap."""
    from scipy.stats import pearsonr

    logger.info("[T3.1] Band gap gradient analysis (%s) ...", emb_label)
    figures_dir.mkdir(parents=True, exist_ok=True)

    # Get band gaps aligned with mat_ids
    props = df_props.set_index("mat_id")
    bg = np.array([props.loc[mid, "band_gap_ind"] if mid in props.index else np.nan for mid in mat_ids])
    valid = np.isfinite(bg)

    if valid.sum() < 10:
        logger.warning("[T3.1] Not enough valid band gaps")
        return

    # Project using PCA (fast) and UMAP (quality)
    for method in ["pca", "umap"]:
        try:
            from sklearn.decomposition import PCA
            from sklearn.manifold import TSNE

            if method == "pca":
                pca = PCA(n_components=2, random_state=42)
                coords = pca.fit_transform(features)
            else:
                try:
                    import umap
                    reducer = umap.UMAP(n_components=2, random_state=42)
                    coords = reducer.fit_transform(features)
                except ImportError:
                    logger.warning("umap-learn not available, skipping UMAP")
                    continue

            # Color by band gap
            plot_property_projection(
                coords[valid], [m for m, v in zip(mat_ids, valid) if v],
                bg[valid],
                property_name="Band Gap (eV)",
                save_path=figures_dir / f"phase3_bandgap_{method}_{emb_label}.png",
                title=f"{emb_label} Embedding Space",
                cmap="plasma",
                vmin=0.0,
            )

            # Color by log(1 + band_gap) for better visualization
            log_bg = np.log1p(bg[valid])
            plot_property_projection(
                coords[valid], [m for m, v in zip(mat_ids, valid) if v],
                log_bg,
                property_name="log(1 + Band Gap)",
                save_path=figures_dir / f"phase3_bandgap_log_{method}_{emb_label}.png",
                title=f"{emb_label} Embedding Space",
                cmap="plasma",
            )

            # Metal vs non-metal
            is_metal = (bg <= 0.01).astype(bool)
            plot_metal_insulator_boundary(
                coords, is_metal,
                save_path=figures_dir / f"phase3_metal_insulator_{method}_{emb_label}.png",
                title=f"Metal-Insulator Boundary ({emb_label})",
            )

        except Exception as e:
            logger.warning("[T3.1] Projection %s failed: %s", method, e)

    # Correlation ratio η²: use PCA coords vs band gap
    try:
        pca = PCA(n_components=2, random_state=42)
        coords_all = pca.fit_transform(features)
        results = {}
        for dim_idx in range(2):
            coord_dim = coords_all[valid, dim_idx]
            r, pval = pearsonr(coord_dim, bg[valid])
            results[f"PC{dim_idx+1}_vs_bandgap"] = {"r": float(r), "p": float(pval)}
            logger.info("[T3.1] PCA dim%d vs band_gap: r=%.4f, p=%.2e", dim_idx + 1, r, pval)

        with open(figures_dir / f"phase3_t3_1_correlation_{emb_label}.json", "w") as f:
            json.dump(results, f, indent=2)

        plot_correlation_analysis(
            coords_all[valid, 0], bg[valid],
            xlabel="PC1 Coordinate",
            ylabel="Band Gap (eV)",
            save_path=figures_dir / f"phase3_bandgap_correlation_{emb_label}.png",
            title=f"Band Gap Correlation ({emb_label})",
        )

    except Exception as e:
        logger.warning("[T3.1] Correlation analysis failed: %s", e)


# ── T3.2: Metal-Insulator Classification ─────────────────────────────────────

def test_T3_2_metal_classification(
    features: np.ndarray,
    mat_ids: list[str],
    df_props: pd.DataFrame,
    emb_label: str,
    figures_dir: Path,
):
    """Binary classification: Metal vs Non-metal using k-NN (balanced metrics)."""
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.model_selection import cross_val_score, train_test_split, StratifiedKFold
    from sklearn.metrics import classification_report, balanced_accuracy_score, f1_score

    logger.info("[T3.2] Metal-insulator classification (%s) ...", emb_label)

    props = df_props.set_index("mat_id")
    bg = np.array([props.loc[mid, "band_gap_ind"] if mid in props.index else np.nan for mid in mat_ids])
    valid = np.isfinite(bg)

    if valid.sum() < 20:
        logger.warning("[T3.2] Not enough structures")
        return

    X = features[valid]
    y = (bg[valid] > 0.01).astype(int)  # 1 = non-metal, 0 = metal

    n_metal = int((y == 0).sum())
    n_nonmetal = int((y == 1).sum())
    logger.info("[T3.2] Class distribution: %d metals, %d non-metals", n_metal, n_nonmetal)

    if len(np.unique(y)) < 2:
        logger.warning("[T3.2] Only one class present, skipping")
        return

    knn = KNeighborsClassifier(n_neighbors=5)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    # Use balanced_accuracy as primary metric to penalise imbalance
    bal_scores = cross_val_score(knn, X, y, cv=cv, scoring="balanced_accuracy")
    acc_scores  = cross_val_score(knn, X, y, cv=cv, scoring="accuracy")
    f1_scores   = cross_val_score(knn, X, y, cv=cv, scoring="f1_macro")
    logger.info(
        "[T3.2] (%s)  balanced_acc=%.4f  accuracy=%.4f  f1_macro=%.4f",
        emb_label, bal_scores.mean(), acc_scores.mean(), f1_scores.mean(),
    )

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2,
                                               random_state=42, stratify=y)
    knn.fit(X_tr, y_tr)
    y_pred = knn.predict(X_te)
    report = classification_report(y_te, y_pred, output_dict=True)

    results = {
        "label": emb_label,
        "n_metal": n_metal,
        "n_nonmetal": n_nonmetal,
        "cv_balanced_accuracy_mean": float(bal_scores.mean()),
        "cv_balanced_accuracy_std": float(bal_scores.std()),
        "cv_accuracy_mean": float(acc_scores.mean()),
        "cv_accuracy_std": float(acc_scores.std()),
        "cv_f1_macro_mean": float(f1_scores.mean()),
        "cv_f1_macro_std": float(f1_scores.std()),
        "classification_report": report,
    }
    with open(figures_dir / f"phase3_t3_2_classification_{emb_label}.json", "w") as f:
        json.dump(results, f, indent=2)


# ── Stability projection ─────────────────────────────────────────────────────

def plot_stability_projection(
    features: np.ndarray,
    mat_ids: list[str],
    df_props: pd.DataFrame,
    emb_label: str,
    figures_dir: Path,
):
    """Project structures colored by e_above_hull."""
    props = df_props.set_index("mat_id")
    ehull = np.array([props.loc[mid, "e_above_hull"] if mid in props.index else np.nan for mid in mat_ids])
    valid = np.isfinite(ehull)

    try:
        from sklearn.decomposition import PCA
        pca = PCA(n_components=2, random_state=42)
        coords = pca.fit_transform(features)

        plot_property_projection(
            coords[valid], [m for m, v in zip(mat_ids, valid) if v],
            np.clip(ehull[valid], 0, 1.0),  # clip for visualization
            property_name="e_above_hull (eV/atom, clipped at 1.0)",
            save_path=figures_dir / f"phase3_stability_projection_{emb_label}.png",
            title=f"Stability in {emb_label} Embedding Space",
            cmap="RdYlGn_r",
            vmin=0.0,
            vmax=0.5,
        )
    except Exception as e:
        logger.warning("Stability projection failed: %s", e)


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Phase 3: Property analysis")
    parser.add_argument("--parquet-dir", type=Path, default=DEFAULT_PARQUET_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--figures-dir", type=Path, default=DEFAULT_FIGURES_DIR)
    parser.add_argument("--n-structures", type=int, default=2000)
    parser.add_argument("--skip-tests", action="store_true")
    args = parser.parse_args()

    args.figures_dir.mkdir(parents=True, exist_ok=True)

    # Sample structures
    df_props = sample_structures_with_properties(args.parquet_dir, n_structures=args.n_structures)

    # Run for global and hull embeddings
    for emb_name, emb_file in [
        ("global", args.output_dir / "global_mean_embeddings.h5"),
        ("hull", args.output_dir / "hull_mean_embeddings.h5"),
    ]:
        if not emb_file.exists():
            logger.warning("Embedding file not found: %s, skipping.", emb_file)
            continue

        logger.info("=== %s embeddings ===", emb_name)
        emb_dict = load_embeddings_h5(emb_file)
        features, mat_ids = build_structure_embeddings(df_props, emb_dict)

        if len(features) < 10:
            logger.warning("Not enough features for %s", emb_name)
            continue

        if not args.skip_tests:
            test_T3_1_bandgap_gradient(features, mat_ids, df_props, emb_name, args.figures_dir)
            test_T3_2_metal_classification(features, mat_ids, df_props, emb_name, args.figures_dir)
            plot_stability_projection(features, mat_ids, df_props, emb_name, args.figures_dir)

    logger.info("Phase 3 complete.")


if __name__ == "__main__":
    main()
