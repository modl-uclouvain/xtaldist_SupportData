#!/usr/bin/env python3
"""
Phase 2: Stable-Only Manifold — Convex Hull Elemental Embeddings
=================================================================
Filter Alexandria structures to those on or near the convex hull
(e_above_hull < threshold), then recompute aggregated elemental embeddings
using only these stable structures.

Validation tests:
  T2.1 - k-NN classifier: can hull-restricted embeddings predict stability?
  T2.2 - "Ghost of Stability": nearest neighbor of unstable structures in hull space

Usage:
    python phase2_hull_embeddings.py [--hull-threshold 0.05] [--n-structures 1000]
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

from utils.embedding_utils import (
    MODELS, FEAT_COLS,
    ElementAggregator, build_concatenated,
    z_normalize, l2_normalize,
    save_embeddings_h5, load_embeddings_h5,
    load_normalization_params,
    get_element_info,
)
from utils.plotting_utils import (
    plot_elemental_projection,
    plot_property_projection,
    plot_knn_comparison,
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
DEFAULT_ATOMIC_DIR = BASE / "alexandria_atomic_features"
DEFAULT_PARQUET_DIR = BASE / "alexandria_parquet"
DEFAULT_OUTPUT_DIR = _HERE / "elemental_embeddings"
DEFAULT_FIGURES_DIR = _HERE / "figures"


# ── Step 1: Build hull mat_id set ────────────────────────────────────────────

def collect_hull_mat_ids(parquet_dir: Path, threshold_ev: float = 0.05) -> set[str]:
    """
    Read all Alexandria parquets and collect mat_ids with e_above_hull <= threshold.

    Parameters
    ----------
    threshold_ev : e_above_hull threshold in eV/atom (default 50 meV/atom = 0.05 eV)
    """
    parquets = sorted(parquet_dir.glob("alexandria_*.parquet"))
    if not parquets:
        raise FileNotFoundError(f"No Alexandria parquets found in {parquet_dir}")
    logger.info("Found %d Alexandria parquet files", len(parquets))

    hull_ids = set()
    all_ids = set()
    for f in parquets:
        df = pd.read_parquet(f, columns=["mat_id", "e_above_hull"])
        all_ids.update(df["mat_id"].tolist())
        on_hull = df[df["e_above_hull"] <= threshold_ev]["mat_id"]
        hull_ids.update(on_hull.tolist())
        del df
        import gc; gc.collect()

    logger.info(
        "Hull filter (≤%.0f meV/atom): %d / %d structures (%.1f%%)",
        threshold_ev * 1000,
        len(hull_ids),
        len(all_ids),
        100.0 * len(hull_ids) / max(len(all_ids), 1),
    )
    return hull_ids


# ── Step 2: Aggregate hull-only ──────────────────────────────────────────────

def aggregate_hull_files(atomic_dir: Path, hull_ids: set) -> ElementAggregator:
    """Stream through atomic feature parquets, only including hull structures."""
    files = sorted(atomic_dir.glob("atomic_mv1_alexandria_*.parquet"))
    logger.info("Processing %d atomic feature files (hull filter active) ...", len(files))

    agg = ElementAggregator()
    for i, f in enumerate(files):
        logger.info("[%d/%d] %s ...", i + 1, len(files), f.name)
        df = pd.read_parquet(f, columns=["mat_id", "element"] + FEAT_COLS)
        agg.add_dataframe(df, mat_id_filter=hull_ids)
        del df
        import gc; gc.collect()

    logger.info("Hull aggregation complete. Elements found: %d", len(agg.sums))
    return agg


# ── Step 3: Build and save hull embeddings ───────────────────────────────────

def build_hull_embeddings(agg: ElementAggregator, output_dir: Path,
                          global_z_params_path: Path):
    """
    Build hull embeddings using the SAME Z-normalization parameters as Phase 1.
    This ensures the hull embeddings live in the same coordinate space.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    means_per_model = agg.compute_means()
    stds_per_model = agg.compute_stds()

    raw_mean_concat = build_concatenated(means_per_model)
    raw_std_concat = build_concatenated(stds_per_model)

    # Use Phase 1 normalization params for comparability
    if global_z_params_path.exists():
        logger.info("Using Phase 1 normalization params from %s", global_z_params_path)
        z_params = load_normalization_params(global_z_params_path)
        z_mean_concat, _ = z_normalize(raw_mean_concat, params=z_params)
        z_std_concat, _ = z_normalize(raw_std_concat, params=z_params)
    else:
        logger.warning("Phase 1 normalization params not found, computing from hull data.")
        z_mean_concat, z_params = z_normalize(raw_mean_concat)
        z_std_concat, _ = z_normalize(raw_std_concat, params=z_params)

    final_concat = l2_normalize(z_mean_concat)

    save_embeddings_h5(
        output_dir / "hull_mean_embeddings.h5",
        concatenated=final_concat,
        per_model=means_per_model,
    )
    save_embeddings_h5(
        output_dir / "hull_std_embeddings.h5",
        concatenated=z_std_concat,
        per_model=stds_per_model,
    )
    logger.info("Hull embeddings saved.")
    return final_concat


# ── T2.1: k-NN Stability Classifier ─────────────────────────────────────────

def test_T2_1_knn_stability(
    global_emb: dict,
    hull_emb: dict,
    parquet_dir: Path,
    atomic_dir: Path,
    figures_dir: Path,
    n_structures: int = 1000,
    hull_threshold: float = 0.05,
):
    """
    k-NN classifier: given a distance matrix, predict whether a structure is
    on or above the hull. Compare global vs hull-restricted embeddings.
    """
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.model_selection import cross_val_score
    from sklearn.preprocessing import LabelEncoder
    import json

    logger.info("[T2.1] k-NN stability classifier ...")

    # Sample structures balanced between hull/non-hull
    parquets = sorted(parquet_dir.glob("alexandria_*.parquet"))
    hull_sample, non_hull_sample = [], []

    for f in parquets:
        df = pd.read_parquet(f, columns=["mat_id", "e_above_hull"])
        on = df[df["e_above_hull"] <= hull_threshold]["mat_id"].tolist()
        off = df[df["e_above_hull"] > 0.5]["mat_id"].tolist()
        hull_sample.extend(on[:n_structures // (2 * len(parquets)) + 1])
        non_hull_sample.extend(off[:n_structures // (2 * len(parquets)) + 1])
        del df

    rng = np.random.default_rng(42)
    n_each = min(n_structures // 2, len(hull_sample), len(non_hull_sample))
    hull_ids = list(rng.choice(hull_sample, size=n_each, replace=False))
    non_hull_ids = list(rng.choice(non_hull_sample, size=n_each, replace=False))
    all_ids = hull_ids + non_hull_ids
    labels = [1] * n_each + [0] * n_each

    logger.info("[T2.1] Collected %d hull + %d non-hull structures", n_each, n_each)

    # Load element distributions per structure
    id_to_elements = {}
    for f in sorted(atomic_dir.glob("atomic_mv1_alexandria_*.parquet")):
        df = pd.read_parquet(f, columns=["mat_id", "element"])
        df = df[df["mat_id"].isin(set(all_ids))]
        for mid, grp in df.groupby("mat_id"):
            id_to_elements[mid] = grp["element"].unique().tolist()
        del df
        if len(id_to_elements) >= len(all_ids):
            break

    # Build structure-level features = mean of elemental embeddings present in structure
    def struct_feature(mat_id, emb_dict):
        elements = id_to_elements.get(mat_id, [])
        vecs = [emb_dict[el] for el in elements if el in emb_dict]
        if not vecs:
            return None
        return np.mean(vecs, axis=0)

    results = []
    for emb_name, emb_dict in [("Global Embeddings", global_emb), ("Hull Embeddings", hull_emb)]:
        features, valid_labels = [], []
        for mat_id, label in zip(all_ids, labels):
            f = struct_feature(mat_id, emb_dict)
            if f is not None:
                features.append(f)
                valid_labels.append(label)

        if len(features) < 10:
            logger.warning("[T2.1] Not enough valid features for %s", emb_name)
            continue

        X = np.array(features)
        y = np.array(valid_labels)

        knn = KNeighborsClassifier(n_neighbors=5, metric="euclidean")
        scores = cross_val_score(knn, X, y, cv=5, scoring="accuracy")
        acc = scores.mean()
        logger.info("[T2.1] %s: k-NN accuracy = %.4f ± %.4f", emb_name, acc, scores.std())
        results.append({"label": emb_name, "accuracy": float(acc), "std": float(scores.std())})

    with open(figures_dir / "phase2_t2_1_knn_results.json", "w") as f:
        json.dump(results, f, indent=2)

    if results:
        plot_knn_comparison(results, figures_dir / "phase2_knn_results",
                            title="k-NN Stability Classification: Global vs Hull Embeddings")

    # ── Interactive UMAP coloured by e_above_hull ──────────────────────────
    logger.info("[T2.1] Building interactive stability UMAP ...")
    meta = _fetch_metadata(set(all_ids), parquet_dir)
    for emb_name, emb_dict in [("Global", global_emb), ("Hull", hull_emb)]:
        feat_list, ids_list, ehull_list, form_list, spg_list = [], [], [], [], []
        for mid in all_ids:
            v = struct_feature(mid, emb_dict)
            if v is not None and mid in meta:
                feat_list.append(v)
                ids_list.append(mid)
                ehull_list.append(meta[mid]["e_above_hull"])
                form_list.append(meta[mid]["formula"])
                spg_list.append(meta[mid]["spg"])
        if len(feat_list) < 5:
            continue
        _plot_stability_umap_interactive(
            features=np.array(feat_list),
            mat_ids=ids_list,
            e_above_hull_vals=ehull_list,
            formulas=form_list,
            spgs=spg_list,
            figures_dir=figures_dir,
            emb_name=emb_name,
        )


# ── T2.2: Ghost of Stability ─────────────────────────────────────────────────

def test_T2_2_ghost_of_stability(
    hull_emb: dict,
    parquet_dir: Path,
    atomic_dir: Path,
    figures_dir: Path,
    n_test: int = 100,
    hull_threshold: float = 0.05,
):
    """
    For each unstable test structure, find its nearest neighbor in hull-embedding space.
    Report if the NN is a known stable structure.
    """
    logger.info("[T2.2] Ghost of Stability test ...")

    parquets = sorted(parquet_dir.glob("alexandria_*.parquet"))
    hull_df_parts, unstable_df_parts = [], []

    for f in parquets:
        df = pd.read_parquet(f, columns=["mat_id", "e_above_hull"])
        hull_df_parts.append(df[df["e_above_hull"] <= hull_threshold][["mat_id"]])
        unstable_df_parts.append(df[df["e_above_hull"] > 0.5][["mat_id"]])
        del df

    hull_ids = set(pd.concat(hull_df_parts)["mat_id"].tolist())
    unstable_ids = pd.concat(unstable_df_parts)["mat_id"].tolist()

    rng = np.random.default_rng(42)
    test_ids = list(rng.choice(unstable_ids, size=min(n_test, len(unstable_ids)), replace=False))

    # Build structure-level embedding (mean of elemental embeddings)
    id_to_elements = {}
    all_query = set(test_ids)
    for f in sorted(atomic_dir.glob("atomic_mv1_alexandria_*.parquet")):
        df = pd.read_parquet(f, columns=["mat_id", "element"])
        df = df[df["mat_id"].isin(all_query)]
        for mid, grp in df.groupby("mat_id"):
            id_to_elements[mid] = grp["element"].unique().tolist()
        if len(id_to_elements) >= len(all_query):
            break

    def struct_vec(mat_id):
        elements = id_to_elements.get(mat_id, [])
        vecs = [hull_emb[el] for el in elements if el in hull_emb]
        return np.mean(vecs, axis=0) if vecs else None

    test_vecs = [(mid, struct_vec(mid)) for mid in test_ids]
    test_vecs = [(mid, v) for mid, v in test_vecs if v is not None]

    # Build hull reference set (sample for speed)
    hull_sample = list(rng.choice(list(hull_ids), size=min(5000, len(hull_ids)), replace=False))
    hull_id_to_elements = {}
    for f in sorted(atomic_dir.glob("atomic_mv1_alexandria_*.parquet")):
        df = pd.read_parquet(f, columns=["mat_id", "element"])
        df = df[df["mat_id"].isin(set(hull_sample))]
        for mid, grp in df.groupby("mat_id"):
            hull_id_to_elements[mid] = grp["element"].unique().tolist()
        if len(hull_id_to_elements) >= len(hull_sample):
            break

    hull_vecs = []
    hull_mat_ids = []
    for mid in hull_sample:
        v = struct_vec_from_dict(mid, hull_id_to_elements, hull_emb)
        if v is not None:
            hull_vecs.append(v)
            hull_mat_ids.append(mid)

    if not hull_vecs:
        logger.warning("[T2.2] No hull reference vectors built.")
        return

    hull_mat = np.stack(hull_vecs)  # (n_hull, d)

    nn_results = []
    nn_pairs = []  # (q_idx, h_idx, dist) for UMAP arrows
    for q_idx, (mid, qvec) in enumerate(test_vecs):
        dists = np.linalg.norm(hull_mat - qvec[None, :], axis=1)
        nn_idx = int(np.argmin(dists))
        nn_mat_id = hull_mat_ids[nn_idx]
        dist_val = float(dists[nn_idx])
        nn_results.append({"query": mid, "nearest_hull": nn_mat_id, "distance": dist_val})
        nn_pairs.append((q_idx, nn_idx, dist_val))

    # Fetch metadata for JSON enrichment and UMAP
    all_meta_ids = set([mid for mid, _ in test_vecs] + hull_mat_ids)
    meta_lookup = _fetch_metadata(all_meta_ids, parquet_dir)

    # Enrich JSON with formula and spg info
    enriched_results = []
    for res in nn_results[:50]:
        q_meta = meta_lookup.get(res["query"], {})
        h_meta = meta_lookup.get(res["nearest_hull"], {})
        enriched_results.append({
            "query": res["query"],
            "query_formula": q_meta.get("formula", "?"),
            "query_spg": q_meta.get("spg", "?"),
            "query_e_above_hull": round(q_meta.get("e_above_hull", float("nan")), 5),
            "nearest_hull": res["nearest_hull"],
            "nearest_hull_formula": h_meta.get("formula", "?"),
            "nearest_hull_spg": h_meta.get("spg", "?"),
            "nearest_hull_e_above_hull": round(h_meta.get("e_above_hull", 0.0), 5),
            "distance_in_embedding_space": round(res["distance"], 6),
        })
    with open(figures_dir / "phase2_t2_2_ghost_of_stability.json", "w") as f:
        json.dump(enriched_results, f, indent=2)

    logger.info("[T2.2] Saved nearest-neighbor results for %d unstable structures (enriched with formula/spg).", len(nn_results))

    # ── Interactive UMAP with arrows ──────────────────────────────────────────
    logger.info("[T2.2] Building interactive ghost-of-stability UMAP ...")

    query_meta = []
    for mid, _ in test_vecs:
        m = meta_lookup.get(mid, {})
        query_meta.append({"mat_id": mid, "formula": m.get("formula", mid),
                           "spg": m.get("spg", "?"), "e_above_hull": m.get("e_above_hull", float("nan"))})

    hull_meta_list = []
    for mid in hull_mat_ids:
        m = meta_lookup.get(mid, {})
        hull_meta_list.append({"mat_id": mid, "formula": m.get("formula", mid),
                               "spg": m.get("spg", "?"), "e_above_hull": m.get("e_above_hull", 0.0)})

    q_vecs_arr = np.stack([v for _, v in test_vecs])

    _plot_ghost_umap_interactive(
        query_vecs=q_vecs_arr,
        query_meta=query_meta,
        hull_vecs=hull_mat,
        hull_meta=hull_meta_list,
        nn_pairs=nn_pairs,
        figures_dir=figures_dir,
    )


# ── Metadata helper ─────────────────────────────────────────────────────────

def _fetch_metadata(mat_ids: set, parquet_dir: Path) -> dict[str, dict]:
    """
    Read formula, spg, e_above_hull for a set of mat_ids from the parquet files.
    Returns dict: mat_id -> {formula, spg, e_above_hull}
    """
    meta = {}
    for f in sorted(parquet_dir.glob("alexandria_*.parquet")):
        df = pd.read_parquet(f, columns=["mat_id", "formula", "spg", "e_above_hull"])
        df = df[df["mat_id"].isin(mat_ids)]
        for _, row in df.iterrows():
            meta[row["mat_id"]] = {
                "formula": row["formula"],
                "spg": int(row["spg"]),
                "e_above_hull": float(row["e_above_hull"]),
            }
        del df
        if len(meta) >= len(mat_ids):
            break
    return meta


# ── Interactive UMAP: T2.1 stability ─────────────────────────────────────────

def _plot_stability_umap_interactive(
    features: np.ndarray,
    mat_ids: list,
    e_above_hull_vals: list,
    formulas: list,
    spgs: list,
    figures_dir: Path,
    emb_name: str = "Hull",
):
    """Interactive Plotly UMAP of structures colored by e_above_hull."""
    try:
        import umap as umap_lib
        reducer = umap_lib.UMAP(n_components=2, random_state=42, n_neighbors=15, min_dist=0.1)
        coords = reducer.fit_transform(features)
        method = "UMAP"
    except ImportError:
        from sklearn.decomposition import PCA
        coords = PCA(n_components=2, random_state=42).fit_transform(features)
        method = "PCA"

    # Color scheme: green (<50 meV), lime-orange (50-500 meV), red (>500 meV)
    def get_color(e):
        if e < 0.05:
            return "#00cc00"  # solid green
        elif e > 0.5:
            return "#cc0000"  # solid red
        else:
            # lime to orange for 0.05-0.5 eV
            frac = (e - 0.05) / (0.5 - 0.05)
            return f"hsl({120 - frac * 60}, 100%, 50%)"  # hue from 120 (lime) to 60 (orange)

    colors = [get_color(e) for e in e_above_hull_vals]

    try:
        import plotly.graph_objects as go
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        # Plotly interactive version
        custom = [[f, m, int(s), round(e, 5)]
                  for f, m, s, e in zip(formulas, mat_ids, spgs, e_above_hull_vals)]

        fig = go.Figure(data=go.Scatter(
            x=coords[:, 0],
            y=coords[:, 1],
            mode="markers",
            marker=dict(
                color=colors,
                size=7,
                opacity=0.8,
                line=dict(width=0.3, color="white"),
            ),
            customdata=custom,
            hovertemplate=(
                "<b>%{customdata[0]}</b><br>"
                "mat_id: %{customdata[1]}<br>"
                "Space group: %{customdata[2]}<br>"
                "e_above_hull: %{customdata[3]:.4f} eV/atom"
                "<extra></extra>"
            ),
        ))

        fig.update_layout(
            title=f"T2.1: Structures in {emb_name} Embedding Space — colored by stability",
            xaxis_title=f"{method} dim 1",
            yaxis_title=f"{method} dim 2",
            hovermode="closest",
            font=dict(size=14),
            width=950, height=750,
            template="plotly_white",
        )

        tag = emb_name.lower().replace(" ", "_")
        html_path = figures_dir / f"phase2_t2_1_stability_umap_{tag}_interactive.html"
        fig.write_html(str(html_path))
        logger.info("Saved %s", html_path)

        # Static matplotlib version for JPG/PNG/SVG
        fig_mpl, ax = plt.subplots(figsize=(12, 9), dpi=100)
        scatter = ax.scatter(coords[:, 0], coords[:, 1], c=colors, s=50, alpha=0.8, edgecolors="white", linewidth=0.3)
        ax.set_xlabel(f"{method} dim 1", fontsize=14, fontweight="bold")
        ax.set_ylabel(f"{method} dim 2", fontsize=14, fontweight="bold")
        ax.set_title(f"T2.1: Structures in {emb_name} Embedding Space — colored by stability",
                     fontsize=16, fontweight="bold", pad=20)
        # Add legend
        from matplotlib.patches import Patch
        legend_elements = [
            Patch(facecolor="#00cc00", edgecolor="white", label="Stable (<50 meV)"),
            Patch(facecolor="#ffff00", edgecolor="white", label="Metastable (50-500 meV)"),
            Patch(facecolor="#cc0000", edgecolor="white", label="Unstable (>500 meV)"),
        ]
        ax.legend(handles=legend_elements, loc="upper right", fontsize=11)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()

        from utils.plotting_utils import _save_figure_multi_format
        static_path = figures_dir / f"phase2_t2_1_stability_umap_{tag}"
        _save_figure_multi_format(fig_mpl, static_path)
        plt.close(fig_mpl)

    except ImportError:
        logger.warning("Plotly/matplotlib not available, skipping stability UMAP")


# ── Interactive UMAP: T2.2 ghost of stability arrows ─────────────────────────

def _plot_ghost_umap_interactive(
    query_vecs: np.ndarray,
    query_meta: list,   # list of {mat_id, formula, spg, e_above_hull}
    hull_vecs: np.ndarray,
    hull_meta: list,
    nn_pairs: list,     # list of (q_idx, h_idx, distance)
    figures_dir: Path,
):
    """Interactive Plotly UMAP with arrows from each ghost to its nearest hull NN."""
    try:
        import umap as umap_lib
        all_vecs = np.vstack([query_vecs, hull_vecs])
        reducer = umap_lib.UMAP(n_components=2, random_state=42, n_neighbors=15, min_dist=0.1)
        all_coords = reducer.fit_transform(all_vecs)
        method = "UMAP"
    except ImportError:
        from sklearn.decomposition import PCA
        all_vecs = np.vstack([query_vecs, hull_vecs])
        all_coords = PCA(n_components=2, random_state=42).fit_transform(all_vecs)
        method = "PCA"

    n_query = len(query_vecs)
    q_coords = all_coords[:n_query]
    h_coords = all_coords[n_query:]

    try:
        import plotly.graph_objects as go

        # ── Hull reference points ──────────────────────────────────────────────
        hull_custom = [[m["formula"], m["mat_id"], m.get("spg", "?"), round(m["e_above_hull"], 5)]
                       for m in hull_meta]
        trace_hull = go.Scatter(
            x=h_coords[:, 0], y=h_coords[:, 1],
            mode="markers",
            name="Stable (hull)",
            marker=dict(color="#1f77b4", size=8, opacity=0.6, line=dict(width=0.5, color="white")),
            customdata=hull_custom,
            hovertemplate=(
                "<b>[STABLE] %{customdata[0]}</b><br>"
                "mat_id: %{customdata[1]}<br>"
                "Space group: %{customdata[2]}<br>"
                "e_above_hull: %{customdata[3]:.4f} eV/atom"
                "<extra></extra>"
            ),
        )

        # ── Ghost (unstable) points ───────────────────────────────────────────
        q_custom = [[m["formula"], m["mat_id"], m.get("spg", "?"), round(m["e_above_hull"], 5)]
                    for m in query_meta]
        trace_ghost = go.Scatter(
            x=q_coords[:, 0], y=q_coords[:, 1],
            mode="markers",
            name="Unstable (ghost)",
            marker=dict(color="#d62728", size=10, opacity=0.85,
                        symbol="diamond", line=dict(width=0.5, color="white")),
            customdata=q_custom,
            hovertemplate=(
                "<b>[GHOST] %{customdata[0]}</b><br>"
                "mat_id: %{customdata[1]}<br>"
                "Space group: %{customdata[2]}<br>"
                "e_above_hull: %{customdata[3]:.4f} eV/atom"
                "<extra></extra>"
            ),
        )

        # ── Arrow lines (ghost → hull NN) + midpoint hover showing distance ──
        arrow_x, arrow_y = [], []
        mid_x, mid_y, mid_custom = [], [], []

        for q_idx, h_idx, dist in nn_pairs:
            qx, qy = float(q_coords[q_idx, 0]), float(q_coords[q_idx, 1])
            hx, hy = float(h_coords[h_idx, 0]), float(h_coords[h_idx, 1])
            # Line segment with None separator
            arrow_x += [qx, hx, None]
            arrow_y += [qy, hy, None]
            # Midpoint for distance hover
            mid_x.append((qx + hx) / 2)
            mid_y.append((qy + hy) / 2)
            qf = query_meta[q_idx]["formula"]
            hf = hull_meta[h_idx]["formula"]
            q_spg = query_meta[q_idx].get("spg", "?")
            h_spg = hull_meta[h_idx].get("spg", "?")
            mid_custom.append([round(dist, 6), qf, q_spg, hf, h_spg])

        trace_arrows = go.Scatter(
            x=arrow_x, y=arrow_y,
            mode="lines",
            name="Ghost → NN arrow",
            line=dict(color="rgba(150,150,150,0.45)", width=1.2),
            hoverinfo="skip",
        )

        trace_midpoints = go.Scatter(
            x=mid_x, y=mid_y,
            mode="markers",
            name="Arrow distance",
            marker=dict(color="rgba(0,0,0,0)", size=10),
            customdata=mid_custom,
            hovertemplate=(
                "<b>Distance: %{customdata[0]:.6f}</b><br>"
                "Ghost: %{customdata[1]} (spg %{customdata[2]})<br>"
                "NN: %{customdata[3]} (spg %{customdata[4]})"
                "<extra></extra>"
            ),
        )

        fig = go.Figure(data=[trace_arrows, trace_hull, trace_ghost, trace_midpoints])
        fig.update_layout(
            title=("T2.2: Ghost of Stability — Unstable structures mapped to Hull embedding space<br>"
                   "<sup>Arrows connect each ghost (red ◆) to its nearest stable neighbor (blue ●). "
                   "Hover arrow midpoint to see distance.</sup>"),
            xaxis_title=f"{method} dim 1",
            yaxis_title=f"{method} dim 2",
            hovermode="closest",
            font=dict(size=13),
            width=1050, height=800,
            template="plotly_white",
            legend=dict(x=0.01, y=0.99),
        )

        html_path = figures_dir / "phase2_t2_2_ghost_of_stability_interactive.html"
        fig.write_html(str(html_path))
        logger.info("Saved %s", html_path)
    except ImportError:
        logger.warning("Plotly not available, skipping interactive ghost UMAP")


def struct_vec_from_dict(mat_id, id_to_elements, emb_dict):
    elements = id_to_elements.get(mat_id, [])
    vecs = [emb_dict[el] for el in elements if el in emb_dict]
    return np.mean(vecs, axis=0) if vecs else None


# ── Comparison projection ────────────────────────────────────────────────────

def plot_global_vs_hull(global_emb: dict, hull_emb: dict, element_info: dict, figures_dir: Path):
    """Side-by-side UMAP projection: global vs hull embeddings."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(18, 7))
    for ax, (emb, title) in zip(axes, [(global_emb, "Global"), (hull_emb, "Hull-Only")]):
        symbols = sorted(emb.keys())
        mat = np.stack([emb[s] for s in symbols])
        try:
            import umap
            reducer = umap.UMAP(n_components=2, random_state=42, n_neighbors=15, min_dist=0.1)
            coords = reducer.fit_transform(mat)
            method = "UMAP"
        except ImportError:
            logger.warning("UMAP not available, falling back to PCA")
            from sklearn.decomposition import PCA
            pca = PCA(n_components=2, random_state=42)
            coords = pca.fit_transform(mat)
            method = "PCA"
        colors = ["#e6194b" if element_info.get(s, {}).get("is_metal", False) else "#3cb44b" for s in symbols]
        ax.scatter(coords[:, 0], coords[:, 1], c=colors, s=50, alpha=0.8)
        for i, sym in enumerate(symbols):
            ax.annotate(sym, (coords[i, 0], coords[i, 1]), fontsize=5, ha="center", va="bottom")
        ax.set_title(f"{title} Embeddings ({method})")
        ax.set_xlabel(f"{method} dim 1")
        ax.set_ylabel(f"{method} dim 2")

    import matplotlib.patches as mpatches
    handles = [mpatches.Patch(color="#e6194b", label="Metal"),
               mpatches.Patch(color="#3cb44b", label="Non-metal")]
    fig.legend(handles=handles, loc="lower center", ncol=2, fontsize=8)
    plt.tight_layout()
    save_path = figures_dir / "phase2_global_vs_hull_comparison"
    from utils.plotting_utils import _save_figure_multi_format, FONT_SIZE_TITLE, FONT_SIZE_LABEL, FONT_SIZE_TICK, FONT_SIZE_LEGEND
    _save_figure_multi_format(fig, save_path)
    plt.close(fig)
    logger.info("Saved %s", save_path)


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Phase 2: Hull-restricted elemental embeddings")
    parser.add_argument("--parquet-dir", type=Path, default=DEFAULT_PARQUET_DIR)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_ATOMIC_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--figures-dir", type=Path, default=DEFAULT_FIGURES_DIR)
    parser.add_argument("--hull-threshold", type=float, default=0.05,
                        help="e_above_hull threshold in eV/atom (default 50 meV/atom)")
    parser.add_argument("--n-structures", type=int, default=1000,
                        help="Number of structures for k-NN test")
    parser.add_argument("--skip-aggregation", action="store_true")
    parser.add_argument("--skip-tests", action="store_true")
    args = parser.parse_args()

    if args.skip_aggregation:
        hull_path = args.output_dir / "hull_mean_embeddings.h5"
        if not hull_path.exists():
            logger.error("--skip-aggregation set but %s does not exist", hull_path)
            sys.exit(1)
        logger.info("Loading existing hull embeddings from %s ...", hull_path)
        hull_emb = load_embeddings_h5(hull_path)
    else:
        hull_ids = collect_hull_mat_ids(args.parquet_dir, threshold_ev=args.hull_threshold)
        agg = aggregate_hull_files(args.data_dir, hull_ids)
        z_params_path = args.output_dir / "normalization_params.json"
        hull_emb = build_hull_embeddings(agg, args.output_dir, z_params_path)

    element_info = get_element_info()

    if not args.skip_tests:
        global_path = args.output_dir / "global_mean_embeddings.h5"
        if not global_path.exists():
            logger.warning("Global embeddings not found at %s; skipping comparison tests.", global_path)
        else:
            global_emb = load_embeddings_h5(global_path)
            plot_global_vs_hull(global_emb, hull_emb, element_info, args.figures_dir)
            test_T2_1_knn_stability(global_emb, hull_emb, args.parquet_dir, args.data_dir,
                                    args.figures_dir, n_structures=args.n_structures,
                                    hull_threshold=args.hull_threshold)
            test_T2_2_ghost_of_stability(hull_emb, args.parquet_dir, args.data_dir,
                                         args.figures_dir, hull_threshold=args.hull_threshold)

    logger.info("Phase 2 complete.")


if __name__ == "__main__":
    main()
