#!/usr/bin/env python3
"""
Phase 9: Compression-Method AMD Correlation Sweep
===================================================
Extends the Phase 6 PCA-only AMD-vs-Chamfer correlation sweep to ALL
compression methods: PCA, JL (dense), JL-sparse, NMF, and coherence-
optimised projection.

For each (embedding, method, dimension) combination, computes:
  - d_amd  : pairwise AMD distance using the k-dim compressed embeddings (w_chem=0.5)
  - d_dyn  : symmetric Chamfer distance over full 832-dim GNN node matrices
             (pre-computed from atomic_features parquets)

Pearson r between d_amd and d_dyn measures how well the compressed
embedding preserves the geometric reasoning of xtaldist.

All pairs are restricted to polymorphs (same reduced formula) to remove
chemical confounds — identical design to Phase 6.

Usage:
    python phase9_compression_amd_correlation.py [--n-pairs 200] [--k-amd 50]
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
from scipy.spatial.distance import cdist

_HERE = Path(__file__).parent
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_HERE.parent / "xtaldist-dev" / "src"))

from utils.polymorph_utils import collect_polymorph_data_random
from utils.embedding_utils import (
    load_embeddings_h5,
    load_normalization_params,
    get_element_info,
    FEAT_COLS,
)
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
DEFAULT_ATOMIC_DIR = BASE / "alexandria_atomic_features"
DEFAULT_OUTPUT_DIR = BASE / "elemental_embeddings"
DEFAULT_FIGURES_DIR = _HERE / "figures"
DEFAULT_COHERENCE_DIR = BASE / "xtaldist_experiments" / "E5_completeness" / "task3_composition_injectivity" / "results"

K_VALUES: list[int] = [5, 10, 15, 20, 25, 30, 35, 40, 45, 50]

COMPRESSION_METHODS: list[str] = ["pca", "jl", "jl_sparse", "nmf", "coherence"]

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


# ── Dynamic embedding loader (mirrors phase6) ─────────────────────────────────

def load_dynamic_embeddings(
    mat_ids: list[str],
    atomic_dir: Path,
    norm_params: dict | None = None,
) -> dict[str, np.ndarray]:
    """Load pre-computed (n_atoms, 832) node embeddings from atomic parquets."""
    target = set(mat_ids)
    result: dict[str, np.ndarray] = {}
    mu = np.array(norm_params["mean"], dtype=np.float64) if norm_params else None
    sigma = np.array(norm_params["std"], dtype=np.float64) if norm_params else None

    for pf in sorted(atomic_dir.glob("atomic_mv1_*.parquet")):
        if not target:
            break
        ids_in_file = set(pd.read_parquet(pf, columns=["mat_id"])["mat_id"])
        matches = target & ids_in_file
        if not matches:
            continue
        df = pd.read_parquet(pf, columns=["mat_id"] + FEAT_COLS)
        df = df[df["mat_id"].isin(matches)]
        for mid, grp in df.groupby("mat_id", sort=False):
            try:
                parts = [
                    np.vstack([np.asarray(v, dtype=np.float64) for v in grp[col]])
                    for col in FEAT_COLS
                ]
                mat = np.hstack(parts)
                if mu is not None:
                    mat = (mat - mu) / sigma
                result[mid] = mat
            except Exception:
                continue
        target -= matches

    logger.info(
        "[dyn-loader] Loaded %d / %d mat_ids (not found: %d)",
        len(result), len(mat_ids), len(target),
    )
    return result


def _chamfer_distance(A: np.ndarray, B: np.ndarray) -> float:
    D = cdist(A, B, metric="euclidean")
    return 0.5 * (float(D.min(axis=1).mean()) + float(D.min(axis=0).mean()))


# ── Polymorph data collection ─────────────────────────────────────────────────

def collect_polymorph_data(
    parquet_dir: Path,
    atomic_dir: Path,
    norm_params: dict | None,
    n_pairs: int,
    cache_path: Path | None = None,
    random_state: int = 42,
) -> tuple[list, list]:
    """Collect polymorph pairs with ground-truth Chamfer distances."""
    if cache_path is None:
        cache_path = parquet_dir.parent / "polymorph_metadata_cache.parquet"

    selected, _pairs, node_mats = collect_polymorph_data_random(
        parquet_dir=parquet_dir,
        atomic_dir=atomic_dir,
        norm_params=norm_params,
        n_pairs=n_pairs,
        cache_path=cache_path,
        load_node_emb_fn=load_dynamic_embeddings,
        random_state=random_state,
        log_prefix="[Phase9-AMD] ",
    )

    pairs: list[tuple[int, int, str, float]] = []
    for i, j, formula in _pairs:
        if node_mats[i] is None or node_mats[j] is None:
            continue
        try:
            d_d = _chamfer_distance(node_mats[i], node_mats[j])
            pairs.append((i, j, formula, d_d))
        except Exception:
            continue

    logger.info("[Phase9-AMD] Ground-truth Chamfer distances for %d pairs.", len(pairs))
    return selected, pairs


# ── Compressed embedding loader ───────────────────────────────────────────────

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
    """Load compressed embeddings for a given (source, method, k)."""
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


# ── AMD correlation ───────────────────────────────────────────────────────────

def pearson_for_embeddings(
    selected: list[tuple[str, str, object]],
    pairs: list[tuple[int, int, str, float]],
    static_emb: dict[str, np.ndarray],
    k_amd: int = 50,
    w_chem: float = 0.5,
) -> tuple[float, int]:
    """Compute AMD pairwise distances and Pearson r against d_dyn."""
    from xtaldist.io import structure_site_embeddings
    from xtaldist.augmented import build_augmented
    from xtaldist.amd import compute_amd, amd_distance

    structures = [s for _, _, s in selected]
    n = len(structures)

    amd_vecs: list = [None] * n
    for i, s in enumerate(structures):
        try:
            site_emb = structure_site_embeddings(s, static_emb)
            aug = build_augmented(s.cart_coords, site_emb, w_chem)
            amd_vecs[i] = compute_amd(s, aug, k_amd, w_chem=w_chem)
        except Exception as e:
            logger.error(f"Error computing AMD vector for structure {i}: {e}")

    d_amd_list: list[float] = []
    d_dyn_list: list[float] = []
    for i, j, _, d_d in pairs:
        if amd_vecs[i] is None or amd_vecs[j] is None:
            continue
        try:
            d_a = float(amd_distance(amd_vecs[i], amd_vecs[j]))
            d_amd_list.append(d_a)
            d_dyn_list.append(d_d)
        except Exception:
            continue

    if len(d_amd_list) < 3:
        return float("nan"), len(d_amd_list)
    r, _ = pearsonr(d_amd_list, d_dyn_list)
    return float(r), len(d_amd_list)


# ── Plotting ──────────────────────────────────────────────────────────────────

def _plot_amd_correlation_sweep(
    results: dict, k_values: list[int], figures_dir: Path,
    emb_source: str,
) -> None:
    """Line chart: Pearson r vs k, one line per compression method."""
    methods_present = [m for m in COMPRESSION_METHODS if m in results]

    fig, ax = plt.subplots(figsize=(10, 6))

    for method in methods_present:
        ks = sorted(results[method].keys())
        rs = [results[method][k]["pearson_r"] for k in ks]
        ax.plot(
            ks, rs,
            marker=METHOD_MARKERS.get(method, "o"),
            linewidth=2, markersize=6,
            color=METHOD_COLORS.get(method, "gray"),
            label=METHOD_LABELS.get(method, method),
        )
        for k_val, r_val in zip(ks, rs):
            if np.isfinite(r_val):
                ax.annotate(
                    f"{r_val:.2f}",
                    xy=(k_val, r_val),
                    xytext=(0, 8),
                    textcoords="offset points",
                    ha="center", va="bottom",
                    fontsize=7,
                    color=METHOD_COLORS.get(method, "gray"),
                )

    ax.set_xlabel("Compression dimension (k)", fontsize=FONT_SIZE_LABEL)
    ax.set_ylabel("Pearson r (AMD vs GNN Chamfer)", fontsize=FONT_SIZE_LABEL)
    ax.set_xticks(k_values)
    ax.tick_params(labelsize=FONT_SIZE_TICK)
    plt.tight_layout()
    _save_figure_multi_format(fig, figures_dir / f"phase9_amd_correlation_{emb_source}")
    plt.close(fig)
    logger.info("[Phase9-AMD] Plot saved for %s", emb_source)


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
        description="Phase 9: Compression-method AMD correlation sweep"
    )
    parser.add_argument("--parquet-dir", type=Path, default=DEFAULT_PARQUET_DIR)
    parser.add_argument("--atomic-dir", type=Path, default=DEFAULT_ATOMIC_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--figures-dir", type=Path, default=DEFAULT_FIGURES_DIR)
    parser.add_argument("--coherence-dir", type=Path, default=DEFAULT_COHERENCE_DIR)
    parser.add_argument("--n-pairs", type=int, default=200,
                        help="Target polymorph pair count")
    parser.add_argument("--k-amd", type=int, default=50,
                        help="k nearest neighbours for AMD vector computation")
    parser.add_argument("--embeddings", nargs="+", default=["mattervial"],
                        help="Which embeddings to test (mattervial / substitution)")
    parser.add_argument("--methods", nargs="+", default=COMPRESSION_METHODS,
                        help="Which compression methods to test")
    parser.add_argument("--k-values", nargs="+", type=int, default=K_VALUES,
                        help="Compression dimensions to sweep")
    args = parser.parse_args()
    args.figures_dir.mkdir(parents=True, exist_ok=True)

    # Load normalization params
    norm_params_path = args.output_dir / "normalization_params.json"
    norm_params = (
        load_normalization_params(norm_params_path)
        if norm_params_path.exists() else None
    )

    # Collect polymorph data once
    selected, pairs = collect_polymorph_data(
        args.parquet_dir, args.atomic_dir, norm_params, args.n_pairs,
        cache_path=args.output_dir / "polymorph_metadata_cache.parquet",
    )
    if len(pairs) < 3:
        logger.error("[Phase9-AMD] Not enough polymorph pairs (%d). Exiting.", len(pairs))
        sys.exit(1)

    try:
        from xtaldist.io import structure_site_embeddings  # noqa: F401
    except ImportError as e:
        logger.error("[Phase9-AMD] xtaldist not available: %s", e)
        sys.exit(1)

    all_results: dict = {}

    for emb_source in args.embeddings:
        logger.info("=== Phase 9-AMD: %s embeddings ===", emb_source)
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

                r, n_valid = pearson_for_embeddings(
                    selected, pairs, emb_dict, k_amd=args.k_amd,
                )
                results[method][k] = {"pearson_r": r, "n_pairs": n_valid}
                logger.info(
                    "  %-12s k=%-3d  →  r = %+.4f  (n_pairs=%d)",
                    METHOD_LABELS.get(method, method), k, r, n_valid,
                )

        all_results[emb_source] = results
        _plot_amd_correlation_sweep(results, args.k_values, args.figures_dir, emb_source)

    # Save JSON
    out_json = args.figures_dir / "phase9_amd_correlation.json"
    with open(out_json, "w") as fh:
        json.dump(_json_safe(all_results), fh, indent=2)
    logger.info("[Phase9-AMD] Results saved → %s", out_json)

    # Save CSV
    rows = []
    for emb_source, results in all_results.items():
        for method, method_results in results.items():
            for k, entry in method_results.items():
                rows.append({
                    "embedding": emb_source,
                    "method": method,
                    "k": k,
                    "pearson_r": entry["pearson_r"],
                    "n_pairs": entry["n_pairs"],
                })
    df = pd.DataFrame(rows)
    csv_path = args.figures_dir / "phase9_amd_correlation.csv"
    df.to_csv(csv_path, index=False)
    logger.info("[Phase9-AMD] CSV saved → %s", csv_path)

    logger.info("Phase 9-AMD complete.")


if __name__ == "__main__":
    main()
