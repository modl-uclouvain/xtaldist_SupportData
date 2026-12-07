#!/usr/bin/env python3
"""
Phase 8: Final Validation — k=10 Fixed-Point & w_chem Sensitivity
===================================================================
Two tests that close the loop on the full PCA compression story:

T8.1 – k=10 Dual Compression Correlation
  Both the static Global elemental embeddings AND the dynamic GNN node
  embeddings are compressed to k=10 dimensions (the empirical intrinsic
  dimensionality identified in Phase 7, where the dynamic-only r peaks).
  Computes Pearson r / Spearman ρ between Static+AMD@k=10 and
  Dynamic Chamfer@k=10 over 1000 polymorph pairs, with a scatter plot.

T8.2 – w_chem Sensitivity at k=10
  Both embeddings fixed at k=10.  w_chem is swept from 0.0 to 1.0 in
  steps of 0.1.  The Dynamic Chamfer@k=10 array is computed once; the
  Static+AMD array is recomputed for each w_chem.  Output: r vs w_chem
  line plot with shaded 95% bootstrap CI band.

Usage:
    python phase8_final_validation.py \\
        --atomic-dir  /path/to/alexandria_atomic_features \\
        --parquet-dir /path/to/alexandria_parquet \\
        --output-dir  /path/to/elemental_embeddings \\
        --figures-dir /path/to/figures \\
        --n-pairs 1000
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from scipy.spatial.distance import cdist
from sklearn.decomposition import PCA

_HERE = Path(__file__).parent
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_HERE.parent / "xtaldist-dev" / "src"))

from utils.polymorph_utils import collect_polymorph_data_random
from utils.embedding_utils import (
    load_embeddings_h5,
    load_normalization_params,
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
import matplotlib.cm as cm

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    stream=sys.stdout,
)
logger = logging.getLogger(__name__)

BASE               = Path(__file__).parent.parent
DEFAULT_PARQUET_DIR = BASE / "alexandria_parquet"
DEFAULT_ATOMIC_DIR  = BASE / "alexandria_atomic_features"
DEFAULT_OUTPUT_DIR  = BASE / "elemental_embeddings_pipeline" / "elemental_embeddings"
DEFAULT_FIGURES_DIR = BASE / "elemental_embeddings_pipeline" / "figures"

K_FIXED: int = 10
W_CHEM_VALUES: list[float] = [round(v * 0.1, 1) for v in range(11)]  # 0.0 … 1.0


# ── Utilities ─────────────────────────────────────────────────────────────────

def _chamfer_distance(A: np.ndarray, B: np.ndarray) -> float:
    D = cdist(A, B, metric="euclidean")
    return 0.5 * (float(D.min(axis=1).mean()) + float(D.min(axis=0).mean()))


def _bootstrap_pearson(
    x: np.ndarray,
    y: np.ndarray,
    n: int = 2_000,
    seed: int = 42,
) -> tuple[float, float]:
    """Return (ci_lo, ci_hi) for Pearson r via bootstrap."""
    rng = np.random.default_rng(seed)
    boot: list[float] = []
    for _ in range(n):
        idx = rng.integers(0, len(x), size=len(x))
        xb, yb = x[idx], y[idx]
        if np.std(xb) < 1e-10 or np.std(yb) < 1e-10:
            continue
        rb, _ = pearsonr(xb, yb)
        boot.append(rb)
    return (
        float(np.percentile(boot, 2.5))  if boot else float("nan"),
        float(np.percentile(boot, 97.5)) if boot else float("nan"),
    )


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


# ── Static PCA helper ─────────────────────────────────────────────────────────

def compress_static_embeddings(
    emb_raw: dict[str, np.ndarray],
    k: int,
) -> dict[str, np.ndarray]:
    """
    Project the 89×832 elemental embedding matrix to k dimensions via PCA,
    then Z-standardise each component (divide by sqrt(explained_variance_))
    to maintain scale commensurability with the dynamic embeddings.

    For k >= n_elements (89) returns raw embeddings unchanged.
    """
    elements = sorted(emb_raw.keys())
    mat = np.array([emb_raw[el] for el in elements], dtype=np.float64)
    n_elem, n_feat = mat.shape

    if k >= n_feat:
        return dict(emb_raw)  # passthrough

    k_safe = min(k, n_elem - 1)
    pca = PCA(n_components=k_safe, random_state=0)
    mat_k = pca.fit_transform(mat)         # (89, k_safe)

    std_k = np.sqrt(pca.explained_variance_)
    std_k[std_k < 1e-10] = 1.0            # guard against zero variance
    mat_k = mat_k / std_k                  # unit variance per component

    return {el: mat_k[i] for i, el in enumerate(elements)}


# ── T8.3: Progressive dual-compression k sweep ──────────────────────────────

DUAL_K_VALUES: list[int] = [10, 20, 32, 50, 64, 88, 832]


def test_T8_3_dual_sweep(
    selected:       list,
    pairs:          list,
    node_mats:      list,
    static_emb_raw: dict[str, np.ndarray],
    ipca,
    k_amd:          int,
    figures_dir:    Path,
    k_values:       list[int] | None = None,
    w_chem:         float = 0.5,
    figures_ref_dir: Path | None = None,
) -> dict:
    """
    Sweep over k, compressing BOTH static and dynamic to the same dimensionality
    at each step.  Each k gets its own independent static PCA and its own dynamic
    projection through the Phase 7 IncrementalPCA.

    k=832 is a passthrough: both sides use their full 832-dim representations.
    k>88 but <832 cannot be used for static (max is n_elements-1=88); those are
    skipped automatically.
    """
    if k_values is None:
        k_values = DUAL_K_VALUES

    results: dict[int, dict] = {}

    for k in k_values:
        logger.info("[T8.3] k=%d — compressing both static and dynamic ...", k)

        # Static: independent PCA at this k
        static_k = compress_static_embeddings(static_emb_raw, k)

        # Static AMD distances
        d_amd, valid_amd = compute_static_amd_distances(
            selected, pairs, static_k, k_amd=k_amd, w_chem=w_chem,
        )

        # Dynamic: project to k dims (passthrough at k=832)
        d_ch_list: list[float] = []
        valid_ch:  list[bool]  = []
        pca_k = min(k, len(ipca.explained_variance_))
        for i, j, _ in pairs:
            if node_mats[i] is None or node_mats[j] is None:
                d_ch_list.append(float("nan"))
                valid_ch.append(False)
                continue
            try:
                if k >= node_mats[i].shape[1]:   # passthrough
                    Ai, Aj = node_mats[i], node_mats[j]
                else:
                    Ai = _project_dynamic_k(node_mats[i], ipca, pca_k)
                    Aj = _project_dynamic_k(node_mats[j], ipca, pca_k)
                d_ch_list.append(_chamfer_distance(Ai, Aj))
                valid_ch.append(True)
            except Exception:
                d_ch_list.append(float("nan"))
                valid_ch.append(False)
        d_ch   = np.array(d_ch_list)
        valid_ch_arr = np.array(valid_ch, dtype=bool)

        both = valid_amd & valid_ch_arr
        x, y = d_amd[both], d_ch[both]
        if len(x) < 3:
            logger.warning("[T8.3] k=%d: too few valid pairs (%d), skipping.", k, len(x))
            continue

        r_p, p_p = pearsonr(x, y)
        ci_lo, ci_hi = _bootstrap_pearson(x, y)
        results[k] = {
            "pearson_r": float(r_p),
            "pearson_p": float(p_p),
            "ci_lo":     ci_lo,
            "ci_hi":     ci_hi,
            "n_pairs":   int(len(x)),
        }
        logger.info(
            "[T8.3] k=%3d  r=%.4f  [%.3f, %.3f]  n=%d",
            k, r_p, ci_lo, ci_hi, len(x),
        )

    # ── Plot ──────────────────────────────────────────────────────────────────
    ks   = sorted(results.keys())
    rs   = [results[k]["pearson_r"] for k in ks]
    ci_lo_arr = np.array([results[k]["ci_lo"] for k in ks])
    ci_hi_arr = np.array([results[k]["ci_hi"] for k in ks])

    fig, ax = plt.subplots(figsize=(9, 5))

    # Phase 6 and Phase 7 reference overlays
    if figures_ref_dir is not None:
        p6_path = figures_ref_dir / "phase6_pca_shootout.json"
        p7_path = figures_ref_dir / "phase7_dynamic_pca_shootout.json"
        try:
            with open(p6_path) as fh:
                p6 = json.load(fh)
            for ds_name, ds_data in p6.get("reconstruction", {}).items():
                ks6 = sorted(int(kk) for kk in ds_data)
                rs6 = [ds_data[str(kk)]["pearson_r"] for kk in ks6]
                ax.plot(ks6, rs6, linestyle="--", linewidth=1.4, alpha=0.65,
                        label=f"Ph.6 {ds_name} (static PCA only)")
        except Exception:
            pass
        try:
            with open(p7_path) as fh:
                p7 = json.load(fh)
            ks7 = sorted(int(kk) for kk in p7["results"])
            rs7 = [p7["results"][str(kk)]["pearson_r"] for kk in ks7]
            ax.plot(ks7, rs7, linestyle=":", linewidth=1.8, color="#e67e22", alpha=0.85,
                    label="Ph.7 (dynamic PCA only)")
        except Exception:
            pass

    ax.plot(ks, rs, marker="o", linewidth=2.5, markersize=8,
            color="#2980b9", zorder=4, label="T8.3 Dual PCA (both at k)")
    ax.fill_between(ks, ci_lo_arr, ci_hi_arr, alpha=0.15, color="#2980b9")

    for k_val, r_val in zip(ks, rs):
        ax.annotate(
            f"{r_val:.3f}",
            xy=(k_val, r_val),
            xytext=(0, 9), textcoords="offset points",
            ha="center", va="bottom", fontsize=8,
            color="#2980b9", fontweight="bold",
        )

    ax.set_xlabel("PCA components k  (applied simultaneously to both embeddings)",
                  fontsize=FONT_SIZE_LABEL)
    ax.set_ylabel("Pearson r  (Static+AMD  vs  Dynamic Chamfer)", fontsize=FONT_SIZE_LABEL)
    ax.set_title(
        "T8.3 – Progressive Dual Compression\n"
        "How does r change when both static and dynamic are compressed to the same k?",
        fontsize=FONT_SIZE_TITLE, fontweight="bold",
    )
    ax.set_xscale("log")
    ax.set_xticks(ks)
    ax.set_xticklabels([str(k) for k in ks], fontsize=FONT_SIZE_TICK)
    ax.legend(fontsize=FONT_SIZE_LEGEND, loc="lower right")
    ax.grid(True, alpha=0.3, which="both")
    plt.tight_layout()

    fname = figures_dir / "phase8_t83_dual_sweep"
    _save_figure_multi_format(fig, fname)
    plt.close(fig)
    logger.info("[T8.3] Dual sweep plot saved → %s.png", fname)

    return results


# ── T8.4: Static fixed at k=88, dynamic swept 832 → 10 ────────────────────

STATIC_FIXED_K: int       = 88
DYN_SWEEP_K:   list[int] = [10, 20, 32, 50, 64, 88, 100, 200, 300, 500, 700, 832]


def test_T8_4_static_fixed_sweep(
    selected:        list,
    pairs:           list,
    node_mats:       list,
    static_emb_raw:  dict[str, np.ndarray],
    ipca,
    k_amd:           int,
    figures_dir:     Path,
    k_static_fixed:  int = STATIC_FIXED_K,
    k_dyn_values:    list[int] | None = None,
    w_chem:          float = 0.5,
    t83_results:     dict | None = None,
) -> dict:
    """
    T8.4 – Factorial complement to T8.3.
    Static embedding is compressed ONCE to k=88 (the maximum the 89-element
    chemical space allows) and held constant.  The dynamic embedding is swept
    from the full 832 dimensions progressively down to 10.

    This isolates the contribution of *dynamic* compression to the correlation
    drop seen in T8.3.  If r ≈ 0.53 at k_dyn=832 (matching the T5.3 baseline)
    the static compression at k=88 is lossless; if it is already lower the static
    compression itself is responsible.
    """
    if k_dyn_values is None:
        k_dyn_values = DYN_SWEEP_K

    n_pca = len(ipca.explained_variance_)
    available = sorted(
        k for k in k_dyn_values
        if k >= node_mats[next(i for i, m in enumerate(node_mats) if m is not None)].shape[1]
        or k <= n_pca
    )
    skipped = [k for k in k_dyn_values if k not in available]
    if skipped:
        logger.warning(
            "[T8.4] k_dyn values %s require more PCA components than available (%d). "
            "Refit Phase 7 with --n-components >= %d to include them.",
            skipped, n_pca, max(skipped),
        )

    # Static compressed once, reused for all k_dyn
    logger.info("[T8.4] Compressing static to k=%d (fixed for all k_dyn).", k_static_fixed)
    static_k88 = compress_static_embeddings(static_emb_raw, k_static_fixed)
    d_amd_fixed, valid_amd_fixed = compute_static_amd_distances(
        selected, pairs, static_k88, k_amd=k_amd, w_chem=w_chem,
    )

    results: dict[int, dict] = {}

    for k_dyn in k_dyn_values:
        logger.info(
            "[T8.4] static@k=%d  dynamic@k=%d ...",
            k_static_fixed, k_dyn,
        )
        pca_k = min(k_dyn, n_pca)

        d_ch_list: list[float] = []
        valid_ch:  list[bool]  = []
        for i, j, _ in pairs:
            if node_mats[i] is None or node_mats[j] is None:
                d_ch_list.append(float("nan"))
                valid_ch.append(False)
                continue
            try:
                raw_dim = node_mats[i].shape[1]
                if k_dyn >= raw_dim:              # passthrough
                    Ai, Aj = node_mats[i], node_mats[j]
                elif pca_k < k_dyn:               # requested > fitted: skip
                    d_ch_list.append(float("nan"))
                    valid_ch.append(False)
                    continue
                else:
                    Ai = _project_dynamic_k(node_mats[i], ipca, pca_k)
                    Aj = _project_dynamic_k(node_mats[j], ipca, pca_k)
                d_ch_list.append(_chamfer_distance(Ai, Aj))
                valid_ch.append(True)
            except Exception:
                d_ch_list.append(float("nan"))
                valid_ch.append(False)

        d_ch     = np.array(d_ch_list)
        valid_ch_arr = np.array(valid_ch, dtype=bool)
        both     = valid_amd_fixed & valid_ch_arr
        x, y     = d_amd_fixed[both], d_ch[both]

        if len(x) < 3:
            logger.warning("[T8.4] k_dyn=%d: too few valid pairs (%d), skipping.", k_dyn, len(x))
            continue

        r_p, p_p = pearsonr(x, y)
        ci_lo, ci_hi = _bootstrap_pearson(x, y)
        results[k_dyn] = {
            "pearson_r": float(r_p),
            "pearson_p": float(p_p),
            "ci_lo":     ci_lo,
            "ci_hi":     ci_hi,
            "n_pairs":   int(len(x)),
        }
        logger.info(
            "[T8.4] static@%d  dyn@%3d  r=%.4f  [%.3f, %.3f]  n=%d",
            k_static_fixed, k_dyn, r_p, ci_lo, ci_hi, len(x),
        )

    # ── Plot ────────────────────────────────────────────────────────────────
    ks   = sorted(results.keys())
    rs   = [results[k]["pearson_r"] for k in ks]
    ci_lo_arr = np.array([results[k]["ci_lo"] for k in ks])
    ci_hi_arr = np.array([results[k]["ci_hi"] for k in ks])

    fig, ax = plt.subplots(figsize=(9, 5))

    # T8.3 overlay (dual sweep) for comparison
    if t83_results:
        ks3 = sorted(int(k) for k in t83_results if int(k) in results)
        rs3 = [t83_results[k]["pearson_r"] for k in ks3]
        ax.plot(ks3, rs3, linestyle="--", linewidth=1.6, color="#2980b9",
                alpha=0.7, marker="s", markersize=5,
                label="T8.3 Dual PCA (both at k)")

    ax.plot(ks, rs, marker="o", linewidth=2.5, markersize=8,
            color="#8e44ad", zorder=4,
            label=f"T8.4  static@k={k_static_fixed} fixed  /  dynamic swept")
    ax.fill_between(ks, ci_lo_arr, ci_hi_arr, alpha=0.15, color="#8e44ad")

    for k_val, r_val in zip(ks, rs):
        ax.annotate(
            f"{r_val:.3f}",
            xy=(k_val, r_val),
            xytext=(0, 9), textcoords="offset points",
            ha="center", va="bottom", fontsize=8,
            color="#8e44ad", fontweight="bold",
        )

    ax.set_xlabel("Dynamic PCA components k_dyn", fontsize=FONT_SIZE_LABEL)
    ax.set_ylabel("Pearson r  (Static+AMD  vs  Dynamic Chamfer)", fontsize=FONT_SIZE_LABEL)
    ax.set_title(
        f"T8.4 – Dynamic Sweep with Static Fixed @ k={k_static_fixed}\n"
        "Isolating the effect of dynamic compression on cross-space correlation",
        fontsize=FONT_SIZE_TITLE, fontweight="bold",
    )
    ax.set_xscale("log")
    ax.set_xticks(ks)
    ax.set_xticklabels([str(k) for k in ks], fontsize=FONT_SIZE_TICK)
    ax.legend(fontsize=FONT_SIZE_LEGEND)
    ax.grid(True, alpha=0.3, which="both")
    plt.tight_layout()

    fname = figures_dir / f"phase8_t84_dyn_sweep_static{k_static_fixed}"
    _save_figure_multi_format(fig, fname)
    plt.close(fig)
    logger.info("[T8.4] Plot saved → %s.png", fname)

    return results


# ── Dynamic embedding loader ──────────────────────────────────────────────────

def load_dynamic_embeddings(
    mat_ids: list[str],
    atomic_dir: Path,
    norm_params: dict | None = None,
) -> dict[str, np.ndarray]:
    """Load pre-computed (n_atoms, 832) node embedding matrices."""
    target = set(mat_ids)
    result: dict[str, np.ndarray] = {}
    mu    = np.array(norm_params["mean"], dtype=np.float64) if norm_params else None
    sigma = np.array(norm_params["std"],  dtype=np.float64) if norm_params else None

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
        "[dyn-loader] Loaded %d / %d mat_ids  (not found: %d)",
        len(result), len(mat_ids), len(target),
    )
    return result


# ── Polymorph pair collection (truly-random) ────────────────────────────────

def collect_polymorph_data(
    parquet_dir: Path,
    atomic_dir: Path,
    norm_params: dict | None,
    n_pairs: int,
    cache_path: Path | None = None,
    random_state: int = 42,
) -> tuple[list, list, list]:
    """
    Truly-random polymorph pair collector.  Delegates to
    utils.polymorph_utils.collect_polymorph_data_random (two-pass approach).

    Returns (selected, pairs, node_mats) with the same contract as before.
    """
    if cache_path is None:
        cache_path = parquet_dir.parent / "polymorph_metadata_cache.parquet"

    return collect_polymorph_data_random(
        parquet_dir      = parquet_dir,
        atomic_dir       = atomic_dir,
        norm_params      = norm_params,
        n_pairs          = n_pairs,
        cache_path       = cache_path,
        load_node_emb_fn = load_dynamic_embeddings,
        random_state     = random_state,
        log_prefix       = "[Phase8] ",
    )


# ── Project dynamic embeddings to k dims ─────────────────────────────────────

def _project_dynamic_k(
    mat: np.ndarray,
    pca,
    k: int,
) -> np.ndarray:
    """Project (n_atoms, 832) → (n_atoms, k) and Z-standardise."""
    mat_k = mat @ pca.components_[:k].T
    mat_k -= pca.mean_ @ pca.components_[:k].T
    std_k  = np.sqrt(pca.explained_variance_[:k])
    std_k[std_k < 1e-10] = 1.0
    return mat_k / std_k


# ── Static AMD distances ──────────────────────────────────────────────────────

def compute_static_amd_distances(
    selected: list,
    pairs:    list,
    static_emb: dict,
    k_amd: int = 50,
    w_chem: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute AMD pairwise distances for all pairs.
    Returns (d_amd array, valid_mask boolean array) both aligned to `pairs`.
    """
    from xtaldist.io import structure_site_embeddings
    from xtaldist.augmented import build_augmented
    from xtaldist.amd import compute_amd, amd_distance

    structures = [s for _, _, s in selected]
    n = len(structures)
    amd_vecs: list = [None] * n

    for i, s in enumerate(structures):
        try:
            site_emb    = structure_site_embeddings(s, static_emb)
            aug         = build_augmented(s.cart_coords, site_emb, w_chem)
            amd_vecs[i] = compute_amd(s, aug, k_amd, w_chem=w_chem)
        except Exception:
            pass

    d_list: list[float] = []
    valid:  list[bool]  = []
    for i, j, _ in pairs:
        if amd_vecs[i] is not None and amd_vecs[j] is not None:
            try:
                d_list.append(float(amd_distance(amd_vecs[i], amd_vecs[j])))
                valid.append(True)
                continue
            except Exception:
                pass
        d_list.append(float("nan"))
        valid.append(False)

    n_valid = sum(valid)
    logger.info(
        "[Phase8] AMD (w_chem=%.1f): %d / %d valid pairs", w_chem, n_valid, len(pairs)
    )
    return np.array(d_list), np.array(valid, dtype=bool)


# ── Dynamic Chamfer@k (computed once) ────────────────────────────────────────

def compute_dynamic_chamfer_k(
    pairs:     list,
    node_mats: list,
    pca,
    k: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute Chamfer distance on k-dim projected node matrices for all pairs.
    Returns (d_chamfer array, valid_mask) aligned to `pairs`.
    """
    d_list: list[float] = []
    valid:  list[bool]  = []

    for i, j, _ in pairs:
        if node_mats[i] is None or node_mats[j] is None:
            d_list.append(float("nan"))
            valid.append(False)
            continue
        try:
            Ai = _project_dynamic_k(node_mats[i], pca, k)
            Aj = _project_dynamic_k(node_mats[j], pca, k)
            d_list.append(_chamfer_distance(Ai, Aj))
            valid.append(True)
        except Exception:
            d_list.append(float("nan"))
            valid.append(False)

    logger.info(
        "[Phase8] Dynamic Chamfer@k=%d: %d / %d valid pairs",
        k, sum(valid), len(pairs),
    )
    return np.array(d_list), np.array(valid, dtype=bool)




# ── T8.1: Scatter plot ────────────────────────────────────────────────────────

def test_T8_1(
    pairs:      list,
    d_amd:      np.ndarray,
    valid_amd:  np.ndarray,
    d_ch:       np.ndarray,
    valid_ch:   np.ndarray,
    figures_dir: Path,
    k: int,
) -> dict:
    """Fixed k=k dual-compression correlation + scatter plot."""
    both_valid = valid_amd & valid_ch
    x = d_amd[both_valid]
    y = d_ch[both_valid]

    if len(x) < 3:
        logger.error("[T8.1] Too few valid pairs (%d).", len(x))
        return {}

    r_p, p_p = pearsonr(x, y)
    r_s, p_s = spearmanr(x, y)
    ci_lo, ci_hi = _bootstrap_pearson(x, y)

    logger.info(
        "[T8.1] k=%d  Pearson r=%.4f [%.3f,%.3f]  Spearman ρ=%.4f  n=%d",
        k, r_p, ci_lo, ci_hi, r_s, len(x),
    )

    # ── Scatter plot ──────────────────────────────────────────────────────────
    formulas_valid = [pairs[i][2] for i, v in enumerate(both_valid) if v]
    unique_f = sorted(set(formulas_valid))
    cmap = cm.get_cmap("tab20", max(len(unique_f), 1))
    f2c  = {f: cmap(i % 20) for i, f in enumerate(unique_f)}
    colors = [f2c[f] for f in formulas_valid]

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(x, y, c=colors, s=18, alpha=0.55, linewidths=0, zorder=3)

    # Regression line
    m, b = np.polyfit(x, y, 1)
    x_line = np.linspace(x.min(), x.max(), 200)
    ax.plot(x_line, m * x_line + b, color="#c0392b", linewidth=2, zorder=4,
            label=f"Regression  (slope={m:.3f})")

    ax.set_xlabel(f"Static+AMD  @k={k}  (w_chem=0.5)", fontsize=FONT_SIZE_LABEL)
    ax.set_ylabel(f"Dynamic Chamfer  @k={k}", fontsize=FONT_SIZE_LABEL)
    ax.set_title(
        f"T8.1 – Dual Compression @ k={k}\n"
        f"Pearson r={r_p:.3f}  [95% CI: {ci_lo:.3f}, {ci_hi:.3f}]  "
        f"│  Spearman ρ={r_s:.3f}  │  n={len(x)}",
        fontsize=FONT_SIZE_TITLE, fontweight="bold",
    )
    ax.legend(fontsize=FONT_SIZE_LEGEND)
    ax.grid(True, alpha=0.25)
    plt.tight_layout()

    fname = figures_dir / f"phase8_t81_scatter_k{k}"
    _save_figure_multi_format(fig, fname)
    plt.close(fig)
    logger.info("[T8.1] Scatter plot saved → %s.png", fname)

    return {
        "pearson_r":  float(r_p),
        "pearson_p":  float(p_p),
        "spearman_r": float(r_s),
        "spearman_p": float(p_s),
        "ci_lo":      ci_lo,
        "ci_hi":      ci_hi,
        "n_pairs":    int(len(x)),
        "regression_slope":     float(m),
        "regression_intercept": float(b),
    }


# ── T8.2: w_chem sweep ────────────────────────────────────────────────────────

def test_T8_2_wchem_sweep(
    selected:    list,
    pairs:       list,
    static_emb_k: dict,
    d_ch:        np.ndarray,
    valid_ch:    np.ndarray,
    figures_dir: Path,
    k_amd: int,
    k: int,
    w_chem_values: list[float],
) -> dict:
    """
    Sweep w_chem, recomputing Static+AMD@k for each value.
    Dynamic Chamfer@k is fixed (passed in).
    """
    results: dict[float, dict] = {}

    for w in w_chem_values:
        d_amd, valid_amd = compute_static_amd_distances(
            selected, pairs, static_emb_k, k_amd=k_amd, w_chem=w,
        )
        both = valid_amd & valid_ch
        x = d_amd[both]
        y = d_ch[both]
        if len(x) < 3:
            results[w] = {"pearson_r": float("nan"), "pearson_p": float("nan"),
                          "ci_lo": float("nan"), "ci_hi": float("nan"),
                          "n_pairs": int(len(x))}
            continue
        r_p, p_p = pearsonr(x, y)
        ci_lo, ci_hi = _bootstrap_pearson(x, y, seed=int(w * 100 + 1))
        results[w] = {
            "pearson_r": float(r_p),
            "pearson_p": float(p_p),
            "ci_lo":     ci_lo,
            "ci_hi":     ci_hi,
            "n_pairs":   int(len(x)),
        }
        logger.info(
            "[T8.2] w_chem=%.1f  r=%.4f  [%.3f, %.3f]  n=%d",
            w, r_p, ci_lo, ci_hi, len(x),
        )

    # ── Plot ──────────────────────────────────────────────────────────────────
    ws    = [w for w in w_chem_values if np.isfinite(results[w]["pearson_r"])]
    rs    = [results[w]["pearson_r"] for w in ws]
    ci_lo_arr = np.array([results[w]["ci_lo"] for w in ws])
    ci_hi_arr = np.array([results[w]["ci_hi"] for w in ws])

    best_w   = ws[int(np.argmax(rs))]
    best_r   = max(rs)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(ws, rs, marker="o", linewidth=2.2, markersize=7,
            color="#8e44ad", zorder=4, label=f"Pearson r  (peak at w_chem={best_w:.1f})")
    ax.fill_between(ws, ci_lo_arr, ci_hi_arr, alpha=0.15, color="#8e44ad")

    # Annotate each point
    for w, r_val in zip(ws, rs):
        ax.annotate(
            f"{r_val:.3f}",
            xy=(w, r_val),
            xytext=(0, 9),
            textcoords="offset points",
            ha="center", va="bottom",
            fontsize=8, color="#8e44ad", fontweight="bold",
        )

    ax.axvline(x=best_w, color="#c0392b", linestyle="--", linewidth=1.5,
               alpha=0.75, label=f"Optimal w_chem = {best_w:.1f}  (r={best_r:.3f})")
    ax.axhline(y=0, color="gray", linewidth=0.7, alpha=0.5)

    ax.set_xlabel("w_chem  (chemistry weight in xtaldist AMD)", fontsize=FONT_SIZE_LABEL)
    ax.set_ylabel("Pearson r  (Static+AMD@k=10  vs  Dynamic Chamfer@k=10)",
                  fontsize=FONT_SIZE_LABEL)
    ax.set_title(
        f"T8.2 – w_chem Sensitivity  │  Both embeddings at k={k}\n"
        f"Optimal w_chem={best_w:.1f}  →  r={best_r:.3f}  │  n={results[ws[0]]['n_pairs']} polymorph pairs",
        fontsize=FONT_SIZE_TITLE, fontweight="bold",
    )
    ax.set_xlim(-0.05, 1.05)
    ax.set_xticks(ws)
    ax.set_xticklabels([f"{w:.1f}" for w in ws], fontsize=FONT_SIZE_TICK)
    ax.legend(fontsize=FONT_SIZE_LEGEND)
    ax.grid(True, alpha=0.3)

    # Minor annotation: w_chem=0 = pure geometry, w_chem=1 = pure chemistry
    ylim = ax.get_ylim()
    ax.text(0.01, ylim[0] + 0.01 * (ylim[1] - ylim[0]),
            "pure geometry", fontsize=8, color="gray", ha="left")
    ax.text(0.99, ylim[0] + 0.01 * (ylim[1] - ylim[0]),
            "pure chemistry", fontsize=8, color="gray", ha="right")

    plt.tight_layout()
    fname = figures_dir / f"phase8_t82_wchem_sweep_k{k}"
    _save_figure_multi_format(fig, fname)
    plt.close(fig)
    logger.info("[T8.2] w_chem sweep plot saved → %s.png", fname)

    return {
        "best_w_chem": float(best_w),
        "best_pearson_r": float(best_r),
        "sweep": results,
    }


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description=(
            "Phase 8: Final validation — k=10 dual-compression correlation (T8.1) "
            "and w_chem sensitivity sweep at k=10 (T8.2)."
        )
    )
    parser.add_argument("--atomic-dir",   type=Path, default=DEFAULT_ATOMIC_DIR)
    parser.add_argument("--parquet-dir",  type=Path, default=DEFAULT_PARQUET_DIR)
    parser.add_argument("--output-dir",   type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--figures-dir",  type=Path, default=DEFAULT_FIGURES_DIR)
    parser.add_argument("--n-pairs",      type=int,  default=1000)
    parser.add_argument("--k-fixed",      type=int,  default=K_FIXED,
                        help="PCA dimensionality for both static and dynamic (default 10)")
    parser.add_argument("--k-amd",        type=int,  default=50,
                        help="k neighbours for AMD vector (default 50)")
    parser.add_argument("--static-emb",   type=str,  default="global",
                        choices=["hull", "global"])
    parser.add_argument("--dynamic-pca-model", type=Path, default=None,
                        help="Path to Phase 7 dynamic_pca_model.joblib "
                             "(default: <output-dir>/dynamic_pca_model.joblib)")
    args = parser.parse_args()

    args.figures_dir.mkdir(parents=True, exist_ok=True)

    # ── Norm params ──────────────────────────────────────────────────────────
    norm_params_path = args.output_dir / "normalization_params.json"
    norm_params = (
        load_normalization_params(norm_params_path)
        if norm_params_path.exists() else None
    )

    # ── Load dynamic PCA model (Phase 7 cache) ───────────────────────────────
    import joblib
    pca_model_path = args.dynamic_pca_model or (args.output_dir / "dynamic_pca_model.joblib")
    if not pca_model_path.exists():
        logger.error(
            "[Phase8] Dynamic PCA model not found at %s. "
            "Run Phase 7 first to generate it.", pca_model_path
        )
        sys.exit(1)
    ipca = joblib.load(pca_model_path)
    k = args.k_fixed
    if k > len(ipca.explained_variance_):
        logger.error(
            "[Phase8] k=%d exceeds fitted PCA components (%d). "
            "Re-run Phase 7 with --n-components >= %d.",
            k, len(ipca.explained_variance_), k,
        )
        sys.exit(1)
    logger.info(
        "[Phase8] Dynamic PCA loaded: %d components; using first %d.",
        len(ipca.explained_variance_), k,
    )

    # ── Load static embeddings ───────────────────────────────────────────────
    try:
        from xtaldist.io import structure_site_embeddings  # noqa: F401
    except ImportError as e:
        logger.error("[Phase8] xtaldist not available: %s", e)
        sys.exit(1)

    emb_file = (
        args.output_dir / "hull_mean_embeddings.h5"
        if args.static_emb == "hull"
        else args.output_dir / "global_mean_embeddings.h5"
    )
    if not emb_file.exists():
        logger.error("[Phase8] Static embedding file not found: %s", emb_file)
        sys.exit(1)

    static_emb_raw = load_embeddings_h5(emb_file)
    logger.info(
        "[Phase8] Loaded %s static embeddings (%d elements).",
        args.static_emb, len(static_emb_raw),
    )

    # Compress static to k=k_fixed
    static_emb_k = compress_static_embeddings(static_emb_raw, k)
    logger.info("[Phase8] Static embeddings compressed to k=%d.", k)

    # ── Collect polymorph pairs ───────────────────────────────────────────────
    selected, pairs, node_mats = collect_polymorph_data(
        parquet_dir = args.parquet_dir,
        atomic_dir  = args.atomic_dir,
        norm_params = norm_params,
        n_pairs     = args.n_pairs,
        cache_path  = args.output_dir / "polymorph_metadata_cache.parquet",
    )
    if len(pairs) < 3:
        logger.error("[Phase8] Not enough polymorph pairs (%d). Exiting.", len(pairs))
        sys.exit(1)

    # ── Dynamic Chamfer@k (computed once, reused in both tests) ──────────────
    logger.info("[Phase8] Computing Dynamic Chamfer@k=%d ...", k)
    d_ch, valid_ch = compute_dynamic_chamfer_k(pairs, node_mats, ipca, k)

    # ── T8.1 ─────────────────────────────────────────────────────────────────
    logger.info("[Phase8] ── T8.1: k=%d dual-compression correlation ──", k)
    d_amd_default, valid_amd_default = compute_static_amd_distances(
        selected, pairs, static_emb_k, k_amd=args.k_amd, w_chem=0.5,
    )
    t81_results = test_T8_1(
        pairs, d_amd_default, valid_amd_default,
        d_ch, valid_ch,
        args.figures_dir, k,
    )

    # ── T8.3 ─────────────────────────────────────────────────────────────────
    logger.info("[Phase8] ── T8.3: progressive dual-compression sweep ──")
    t83_results = test_T8_3_dual_sweep(
        selected        = selected,
        pairs           = pairs,
        node_mats       = node_mats,
        static_emb_raw  = static_emb_raw,
        ipca            = ipca,
        k_amd           = args.k_amd,
        figures_dir     = args.figures_dir,
        w_chem          = 0.5,
        figures_ref_dir = args.figures_dir,
    )

    # ── T8.4 ─────────────────────────────────────────────────────────────────
    logger.info("[Phase8] ── T8.4: static fixed @ k=%d, dynamic swept ──", STATIC_FIXED_K)
    t84_results = test_T8_4_static_fixed_sweep(
        selected        = selected,
        pairs           = pairs,
        node_mats       = node_mats,
        static_emb_raw  = static_emb_raw,
        ipca            = ipca,
        k_amd           = args.k_amd,
        figures_dir     = args.figures_dir,
        w_chem          = 0.5,
        t83_results     = t83_results,
    )

    # ── T8.2 ─────────────────────────────────────────────────────────────────
    logger.info("[Phase8] ── T8.2: w_chem sweep at k=%d ──", k)
    t82_results = test_T8_2_wchem_sweep(
        selected     = selected,
        pairs        = pairs,
        static_emb_k = static_emb_k,
        d_ch         = d_ch,
        valid_ch     = valid_ch,
        figures_dir  = args.figures_dir,
        k_amd        = args.k_amd,
        k            = k,
        w_chem_values = W_CHEM_VALUES,
    )

    # ── Save JSON ─────────────────────────────────────────────────────────────
    out = {
        "description": (
            "Phase 8: T8.1 dual-PCA @ k=10 (independent bases); "
            "T8.2 w_chem sweep @ k=10; T8.3 progressive dual-compression k sweep; "
            "T8.4 static fixed@88 dynamic swept."
        ),
        "static_emb_used": args.static_emb,
        "k_fixed":         k,
        "k_amd":           args.k_amd,
        "n_pairs_target":  args.n_pairs,
        "T8_1":            t81_results,
        "T8_2":            t82_results,
        "T8_3":            t83_results,
        "T8_4":            t84_results,
    }
    json_path = args.figures_dir / "phase8_final_validation.json"
    with open(json_path, "w") as fh:
        json.dump(_json_safe(out), fh, indent=2)
    logger.info("[Phase8] Results saved → %s", json_path)
    logger.info("Phase 8 complete.")


if __name__ == "__main__":
    main()
