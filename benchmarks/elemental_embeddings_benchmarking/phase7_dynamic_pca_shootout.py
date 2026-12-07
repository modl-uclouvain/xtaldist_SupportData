#!/usr/bin/env python3
"""
Phase 7: Dynamic Embedding PCA Shootout
=========================================
Fits an IncrementalPCA on **all** atomic MatterVial node embeddings in the
Alexandria database, then sweeps PCA compression ratios k to see how well
Static+AMD (xtaldist) distances correlate with PCA-compressed Dynamic Chamfer
distances over polymorph pairs.

PCA model is **cached**: if <output-dir>/dynamic_pca_model.joblib already
exists the fitting step is skipped entirely (use --force-refit to override).

K sweep: [2, 3, 5, 10, 20, 50, 100, 832]
         k=832 = uncompressed baseline (≡ T5.3 result, r≈0.60).

For each k the workflow is:
  1. Project each polymorph structure's node matrix from 832-dim to k-dim.
  2. Re-standardise each component to unit variance (using sqrt(explained_var)).
  3. Compute symmetric Chamfer distance on the k-dim matrices.
  4. Compute Pearson r( Static+AMD pairwise, Dynamic Chamfer@k pairwise ).

Phase 6 Hull/Global Static-PCA curves are overlaid on the final plot as
reference lines (loaded from figures/phase6_pca_shootout.json if present).

Usage:
    python phase7_dynamic_pca_shootout.py \\
        --atomic-dir  /path/to/alexandria_atomic_features \\
        --parquet-dir /path/to/alexandria_parquet \\
        --output-dir  /path/to/elemental_embeddings \\
        --figures-dir /path/to/figures \\
        --n-pairs 1000 \\
        --k-amd   50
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
from scipy.stats import pearsonr
from scipy.spatial.distance import cdist
from sklearn.decomposition import IncrementalPCA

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

# PCA dimensions to test.  832 = passthrough (no compression).
K_VALUES: list[int] = [2, 3, 5, 10, 20, 50, 100, 832]

# Maximum PCA components to fit.  Must cover all k < 832 in K_VALUES.
N_COMPONENTS_MAX: int = 100

# ── Chamfer distance ─────────────────────────────────────────────────────────

def _chamfer_distance(A: np.ndarray, B: np.ndarray) -> float:
    D = cdist(A, B, metric="euclidean")
    return 0.5 * (float(D.min(axis=1).mean()) + float(D.min(axis=0).mean()))


# ── IncrementalPCA fitting & caching ─────────────────────────────────────────

def fit_dynamic_pca(
    atomic_dir: Path,
    model_save_path: Path,
    norm_params: dict | None,
    n_components: int = N_COMPONENTS_MAX,
    force_refit: bool = False,
) -> IncrementalPCA:
    """
    Fit IncrementalPCA(n_components) on all atomic parquets in atomic_dir.

    Processing:
      - For each parquet: load all atom rows (all FEAT_COLS), Z-normalise with
        global norm_params, then call ipca.partial_fit(X).
      - One parquet is held in RAM at a time (~4–7 GB peak for large files).
      - After fitting, save the model to model_save_path via joblib.

    If model_save_path exists and force_refit=False the model is loaded from
    disk immediately without touching the parquets.
    """
    import joblib

    if model_save_path.exists() and not force_refit:
        logger.info(
            "[Phase7] Loading cached PCA model from %s  (use --force-refit to refit)",
            model_save_path,
        )
        return joblib.load(model_save_path)

    mu    = np.array(norm_params["mean"], dtype=np.float64) if norm_params else None
    sigma = np.array(norm_params["std"],  dtype=np.float64) if norm_params else None

    parquets = sorted(atomic_dir.glob("atomic_mv1_*.parquet"))
    if not parquets:
        raise FileNotFoundError(f"No atomic_mv1_*.parquet found in {atomic_dir}")

    logger.info(
        "[Phase7] Fitting IncrementalPCA(n_components=%d) on %d parquet files ...",
        n_components, len(parquets),
    )
    ipca = IncrementalPCA(n_components=n_components)

    for idx, pf in enumerate(parquets):
        logger.info(
            "[Phase7] Parquet %d/%d: %s",
            idx + 1, len(parquets), pf.name,
        )
        try:
            df = pd.read_parquet(pf, columns=FEAT_COLS)

            # Filter rows where every feature column has the expected dimension.
            # Some parquet rows store a scalar placeholder instead of a full
            # vector (corrupted / missing model output), causing np.vstack to
            # fail with a dimension mismatch.  We check per-column with a fast
            # vectorised apply and keep only rows that are fully valid.
            _EXPECTED_DIMS: dict[str, int] = {
                "feat_MVL_Eform_MP_2019": 32,
                "feat_MVL_Efermi_MP_2019": 32,
                "feat_MVL_Bandgap_classifier_MP_2018": 32,
                "feat_MVL_Bandgap_MP_2018": 32,
                "feat_MVL_logK_MP_2019": 32,
                "feat_MVL_logG_MP_2019": 32,
                "feat_l-MM_v1": 128,
                "feat_l-OFM_v1": 128,
                "feat_ROOST_mpgap": 64,
                "feat_ROOST_oqmd_eform": 64,
                "feat_ORB_v3": 256,
            }
            valid_mask_df = pd.Series(True, index=df.index)
            for col in FEAT_COLS:
                expected = _EXPECTED_DIMS.get(col, 0)
                col_ok = df[col].apply(
                    lambda v, exp=expected: len(np.asarray(v).ravel()) == exp
                )
                valid_mask_df &= col_ok

            n_dropped = int((~valid_mask_df).sum())
            if n_dropped:
                logger.warning(
                    "[Phase7]   Dropped %d / %d rows with wrong feature dims in %s",
                    n_dropped, len(df), pf.name,
                )
                df = df[valid_mask_df].reset_index(drop=True)
            if len(df) == 0:
                logger.warning("[Phase7]   No valid rows in %s, skipping.", pf.name)
                continue

            parts = [
                np.vstack([np.asarray(v, dtype=np.float64).ravel() for v in df[col]])
                for col in FEAT_COLS
            ]
            X = np.hstack(parts)          # (n_atoms_in_file, 832)
            del parts, df                 # free memory before fit

            if mu is not None:
                X = (X - mu) / sigma

            # Drop any rows with NaN / Inf that could corrupt the SVD
            mask = np.isfinite(X).all(axis=1)
            if not mask.all():
                n_bad = int((~mask).sum())
                logger.warning(
                    "[Phase7]   Dropping %d non-finite rows from %s", n_bad, pf.name
                )
                X = X[mask]

            if len(X) < n_components:
                logger.warning(
                    "[Phase7]   Skipping %s: only %d rows < n_components=%d",
                    pf.name, len(X), n_components,
                )
                continue

            ipca.partial_fit(X)
            del X
            logger.info(
                "[Phase7]   partial_fit done  "
                "(cumulative explained var ratio: %.4f at k=%d)",
                float(ipca.explained_variance_ratio_.sum()),
                n_components,
            )
        except Exception as exc:
            logger.warning("[Phase7]   Failed on %s: %s", pf.name, exc)
            continue

    model_save_path.parent.mkdir(parents=True, exist_ok=True)
    import joblib
    joblib.dump(ipca, model_save_path)
    logger.info("[Phase7] PCA model saved → %s", model_save_path)
    return ipca


# ── Dynamic embedding loader (mirrors phase5/6) ───────────────────────────────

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
        log_prefix       = "[Phase7] ",
    )


# ── Static AMD distance computation ──────────────────────────────────────────

def compute_static_amd_distances(
    selected: list[tuple[str, str, object]],
    pairs:    list[tuple[int, int, str]],
    static_emb: dict,
    k_amd: int = 50,
    w_chem: float = 0.5,
) -> np.ndarray:
    """
    Compute AMD pairwise distances for all pairs using static elemental embeddings.
    Returns an array of shape (n_valid_pairs,) — pairs that fail are excluded.
    Also returns a boolean validity mask aligned to `pairs`.
    """
    from xtaldist.io import structure_site_embeddings
    from xtaldist.augmented import build_augmented
    from xtaldist.amd import compute_amd, amd_distance

    structures = [s for _, _, s in selected]
    n = len(structures)

    logger.info("[Phase7] Computing Static AMD vectors for %d structures ...", n)
    amd_vecs: list = [None] * n
    for i, s in enumerate(structures):
        try:
            site_emb    = structure_site_embeddings(s, static_emb)
            aug         = build_augmented(s.cart_coords, site_emb, w_chem)
            amd_vecs[i] = compute_amd(s, aug, k_amd, w_chem=w_chem)
        except Exception:
            pass

    d_list:   list[float] = []
    valid_mask: list[bool] = []
    for i, j, _ in pairs:
        if amd_vecs[i] is not None and amd_vecs[j] is not None:
            try:
                d_list.append(float(amd_distance(amd_vecs[i], amd_vecs[j])))
                valid_mask.append(True)
                continue
            except Exception:
                pass
        d_list.append(float("nan"))
        valid_mask.append(False)

    logger.info(
        "[Phase7] Static AMD distances: %d / %d valid pairs",
        sum(valid_mask), len(pairs),
    )
    return np.array(d_list), np.array(valid_mask, dtype=bool)


# ── PCA projection + Chamfer sweep ───────────────────────────────────────────

def _project_and_standardise(
    mat: np.ndarray,
    pca: IncrementalPCA,
    k: int,
) -> np.ndarray:
    """
    Project an (n_atoms, 832) matrix to k dimensions and re-standardise each
    component to unit variance using sqrt(pca.explained_variance_[:k]).

    For k=832 the raw (already Z-normalised) matrix is returned unchanged.
    """
    if k >= mat.shape[1]:
        return mat   # passthrough for full 832-dim
    mat_k = mat @ pca.components_[:k].T   # (n_atoms, k)  — fast manual transform
    mat_k -= pca.mean_ @ pca.components_[:k].T   # subtract projected mean
    std_k  = np.sqrt(pca.explained_variance_[:k])  # re-standardise
    mat_k /= std_k
    return mat_k


def chamfer_sweep(
    pairs:      list[tuple[int, int, str]],
    node_mats:  list[np.ndarray | None],
    valid_mask: np.ndarray,
    pca:        IncrementalPCA,
    k_values:   list[int],
    d_amd:      np.ndarray,
    bootstrap_n: int = 2_000,
    random_state: int = 42,
) -> dict[int, dict]:
    """
    For each k in k_values:
      - Project node matrices to k dims (or use full 832 for k=832)
      - Compute Chamfer distance for each valid pair
      - Pearson r against d_amd with bootstrap 95% CI
    Returns: {k: {pearson_r, pearson_p, ci_lo, ci_hi, n_pairs, mean_chamfer}}
    """
    results: dict[int, dict] = {}

    for k in k_values:
        label = f"k={k}" if k < 832 else "full (832-dim)"
        logger.info("[Phase7] k=%d (%s): projecting and computing Chamfer ...", k, label)

        d_ch_list: list[float] = []
        d_amd_valid: list[float] = []

        for pair_idx, (i, j, _) in enumerate(pairs):
            if not valid_mask[pair_idx]:
                continue
            if node_mats[i] is None or node_mats[j] is None:
                continue
            try:
                Ai = _project_and_standardise(node_mats[i], pca, k)
                Aj = _project_and_standardise(node_mats[j], pca, k)
                d_ch_list.append(_chamfer_distance(Ai, Aj))
                d_amd_valid.append(d_amd[pair_idx])
            except Exception:
                continue

        if len(d_ch_list) < 3:
            logger.warning("[Phase7] k=%d: too few valid pairs (%d), skipping.", k, len(d_ch_list))
            results[k] = {"pearson_r": float("nan"), "pearson_p": float("nan"),
                          "ci_lo": float("nan"), "ci_hi": float("nan"),
                          "n_pairs": len(d_ch_list), "mean_chamfer": float("nan")}
            continue

        x = np.array(d_amd_valid)
        y = np.array(d_ch_list)
        r_p, p_p = pearsonr(x, y)

        rng_b = np.random.default_rng(random_state + k)
        boot_r: list[float] = []
        for _ in range(bootstrap_n):
            idx = rng_b.integers(0, len(x), size=len(x))
            xb, yb = x[idx], y[idx]
            if np.std(xb) < 1e-10 or np.std(yb) < 1e-10:
                continue
            rb, _ = pearsonr(xb, yb)
            boot_r.append(rb)
        ci_lo = float(np.percentile(boot_r, 2.5))  if boot_r else float("nan")
        ci_hi = float(np.percentile(boot_r, 97.5)) if boot_r else float("nan")

        results[k] = {
            "pearson_r":    float(r_p),
            "pearson_p":    float(p_p),
            "ci_lo":        ci_lo,
            "ci_hi":        ci_hi,
            "n_pairs":      len(d_ch_list),
            "mean_chamfer": float(y.mean()),
        }
        logger.info(
            "[Phase7] k=%-4d  r=%+.4f  95%%CI=[%.3f,%.3f]  n=%d  mean_Chamfer=%.4f",
            k, r_p, ci_lo, ci_hi, len(d_ch_list), float(y.mean()),
        )

    return results


# ── Plotting ─────────────────────────────────────────────────────────────────

def _load_phase6_reference(figures_dir: Path) -> dict | None:
    """Load Phase 6 static-PCA shootout results for overlay (optional)."""
    p = figures_dir / "phase6_pca_shootout.json"
    if not p.exists():
        return None
    try:
        with open(p) as fh:
            data = json.load(fh)
        return data.get("pca_shootout", {})
    except Exception:
        return None


def plot_shootout(
    results:     dict[int, dict],
    phase6_ref:  dict | None,
    figures_dir: Path,
    k_values:    list[int],
) -> None:
    """
    Single line plot: Pearson r vs k (log x-axis).
    Dynamic PCA curve in teal; Phase 6 Hull/Global static-PCA curves overlaid
    in orange/blue as dashed reference lines.
    """
    ks   = [k for k in k_values if k in results and np.isfinite(results[k]["pearson_r"])]
    rs   = [results[k]["pearson_r"] for k in ks]
    cis  = [(results[k]["ci_lo"], results[k]["ci_hi"]) for k in ks]

    fig, ax = plt.subplots(figsize=(9, 5))

    # Dynamic PCA curve (main result)
    ax.plot(ks, rs, marker="o", linewidth=2.2, markersize=7,
            color="#27ae60", label="Dynamic PCA (this work)", zorder=4)

    # Confidence interval band
    ci_lo_arr = np.array([c[0] for c in cis])
    ci_hi_arr = np.array([c[1] for c in cis])
    ax.fill_between(ks, ci_lo_arr, ci_hi_arr, alpha=0.15, color="#27ae60")

    # Annotate points
    ref_ds = list(phase6_ref.keys()) if phase6_ref else []
    for k_val, r_val in zip(ks, rs):
        # If other lines exist, position above/below the highest reference line
        ref_vals = []
        for ds in ref_ds:
            rv = phase6_ref[ds].get(str(k_val), {}).get("pearson_r")
            if rv is not None and np.isfinite(float(rv)):
                ref_vals.append(float(rv))
        max_ref = max(ref_vals) if ref_vals else None
        is_above = (max_ref is None) or (r_val >= max_ref)
        vert_offset = 9 if is_above else -11
        va_pos = "bottom" if is_above else "top"
        ax.annotate(
            f"{r_val:.3f}",
            xy=(k_val, r_val),
            xytext=(0, vert_offset),
            textcoords="offset points",
            ha="center", va=va_pos,
            fontsize=7.5, color="#27ae60", fontweight="bold",
        )

    # Phase 6 overlay (dashed reference)
    p6_colors = {"Hull": "#e67e22", "Global": "#2980b9"}
    if phase6_ref:
        for ds_name, ds_results in phase6_ref.items():
            p6_ks = sorted(int(k) for k in ds_results if int(k) in k_values)
            p6_rs = []
            p6_ks_valid = []
            for kk in p6_ks:
                rv = ds_results[str(kk)].get("pearson_r")
                if rv is not None and np.isfinite(float(rv)):
                    p6_rs.append(float(rv))
                    p6_ks_valid.append(kk)
            if p6_ks_valid:
                ax.plot(
                    p6_ks_valid, p6_rs,
                    marker="s", linewidth=1.5, markersize=5, linestyle="--",
                    color=p6_colors.get(ds_name, "gray"),
                    alpha=0.75,
                    label=f"Static PCA {ds_name} (Phase 6 ref)",
                    zorder=3,
                )

    ax.set_xscale("log")
    ax.set_xticks(k_values)
    ax.set_xticklabels(
        [str(k) if k < 832 else "Full\n(832d)" for k in k_values],
        fontsize=FONT_SIZE_TICK,
    )
    ax.set_xlabel("PCA Components  (k)", fontsize=FONT_SIZE_LABEL)
    ax.set_ylabel("Pearson r  (Static+AMD  vs  Dynamic Chamfer@k)", fontsize=FONT_SIZE_LABEL)
    ax.set_title(
        "Phase 7 – Dynamic Embedding PCA Shootout\n"
        "Static+AMD (xtaldist) vs PCA-compressed Dynamic GNN Chamfer  "
        "│  polymorph-restricted pairs",
        fontsize=FONT_SIZE_TITLE, fontweight="bold",
    )
    ax.axvline(x=832, color="gray", linestyle=":", linewidth=1.0, alpha=0.55)
    ax.text(832 * 0.82, ax.get_ylim()[0] + 0.005, "full dim", fontsize=8, color="gray")
    ax.legend(fontsize=FONT_SIZE_LEGEND)
    ax.grid(True, alpha=0.3, which="both")

    # Inset: mean Chamfer vs k (shows how distances scale with compression)
    ax_in = ax.inset_axes([0.67, 0.07, 0.30, 0.28])
    mc_ks = [k for k in ks if np.isfinite(results[k]["mean_chamfer"])]
    mc_rs = [results[k]["mean_chamfer"] for k in mc_ks]
    ax_in.plot(mc_ks, mc_rs, marker=".", color="#27ae60", linewidth=1.5)
    ax_in.set_xscale("log")
    ax_in.set_xlabel("k", fontsize=7)
    ax_in.set_ylabel("Mean Chamfer", fontsize=7)
    ax_in.set_title("Scale vs k", fontsize=7)
    ax_in.tick_params(labelsize=6)
    ax_in.grid(True, alpha=0.3, which="both")

    plt.tight_layout()
    _save_figure_multi_format(fig, figures_dir / "phase7_dynamic_pca_shootout")
    plt.close(fig)
    logger.info(
        "[Phase7] Plot saved → %s", figures_dir / "phase7_dynamic_pca_shootout.png"
    )


# ── JSON helper ───────────────────────────────────────────────────────────────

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
        description=(
            "Phase 7: Dynamic PCA shootout — compresses GNN node embeddings with "
            "IncrementalPCA and measures how well Static+AMD reconstructs the "
            "compressed Chamfer distances at each k."
        )
    )
    parser.add_argument("--atomic-dir",   type=Path, default=DEFAULT_ATOMIC_DIR,
                        help="Directory containing atomic_mv1_*.parquet files")
    parser.add_argument("--parquet-dir",  type=Path, default=DEFAULT_PARQUET_DIR,
                        help="Directory containing alexandria_*.parquet files")
    parser.add_argument("--output-dir",   type=Path, default=DEFAULT_OUTPUT_DIR,
                        help="Directory for embeddings / PCA model cache")
    parser.add_argument("--figures-dir",  type=Path, default=DEFAULT_FIGURES_DIR,
                        help="Output directory for figures and JSON")
    parser.add_argument("--n-pairs",      type=int,  default=1000,
                        help="Target number of polymorph pairs")
    parser.add_argument("--k-amd",        type=int,  default=50,
                        help="k for AMD vector computation")
    parser.add_argument("--w-chem",       type=float, default=0.5,
                        help="Chemical weighting in xtaldist AMD (default 0.5)")
    parser.add_argument("--n-components", type=int,  default=N_COMPONENTS_MAX,
                        help=f"Max PCA components to fit (default {N_COMPONENTS_MAX})")
    parser.add_argument("--static-emb",   type=str,  default="global",
                        choices=["hull", "global"],
                        help="Which static embedding to use for AMD distances")
    parser.add_argument("--force-refit",  action="store_true",
                        help="Re-fit PCA even if cached model exists")
    args = parser.parse_args()

    args.figures_dir.mkdir(parents=True, exist_ok=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # ── Norm params ──────────────────────────────────────────────────────────
    norm_params_path = args.output_dir / "normalization_params.json"
    norm_params = (
        load_normalization_params(norm_params_path)
        if norm_params_path.exists() else None
    )
    if norm_params is None:
        logger.warning(
            "[Phase7] normalization_params.json not found at %s. "
            "Dynamic embeddings will NOT be Z-normalised.", norm_params_path
        )

    # ── 1. Fit / load PCA ────────────────────────────────────────────────────
    pca_model_path = args.output_dir / "dynamic_pca_model.joblib"
    ipca = fit_dynamic_pca(
        atomic_dir      = args.atomic_dir,
        model_save_path = pca_model_path,
        norm_params     = norm_params,
        n_components    = args.n_components,
        force_refit     = args.force_refit,
    )
    logger.info(
        "[Phase7] PCA ready: %d components, cumulative explained var = %.4f",
        len(ipca.explained_variance_ratio_),
        float(ipca.explained_variance_ratio_.sum()),
    )

    # ── 2. Collect polymorph pairs ───────────────────────────────────────────
    try:
        from xtaldist.io import structure_site_embeddings  # noqa: F401
    except ImportError as e:
        logger.error("[Phase7] xtaldist not available: %s", e)
        sys.exit(1)

    selected, pairs, node_mats = collect_polymorph_data(
        parquet_dir  = args.parquet_dir,
        atomic_dir   = args.atomic_dir,
        norm_params  = norm_params,
        n_pairs      = args.n_pairs,
        cache_path   = args.output_dir / "polymorph_metadata_cache.parquet",
    )
    if len(pairs) < 3:
        logger.error("[Phase7] Not enough polymorph pairs (%d). Exiting.", len(pairs))
        sys.exit(1)

    # ── 3. Static AMD distances (computed once, reused across all k) ─────────
    emb_file = (
        args.output_dir / "hull_mean_embeddings.h5"
        if args.static_emb == "hull"
        else args.output_dir / "global_mean_embeddings.h5"
    )
    if not emb_file.exists():
        logger.error("[Phase7] Static embedding file not found: %s", emb_file)
        sys.exit(1)

    static_emb = load_embeddings_h5(emb_file)
    logger.info("[Phase7] Loaded %s static embeddings (%d elements)", args.static_emb, len(static_emb))

    d_amd, valid_mask = compute_static_amd_distances(
        selected, pairs, static_emb, k_amd=args.k_amd, w_chem=args.w_chem,
    )

    # ── 4. PCA-compression + Chamfer sweep ───────────────────────────────────
    k_values = [k for k in K_VALUES if k <= args.n_components or k == 832]
    results = chamfer_sweep(
        pairs       = pairs,
        node_mats   = node_mats,
        valid_mask  = valid_mask,
        pca         = ipca,
        k_values    = k_values,
        d_amd       = d_amd,
        bootstrap_n = 2_000,
        random_state = 42,
    )

    # ── 5. Save JSON ─────────────────────────────────────────────────────────
    out = {
        "description": (
            "Phase 7 Dynamic PCA Shootout: Pearson r between Static+AMD and "
            "PCA-compressed Dynamic Chamfer at each k."
        ),
        "static_emb_used": args.static_emb,
        "n_components_fitted": int(len(ipca.explained_variance_ratio_)),
        "cumulative_explained_variance": float(ipca.explained_variance_ratio_.sum()),
        "k_values": k_values,
        "results": results,
    }
    json_path = args.figures_dir / "phase7_dynamic_pca_shootout.json"
    with open(json_path, "w") as fh:
        json.dump(_json_safe(out), fh, indent=2)
    logger.info("[Phase7] Results saved → %s", json_path)

    # ── 6. Plot ──────────────────────────────────────────────────────────────
    phase6_ref = _load_phase6_reference(args.figures_dir)
    if phase6_ref:
        logger.info("[Phase7] Phase 6 reference loaded (%d datasets).", len(phase6_ref))
    else:
        logger.info("[Phase7] No Phase 6 reference found — plot will show dynamic curve only.")

    plot_shootout(results, phase6_ref, args.figures_dir, k_values)
    logger.info("Phase 7 complete.")


if __name__ == "__main__":
    main()
