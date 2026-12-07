#!/usr/bin/env python3
"""
Phase 6: PCA Dimensionality Shootout
======================================
How does reducing the static embedding dimensionality via PCA affect the
ability of xtaldist AMD to reconstruct Dynamic GNN geometric distances?

For each PCA dimension k we compute the Pearson r between:
  - d_amd  : pairwise AMD distance using the k-dim static embeddings (w_chem=0.5)
  - d_dyn  : symmetric Chamfer distance over full 832-dim GNN node matrices
             (pre-computed from atomic_features parquets)

This is done for two static embedding sets (Hull vs Global) across:
  K_VALUES = [2, 3, 5, 10, 20, 50, 100, 832]

All pairs are restricted to polymorphs (same reduced formula) to remove
chemical confounds — identical design to the T5.3 reconstruction test.

Usage:
    python phase6_pca_shootout.py [--n-pairs 200] [--k-amd 50]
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
from sklearn.decomposition import PCA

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

BASE               = Path(__file__).parent.parent
DEFAULT_PARQUET_DIR = BASE / "alexandria_parquet"
DEFAULT_ATOMIC_DIR  = BASE / "alexandria_atomic_features"
DEFAULT_OUTPUT_DIR  = BASE / "elemental_embeddings"
DEFAULT_FIGURES_DIR = BASE / "figures"

K_VALUES: list[int] = [2, 3, 5, 10, 20, 50, 88, 832]  # 832 = full dim (no PCA)


# ── Dynamic embedding loader (standalone, mirrors phase5) ────────────────────

def load_dynamic_embeddings(
    mat_ids: list[str],
    atomic_dir: Path,
    norm_params: dict | None = None,
) -> dict[str, np.ndarray]:
    """Load pre-computed (n_atoms, 832) node embeddings from atomic parquets."""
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


def _chamfer_distance(A: np.ndarray, B: np.ndarray) -> float:
    D = cdist(A, B, metric="euclidean")
    return 0.5 * (float(D.min(axis=1).mean()) + float(D.min(axis=0).mean()))


# ── Data collection (truly-random via utils.polymorph_utils) ──────────────────

def collect_polymorph_data(
    parquet_dir: Path,
    atomic_dir: Path,
    norm_params: dict | None,
    n_pairs: int,
    cache_path: Path | None = None,
    random_state: int = 42,
) -> tuple[list, list]:
    """
    Truly-random polymorph pair collector.  Delegates to
    utils.polymorph_utils.collect_polymorph_data_random (two-pass approach).

    Returns
    -------
    selected : list of (formula, mat_id, structure)
    pairs    : list of (i, j, formula, d_dyn)  — index into selected
    """
    if cache_path is None:
        cache_path = parquet_dir.parent / "polymorph_metadata_cache.parquet"

    selected, _pairs, node_mats = collect_polymorph_data_random(
        parquet_dir      = parquet_dir,
        atomic_dir       = atomic_dir,
        norm_params      = norm_params,
        n_pairs          = n_pairs,
        cache_path       = cache_path,
        load_node_emb_fn = load_dynamic_embeddings,
        random_state     = random_state,
        log_prefix       = "[Phase6] ",
    )

    # Compute ground-truth Chamfer distances and attach as 4th element
    pairs: list[tuple[int, int, str, float]] = []
    for i, j, formula in _pairs:
        if node_mats[i] is None or node_mats[j] is None:
            continue
        try:
            d_d = _chamfer_distance(node_mats[i], node_mats[j])
            pairs.append((i, j, formula, d_d))
        except Exception:
            continue

    logger.info("[Phase6] Ground-truth Chamfer distances for %d pairs.", len(pairs))
    return selected, pairs


# ── PCA + xtaldist AMD correlation ───────────────────────────────────────────

def _apply_pca(static_emb_raw: dict[str, np.ndarray], k: int) -> dict[str, np.ndarray]:
    """
    Project the 89×832 embedding matrix to k dimensions via PCA.
    Because the original 832-D embeddings are L2-normalized (Phase 1),
    we strictly L2-normalize the PCA components to guarantee the geometric
    distances remain on the exact same scale (unit hypersphere) for w_chem.
    """
    elements = sorted(static_emb_raw.keys())
    mat = np.array([static_emb_raw[el] for el in elements], dtype=np.float64)
    n_samples, n_features = mat.shape

    if k >= n_features:
        mat_k = mat  # full 832-dim, already L2-normalized from Phase 1
    else:
        # PCA max components = min(n_samples-1, n_features)
        k_safe = min(k, n_samples - 1)
        mat_k = PCA(n_components=k_safe, random_state=0).fit_transform(mat)
        norms = np.linalg.norm(mat_k, axis=1, keepdims=True)
        mat_k = np.divide(mat_k, norms, out=np.zeros_like(mat_k), where=norms != 0)

    return {el: mat_k[i] for i, el in enumerate(elements)}


def pearson_for_embeddings(
    selected: list[tuple[str, str, object]],
    pairs:    list[tuple[int, int, str, float]],
    static_emb: dict[str, np.ndarray],
    k_amd: int = 50,
    w_chem: float = 0.5,
) -> tuple[float, int]:
    """
    Compute AMD pairwise distances for the given static embeddings and
    return Pearson r against the pre-computed d_dyn values.
    """
    from xtaldist.io import structure_site_embeddings
    from xtaldist.augmented import build_augmented
    from xtaldist.amd import compute_amd, amd_distance

    structures = [s for _, _, s in selected]
    n = len(structures)

    amd_vecs: list = [None] * n
    for i, s in enumerate(structures):
        try:
            site_emb   = structure_site_embeddings(s, static_emb)
            aug        = build_augmented(s.cart_coords, site_emb, w_chem)
            amd_vecs[i] = compute_amd(s, aug, k_amd, w_chem=w_chem)
        except Exception as e:
            logger.error(f"Error computing AMD vector for structure {i}: {e}")
            pass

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


# ── Representational quality sweep ──────────────────────────────────────────

def run_rq_sweep(
    raw_embs: dict[str, dict[str, np.ndarray]],
    k_values: list[int],
    element_info: dict,
    figures_dir: Path,
) -> dict[str, dict]:
    """
    Run RQ1 / RQ2 / RQ4 for every (dataset, k) combination.
    Calls each RQ function once with all variants in a single embeddings_dict
    to avoid redundant overhead, producing one bar chart per RQ under the
    'phase6_' prefix as a side-effect.
    """
    from phase1_representational_quality import (
        rq1_linear_probing, rq2_knn_jaccard, rq4_analogy,
    )

    all_embs: dict[str, dict[str, np.ndarray]] = {}
    for ds_name, emb_raw in raw_embs.items():
        for k in k_values:
            all_embs[f"{ds_name} k={k}"] = _apply_pca(emb_raw, k)

    logger.info(
        "[Phase6 RQ] Running RQ1/RQ2/RQ4 for %d embedding variants ...",
        len(all_embs),
    )
    # Route phase1 side-effect bar charts to a detail subdirectory
    detail_dir = figures_dir / "phase6_rq_detail"
    detail_dir.mkdir(parents=True, exist_ok=True)
    rq1_all = rq1_linear_probing(all_embs, element_info, detail_dir, prefix="phase6_")
    rq2_all = rq2_knn_jaccard(all_embs, element_info, detail_dir, prefix="phase6_")
    rq4_all = rq4_analogy(all_embs, detail_dir, prefix="phase6_")

    sweep: dict[str, dict] = {ds_name: {} for ds_name in raw_embs}
    for ds_name in raw_embs:
        for k in k_values:
            label = f"{ds_name} k={k}"
            sweep[ds_name][k] = {
                "rq1": rq1_all.get(label, {}),
                "rq2": rq2_all.get(label, {}),
                "rq4": rq4_all.get(label, {}),
            }
            r1_vals = [v for v in sweep[ds_name][k]["rq1"].values()
                       if v is not None and np.isfinite(float(v))]
            r2_vals = [v for v in sweep[ds_name][k]["rq2"].values()
                       if v is not None and np.isfinite(float(v))]
            logger.info(
                "[Phase6 RQ] %-12s  k=%-4d  "
                "LP(mean)=%.3f  Jaccard(mean)=%.3f  Analogy@1=%.3f",
                ds_name, k,
                float(np.mean(r1_vals)) if r1_vals else float("nan"),
                float(np.mean(r2_vals)) if r2_vals else float("nan"),
                float(sweep[ds_name][k]["rq4"].get("top1_accuracy", float("nan"))),
            )
    _plot_rq_bars_phase6(sweep, k_values, figures_dir)
    return sweep


def _plot_rq_bars_phase6(
    sweep: dict[str, dict],
    k_values: list[int],
    figures_dir: Path,
) -> None:
    """
    One grouped bar chart per RQ metric (RQ1 / RQ2 / RQ4).
    X-axis = PCA k; two bars per group: Hull (orange //) vs Global (blue \\\\).
    """
    colors  = {"Hull": "#e67e22", "Global": "#2980b9"}
    hatches = {"Hull": "//",      "Global": "\\\\"}

    k_labels = [str(k) if k < 832 else "Full\n(832d)" for k in k_values]
    x = np.arange(len(k_values))
    width = 0.38

    panels = [
        (
            "rq1", "phase6_rq1_sweep_bars",
            "RQ1: Linear Probing",
            "Mean Linear Probing Accuracy (4 tasks)",
            lambda r: float(np.nanmean([float(v) for v in r.values()
                                        if v is not None])) if r else float("nan"),
        ),
        (
            "rq2", "phase6_rq2_sweep_bars",
            "RQ2: k-NN Jaccard",
            "Mean k-NN Jaccard Similarity (4 properties)",
            lambda r: float(np.nanmean([float(v) for v in r.values()
                                        if v is not None])) if r else float("nan"),
        ),
        (
            "rq4", "phase6_rq4_sweep_bars",
            "RQ4: Chemical Analogy",
            "Top-1 Analogy Accuracy",
            lambda r: float(r.get("top1_accuracy", float("nan"))),
        ),
    ]

    ds_names = list(sweep.keys())

    for rq_key, fname, rq_title, rq_ylabel, extract_fn in panels:
        fig, ax = plt.subplots(figsize=(12, 5))

        for di, ds_name in enumerate(ds_names):
            offset = (di - (len(ds_names) - 1) / 2) * width
            ds_sweep = sweep[ds_name]
            vals = [extract_fn(ds_sweep.get(k, {}).get(rq_key, {})) for k in k_values]
            bars = ax.bar(
                x + offset, vals, width * 0.9,
                label=ds_name,
                color=colors.get(ds_name, "gray"),
                hatch=hatches.get(ds_name, ""),
                edgecolor="white",
                linewidth=0.8,
                alpha=0.88,
            )
            for bar, v in zip(bars, vals):
                if not np.isnan(v):
                    ax.text(
                        bar.get_x() + bar.get_width() / 2,
                        bar.get_height() + 0.006,
                        f"{v:.2f}",
                        ha="center", va="bottom",
                        fontsize=8,
                        color=colors.get(ds_name, "gray"),
                        fontweight="bold",
                    )

        ax.set_xticks(x)
        ax.set_xticklabels(k_labels, fontsize=FONT_SIZE_TICK)
        ax.set_xlabel("PCA Components  (k)", fontsize=FONT_SIZE_LABEL)
        ax.set_ylabel(rq_ylabel, fontsize=FONT_SIZE_LABEL)
        ax.set_title(
            f"Phase 6 \u2013 {rq_title} vs PCA Dimensionality\n"
            "Hull vs Global  (L2-normalized PCA)  \u2502  right-most = full 832-dim",
            fontsize=FONT_SIZE_TITLE, fontweight="bold",
        )
        ax.axvline(x=len(k_values) - 1.5, color="gray",
                   linestyle=":", linewidth=1.2, alpha=0.6)
        ax.legend(fontsize=FONT_SIZE_LEGEND)
        ax.grid(True, alpha=0.3, axis="y")
        # Compute y-margin based on actual data max
        all_vals = [extract_fn(ds_sweep.get(k, {}).get(rq_key, {}))
                    for ds_sweep in sweep.values() for k in k_values]
        max_val = max([v for v in all_vals if not np.isnan(v)], default=1.0)
        ax.set_ylim(bottom=0, top=max_val * 1.15)
        plt.tight_layout()
        _save_figure_multi_format(fig, figures_dir / fname)
        plt.close(fig)
        logger.info("[Phase6 RQ] Bar chart saved \u2192 %s", figures_dir / f"{fname}.png")


def _plot_rq_sweep(
    sweep: dict[str, dict],
    k_values: list[int],
    figures_dir: Path,
) -> None:
    """3-panel line chart: RQ1 / RQ2 / RQ4 metric vs k for Hull and Global."""
    colors = {"Hull": "#e67e22", "Global": "#2980b9"}

    panels = [
        (
            "rq1",
            "Mean Linear Probing Accuracy",
            lambda r: float(np.nanmean([float(v) for v in r.values()
                                        if v is not None])) if r else float("nan"),
        ),
        (
            "rq2",
            "Mean k-NN Jaccard Similarity",
            lambda r: float(np.nanmean([float(v) for v in r.values()
                                        if v is not None])) if r else float("nan"),
        ),
        (
            "rq4",
            "Chemical Analogy Top-1 Accuracy",
            lambda r: float(r.get("top1_accuracy", float("nan"))),
        ),
    ]

    fig, axes = plt.subplots(3, 1, figsize=(8, 12), sharex=True)
    panel_labels = ["a", "b", "c"]
    for ax, (rq_key, rq_label, extract_fn), panel in zip(axes, panels, panel_labels):
        # Panel letter in top-left corner
        ax.text(
            0.02, 0.96, f"({panel})",
            transform=ax.transAxes,
            fontsize=FONT_SIZE_TITLE, fontweight="bold",
            va="top", ha="left",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                      edgecolor="gray", alpha=0.9),
        )

        # Collect all values for both datasets
        all_ds_vals = {}
        for ds_name, ds_sweep in sweep.items():
            ks   = sorted(int(k) for k in ds_sweep)
            vals = [extract_fn(ds_sweep[k].get(rq_key, {})) for k in ks]
            all_ds_vals[ds_name] = dict(zip(ks, vals))
            ax.plot(
                ks, vals,
                marker="o", linewidth=2, markersize=6,
                color=colors.get(ds_name, "gray"),
                label=ds_name,
            )

        # Smart label positioning: place above if line is higher, below if lower
        ks = sorted(int(k) for k in all_ds_vals[list(all_ds_vals.keys())[0]])
        for ds_name in all_ds_vals:
            for k_val in ks:
                v = all_ds_vals[ds_name].get(k_val)
                if v is None or np.isnan(v):
                    continue

                # Determine if this dataset is above or below the other at this k
                other_ds = [d for d in all_ds_vals if d != ds_name][0]
                other_v = all_ds_vals[other_ds].get(k_val)

                if other_v is not None and not np.isnan(other_v):
                    is_above = v > other_v
                else:
                    is_above = True  # default to above if other is NaN

                vert_offset = 10 if is_above else -12
                va_pos = "bottom" if is_above else "top"

                ax.annotate(
                    f"{v:.2f}",
                    xy=(k_val, v),
                    xytext=(0, vert_offset),
                    textcoords="offset points",
                    ha="center",
                    va=va_pos,
                    fontsize=11,
                    color=colors.get(ds_name, "gray"),
                    clip_on=False,
                )
        ax.set_xscale("log")
        ax.set_xticks(k_values)
        ax.set_xticklabels(
            [str(k) if k < 832 else "Full\n(832d)" for k in k_values],
            fontsize=FONT_SIZE_TICK,
        )
        ax.set_ylabel(rq_label, fontsize=FONT_SIZE_LABEL)
        ax.legend(fontsize=FONT_SIZE_LEGEND)
        ax.grid(True, alpha=0.3, which="both")

    axes[-1].set_xlabel("PCA Components  (k)", fontsize=FONT_SIZE_LABEL)
    # Compute y-margins for each panel based on actual data; leave generous
    # headroom so the value annotations (especially at the maximum) are not
    # clipped by the axes boundary.
    for ax, (rq_key, _, extract_fn) in zip(axes, panels):
        all_vals = [extract_fn(ds_sweep.get(k, {}).get(rq_key, {}))
                    for ds_sweep in sweep.values() for k in k_values]
        max_val = max([v for v in all_vals if not np.isnan(v)], default=1.0)
        min_val = min([v for v in all_vals if not np.isnan(v)], default=0.0)
        span = max_val - min_val
        # Larger top margin for annotations; also keep at least a small floor
        top_margin = max(span * 0.20, 0.05 * max(1.0, max_val))
        bottom_margin = max(span * 0.20, 0.02 * max(1.0, max_val))
        ax.set_ylim(bottom=min_val - bottom_margin, top=max_val + top_margin)
    plt.tight_layout()
    _save_figure_multi_format(fig, figures_dir / "phase6_rq_sweep")
    plt.close(fig)
    logger.info("[Phase6 RQ] Sweep plot saved → %s", figures_dir / "phase6_rq_sweep.png")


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
        description="Phase 6: PCA shootout — how dimensionality reduction affects AMD reconstruction"
    )
    parser.add_argument("--parquet-dir",  type=Path, default=DEFAULT_PARQUET_DIR)
    parser.add_argument("--atomic-dir",   type=Path, default=DEFAULT_ATOMIC_DIR)
    parser.add_argument("--output-dir",   type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--figures-dir",  type=Path, default=DEFAULT_FIGURES_DIR)
    parser.add_argument("--n-pairs",      type=int,  default=200,
                        help="Target polymorph pair count (searches until reached)")
    parser.add_argument("--k-amd",        type=int,  default=50,
                        help="k nearest neighbours for AMD vector computation")
    parser.add_argument("--skip-rq",      action="store_true",
                        help="Skip representational quality sweep (RQ1/RQ2/RQ4)")
    args = parser.parse_args()

    args.figures_dir.mkdir(parents=True, exist_ok=True)

    norm_params_path = args.output_dir / "normalization_params.json"
    norm_params = (
        load_normalization_params(norm_params_path)
        if norm_params_path.exists() else None
    )

    # ── Collect polymorph data once (truly-random) ────────────────────────
    selected, pairs = collect_polymorph_data(
        args.parquet_dir, args.atomic_dir, norm_params, args.n_pairs,
        cache_path=args.output_dir / "polymorph_metadata_cache.parquet",
    )
    if len(pairs) < 3:
        logger.error("[Phase6] Not enough polymorph pairs (%d). Exiting.", len(pairs))
        sys.exit(1)

    # ── PCA shootout loop ────────────────────────────────────────────────────
    datasets = {
        "Hull":   args.output_dir / "hull_mean_embeddings.h5",
        "Global": args.output_dir / "global_mean_embeddings.h5",
    }

    try:
        from xtaldist.io import structure_site_embeddings  # noqa: F401
    except ImportError as e:
        logger.error("[Phase6] xtaldist not available: %s", e)
        sys.exit(1)

    results: dict[str, dict] = {}
    raw_embs: dict[str, dict[str, np.ndarray]] = {}  # kept for RQ sweep

    for ds_name, h5_path in datasets.items():
        if not h5_path.exists():
            logger.warning("[Phase6] %s not found — skipping %s.", h5_path, ds_name)
            continue

        static_emb_raw = load_embeddings_h5(h5_path)
        raw_embs[ds_name] = static_emb_raw
        results[ds_name] = {}

        for k in K_VALUES:
            label = f"k={k}" if k < 832 else "full (832-dim)"
            emb_k = _apply_pca(static_emb_raw, k)
            r, n_valid = pearson_for_embeddings(
                selected, pairs, emb_k, k_amd=args.k_amd,
            )
            results[ds_name][k] = {"pearson_r": r, "n_pairs": n_valid}
            logger.info(
                "[Phase6] %-8s  %-14s  →  r = %+.4f  (n_pairs=%d)",
                ds_name, label, r, n_valid,
            )

    # ── Representational quality sweep ──────────────────────────────────────
    rq_sweep: dict = {}
    if not args.skip_rq and raw_embs:
        element_info = get_element_info()
        rq_sweep = run_rq_sweep(raw_embs, K_VALUES, element_info, args.figures_dir)
        _plot_rq_sweep(rq_sweep, K_VALUES, args.figures_dir)
    else:
        logger.info("[Phase6 RQ] Skipped (--skip-rq).")

    # ── Save JSON ────────────────────────────────────────────────────────────
    out_json = args.figures_dir / "phase6_pca_shootout.json"
    with open(out_json, "w") as fh:
        json.dump(_json_safe({"pca_shootout": results, "rq_sweep": rq_sweep}), fh, indent=2)
    logger.info("[Phase6] Results saved → %s", out_json)

    # ── Plot ─────────────────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(8, 5))
    colors = {"Hull": "#e67e22", "Global": "#2980b9"}

    # Collect all values for smart label positioning
    all_ds_vals = {}
    for ds_name, ds_results in results.items():
        ks = sorted(int(k) for k in ds_results)
        rs = [ds_results[k]["pearson_r"] for k in ks]
        all_ds_vals[ds_name] = dict(zip(ks, rs))
        ax.plot(
            ks, rs,
            marker="o", linewidth=2, markersize=6,
            color=colors.get(ds_name, "gray"),
            label=ds_name,
        )
    
    # Smart label positioning: place above if line is higher, below if lower
    ks = sorted(int(k) for k in all_ds_vals[list(all_ds_vals.keys())[0]])
    for ds_name in all_ds_vals:
        for k_val in ks:
            r_val = all_ds_vals[ds_name].get(k_val)
            if r_val is None or np.isnan(r_val):
                continue
            
            # Determine if this dataset is above or below the other at this k
            other_ds = [d for d in all_ds_vals if d != ds_name][0]
            other_r = all_ds_vals[other_ds].get(k_val)
            
            if other_r is not None and not np.isnan(other_r):
                is_above = r_val > other_r
            else:
                is_above = True  # default to above if other is NaN
            
            vert_offset = 8 if is_above else -10
            va_pos = "bottom" if is_above else "top"
            
            ax.annotate(
                f"{r_val:.2f}",
                xy=(k_val, r_val),
                xytext=(0, vert_offset),
                textcoords="offset points",
                ha="center",
                va=va_pos,
                fontsize=7,
                color=colors.get(ds_name, "gray"),
            )

    ax.set_xscale("log")
    ax.set_xticks(K_VALUES)
    ax.set_xticklabels([str(k) for k in K_VALUES], fontsize=FONT_SIZE_TICK)
    ax.set_xlabel("PCA Components  (k)", fontsize=FONT_SIZE_LABEL)
    ax.set_ylabel("Pearson r  (AMD vs GNN Chamfer)", fontsize=FONT_SIZE_LABEL)
    ax.set_title(
        "Phase 6 – PCA Dimensionality Shootout\n"
        "Hull vs Global static embeddings × polymorph pairs (same reduced formula)",
        fontsize=FONT_SIZE_TITLE,
        fontweight="bold",
    )
    ax.axvline(x=832, color="gray", linestyle=":", linewidth=1, alpha=0.6)
    ax.text(832 * 1.02, ax.get_ylim()[0] + 0.01, "full dim", fontsize=8, color="gray")
    ax.legend(fontsize=FONT_SIZE_LEGEND)
    ax.grid(True, alpha=0.3, which="both")
    plt.tight_layout()

    _save_figure_multi_format(fig, args.figures_dir / "phase6_pca_shootout")
    plt.close(fig)
    logger.info("[Phase6] Plot saved → %s", args.figures_dir / "phase6_pca_shootout.png")
    logger.info("Phase 6 complete.")


if __name__ == "__main__":
    main()
