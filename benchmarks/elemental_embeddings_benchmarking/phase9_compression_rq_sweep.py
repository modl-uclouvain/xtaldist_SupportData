#!/usr/bin/env python3
"""
Phase 9: Compression-Method RQ Sweep
=====================================
Extends the Phase 6 PCA-only RQ sweep to ALL compression methods:
PCA, JL (dense), JL-sparse, NMF, and coherence-optimised projection.

For each (embedding, method, dimension) combination, runs:
  RQ1 – Linear probing accuracy (logistic regression on chemical labels)
  RQ2 – k-NN Jaccard overlap with chemical property neighbourhoods
  RQ3 – UMAP trustworthiness (2D projection faithfulness)
  RQ4 – Chemical analogy accuracy (vector arithmetic retrieval)

This closes the gap noted in Supplementary Section E5 caveat #2:
"Non-PCA methods are evaluated only for composition recovery."

Usage:
    python phase9_compression_rq_sweep.py [--figures-dir DIR] [--output-dir DIR]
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

from utils.embedding_utils import load_embeddings_h5, get_element_info
from utils.plotting_utils import _save_figure_multi_format, FONT_SIZE_TITLE, FONT_SIZE_LABEL, FONT_SIZE_TICK, FONT_SIZE_LEGEND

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
    """Load the full-dimensional embeddings for a given source."""
    if emb_source == "mattervial":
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
    """Load compressed embeddings for a given (source, method, k) combination."""
    symbols_all = sorted(_load_full_embeddings(emb_source).keys())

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
        M = data["M_compressed"]  # (n_elem, k)
        symbols = sorted(_load_full_embeddings(emb_source).keys())
        n = min(len(symbols), M.shape[0])
        return {symbols[i]: M[i] for i in range(n)}

    raise ValueError(f"Unknown method: {method}")


# ── RQ test wrappers ───────────────────────────────────────────────────────────

def _run_rq1_rq2_rq4(
    all_embs: dict[str, dict[str, np.ndarray]],
    element_info: dict,
    figures_dir: Path,
) -> dict:
    """Run RQ1, RQ2, RQ4 on a dict of {label: emb_dict}."""
    from phase1_representational_quality import (
        rq1_linear_probing, rq2_knn_jaccard, rq4_analogy,
    )
    detail_dir = figures_dir / "phase9_rq_detail"
    detail_dir.mkdir(parents=True, exist_ok=True)

    rq1_results = rq1_linear_probing(all_embs, element_info, detail_dir, prefix="phase9_")
    rq2_results = rq2_knn_jaccard(all_embs, element_info, detail_dir, prefix="phase9_")
    rq4_results = rq4_analogy(all_embs, detail_dir, prefix="phase9_")

    return {"rq1": rq1_results, "rq2": rq2_results, "rq4": rq4_results}


def _run_rq3(
    all_embs: dict[str, dict[str, np.ndarray]],
    figures_dir: Path,
) -> dict:
    """Run RQ3 (UMAP trustworthiness) on a dict of {label: emb_dict}."""
    from phase1_representational_quality import rq3_trustworthiness
    detail_dir = figures_dir / "phase9_rq_detail"
    detail_dir.mkdir(parents=True, exist_ok=True)
    return rq3_trustworthiness(all_embs, detail_dir, prefix="phase9_")


# ── Plotting ───────────────────────────────────────────────────────────────────

def _plot_rq_sweep_by_method(
    sweep: dict, k_values: list[int], figures_dir: Path,
    emb_source: str,
) -> None:
    """
    4-panel line chart: RQ1 / RQ2 / RQ3 / RQ4 metric vs k,
    one line per compression method.
    """
    methods_present = [m for m in COMPRESSION_METHODS if m in sweep]

    panels = [
        (
            "rq1", "RQ1: Linear Probing (mean accuracy)",
            lambda r: float(np.nanmean([float(v) for v in r.values()
                                        if v is not None])) if r else float("nan"),
        ),
        (
            "rq2", "RQ2: k-NN Jaccard (mean similarity)",
            lambda r: float(np.nanmean([float(v) for v in r.values()
                                        if v is not None])) if r else float("nan"),
        ),
        (
            "rq3", "RQ3: UMAP Trustworthiness (k=5)",
            lambda r: float(r.get("trustworthiness", [float("nan")])[0])
                      if r and r.get("trustworthiness") else float("nan"),
        ),
        (
            "rq4", "RQ4: Chemical Analogy (top-1 accuracy)",
            lambda r: float(r.get("top1_accuracy", float("nan"))),
        ),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()

    for ax, (rq_key, rq_label, extract_fn) in zip(axes, panels):
        for method in methods_present:
            ks = sorted(sweep[method].keys())
            vals = [extract_fn(sweep[method][k].get(rq_key, {})) for k in ks]
            ax.plot(
                ks, vals,
                marker=METHOD_MARKERS.get(method, "o"),
                linewidth=2, markersize=6,
                color=METHOD_COLORS.get(method, "gray"),
                label=METHOD_LABELS.get(method, method),
            )

        ax.set_xlabel("Compression dimension (k)", fontsize=FONT_SIZE_LABEL)
        ax.set_ylabel(rq_label, fontsize=FONT_SIZE_LABEL)
        ax.set_xticks(k_values)
        ax.tick_params(labelsize=FONT_SIZE_TICK)
        ax.legend(fontsize=FONT_SIZE_LEGEND)
        ax.grid(True, alpha=0.3)

    plt.tight_layout(rect=[0, 0, 1, 1])
    _save_figure_multi_format(fig, figures_dir / f"phase9_rq_sweep_{emb_source}")
    plt.close(fig)
    logger.info("[Phase9] RQ sweep plot saved for %s", emb_source)


def _plot_rq_bar_chart(
    sweep: dict, k_values: list[int], figures_dir: Path,
    emb_source: str,
) -> None:
    """Grouped bar chart: one panel per RQ, x-axis = k, bars = methods."""
    methods_present = [m for m in COMPRESSION_METHODS if m in sweep]

    panels = [
        ("rq1", "RQ1: Linear Probing",
         lambda r: float(np.nanmean([float(v) for v in r.values()
                                     if v is not None])) if r else float("nan")),
        ("rq2", "RQ2: k-NN Jaccard",
         lambda r: float(np.nanmean([float(v) for v in r.values()
                                     if v is not None])) if r else float("nan")),
        ("rq3", "RQ3: Trustworthiness",
         lambda r: float(r.get("trustworthiness", [float("nan")])[0])
                   if r and r.get("trustworthiness") else float("nan")),
        ("rq4", "RQ4: Analogy Top-1",
         lambda r: float(r.get("top1_accuracy", float("nan")))),
    ]

    x = np.arange(len(k_values))
    n_methods = len(methods_present)
    width = 0.8 / max(n_methods, 1)

    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    axes = axes.flatten()

    for ax, (rq_key, rq_title, extract_fn) in zip(axes, panels):
        for mi, method in enumerate(methods_present):
            ks = sorted(sweep[method].keys())
            vals = [extract_fn(sweep[method][k].get(rq_key, {})) for k in ks]
            offset = (mi - (n_methods - 1) / 2) * width
            bars = ax.bar(
                x + offset, vals, width * 0.9,
                label=METHOD_LABELS.get(method, method),
                color=METHOD_COLORS.get(method, "gray"),
                alpha=0.85,
            )
            for bar, v in zip(bars, vals):
                if np.isfinite(v):
                    ax.text(
                        bar.get_x() + bar.get_width() / 2,
                        bar.get_height() + 0.005,
                        f"{v:.2f}",
                        ha="center", va="bottom", fontsize=7,
                        color=METHOD_COLORS.get(method, "gray"),
                        fontweight="bold",
                    )

        ax.set_xticks(x)
        ax.set_xticklabels([str(k) for k in k_values], fontsize=FONT_SIZE_TICK)
        ax.set_xlabel("Compression dimension (k)", fontsize=FONT_SIZE_LABEL)
        ax.set_title(rq_title, fontsize=FONT_SIZE_LABEL, fontweight="bold")
        ax.legend(fontsize=FONT_SIZE_LEGEND)
        ax.grid(True, alpha=0.3, axis="y")

    plt.tight_layout(rect=[0, 0, 1, 1])
    _save_figure_multi_format(fig, figures_dir / f"phase9_rq_bars_{emb_source}")
    plt.close(fig)
    logger.info("[Phase9] RQ bar chart saved for %s", emb_source)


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
        description="Phase 9: Compression-method RQ sweep (RQ1–RQ4)"
    )
    parser.add_argument("--figures-dir", type=Path, default=DEFAULT_FIGURES_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--coherence-dir", type=Path, default=DEFAULT_COHERENCE_DIR)
    parser.add_argument("--embeddings", nargs="+", default=EMBEDDING_SOURCES,
                        help="Which embeddings to test")
    parser.add_argument("--methods", nargs="+", default=COMPRESSION_METHODS,
                        help="Which compression methods to test")
    parser.add_argument("--k-values", nargs="+", type=int, default=K_VALUES,
                        help="Compression dimensions to sweep")
    parser.add_argument("--skip-rq3", action="store_true",
                        help="Skip RQ3 (UMAP trustworthiness, slow)")
    args = parser.parse_args()
    args.figures_dir.mkdir(parents=True, exist_ok=True)

    element_info = get_element_info()

    all_results: dict = {}

    for emb_source in args.embeddings:
        logger.info("=== Phase 9: %s embeddings ===", emb_source)
        sweep: dict[str, dict] = {}

        for method in args.methods:
            sweep[method] = {}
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

                sweep[method][k] = {"_emb_dict": emb_dict, "label": label}
                logger.info("  Loaded %s (%d elements, %dD)",
                            label, len(emb_dict),
                            len(next(iter(emb_dict.values()))))

        # Batch RQ1/RQ2/RQ4 — collect all variants into one dict
        all_embs_rq124: dict[str, dict[str, np.ndarray]] = {}
        for method, method_sweep in sweep.items():
            for k, entry in method_sweep.items():
                all_embs_rq124[entry["label"]] = entry["_emb_dict"]

        if all_embs_rq124:
            logger.info("Running RQ1/RQ2/RQ4 for %d variants ...", len(all_embs_rq124))
            rq124 = _run_rq1_rq2_rq4(all_embs_rq124, element_info, args.figures_dir)

            # Dispatch results back into sweep structure
            for method, method_sweep in sweep.items():
                for k, entry in method_sweep.items():
                    lbl = entry["label"]
                    method_sweep[k]["rq1"] = rq124["rq1"].get(lbl, {})
                    method_sweep[k]["rq2"] = rq124["rq2"].get(lbl, {})
                    method_sweep[k]["rq4"] = rq124["rq4"].get(lbl, {})

        # RQ3 separately (slow due to UMAP)
        if not args.skip_rq3 and all_embs_rq124:
            logger.info("Running RQ3 (UMAP trustworthiness) for %d variants ...", len(all_embs_rq124))
            rq3 = _run_rq3(all_embs_rq124, args.figures_dir)
            for method, method_sweep in sweep.items():
                for k, entry in method_sweep.items():
                    lbl = entry["label"]
                    method_sweep[k]["rq3"] = rq3.get(lbl, {})

        # Clean out raw embeddings before saving
        for method, method_sweep in sweep.items():
            for k, entry in method_sweep.items():
                entry.pop("_emb_dict", None)

        all_results[emb_source] = sweep

        # Plot
        _plot_rq_sweep_by_method(sweep, args.k_values, args.figures_dir, emb_source)
        _plot_rq_bar_chart(sweep, args.k_values, args.figures_dir, emb_source)

        # Log summary
        for method in args.methods:
            if method not in sweep:
                continue
            ks = sorted(sweep[method].keys())
            for k in ks:
                r1 = sweep[method][k].get("rq1", {})
                r2 = sweep[method][k].get("rq2", {})
                r4 = sweep[method][k].get("rq4", {})
                r3 = sweep[method][k].get("rq3", {})
                lp = float(np.nanmean([float(v) for v in r1.values()
                                       if v is not None])) if r1 else float("nan")
                jac = float(np.nanmean([float(v) for v in r2.values()
                                        if v is not None])) if r2 else float("nan")
                ana = float(r4.get("top1_accuracy", float("nan")))
                trust = float(r3.get("trustworthiness", [float("nan")])[0]) \
                        if r3 and r3.get("trustworthiness") else float("nan")
                logger.info(
                    "  %-12s k=%-3d  LP=%.3f  Jaccard=%.3f  Trust=%.3f  Analogy=%.3f",
                    METHOD_LABELS.get(method, method), k, lp, jac, trust, ana,
                )

    # Save JSON
    out_json = args.figures_dir / "phase9_rq_sweep.json"
    with open(out_json, "w") as fh:
        json.dump(_json_safe(all_results), fh, indent=2)
    logger.info("[Phase9] Results saved → %s", out_json)

    # Save CSV summary
    rows = []
    for emb_source, sweep in all_results.items():
        for method, method_sweep in sweep.items():
            for k, entry in method_sweep.items():
                r1 = entry.get("rq1", {})
                r2 = entry.get("rq2", {})
                r4 = entry.get("rq4", {})
                r3 = entry.get("rq3", {})
                rows.append({
                    "embedding": emb_source,
                    "method": method,
                    "k": k,
                    "rq1_mean": float(np.nanmean([float(v) for v in r1.values()
                                                  if v is not None])) if r1 else float("nan"),
                    "rq2_mean": float(np.nanmean([float(v) for v in r2.values()
                                                  if v is not None])) if r2 else float("nan"),
                    "rq3_trust_k5": float(r3.get("trustworthiness", [float("nan")])[0])
                                     if r3 and r3.get("trustworthiness") else float("nan"),
                    "rq4_top1": float(r4.get("top1_accuracy", float("nan"))),
                    "rq4_top3": float(r4.get("top3_accuracy", float("nan"))),
                })
    df = pd.DataFrame(rows)
    csv_path = args.figures_dir / "phase9_rq_sweep.csv"
    df.to_csv(csv_path, index=False)
    logger.info("[Phase9] CSV saved → %s", csv_path)

    logger.info("Phase 9 complete.")


if __name__ == "__main__":
    main()
