#!/usr/bin/env python3
"""
Phase 2 – Representational Quality Assessment
==============================================
Runs the same four representational quality tests as Phase 1, but compares:

  - MatterVial Global elemental embeddings  (from ALL structures)
  - MatterVial Hull elemental embeddings    (from hull-restricted / stable structures only)

This answers the key question: does restricting to thermodynamically stable structures
improve the chemical representational quality of the elemental embeddings?

  RQ1 – Linear probing accuracy (logistic regression on embeddings)
  RQ2 – k-NN property retrieval (Jaccard overlap with chemical property neighbourhoods)
  RQ3 – UMAP trustworthiness & continuity (validates visual separation)
  RQ4 – Chemical analogy accuracy (embedding arithmetic, à la Word2Vec)

Usage:
    python phase2_representational_quality.py [--output-dir DIR] [--figures-dir DIR]
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).parent
sys.path.insert(0, str(_HERE))

from utils.embedding_utils import load_embeddings_h5, get_element_info
from phase1_representational_quality import (
    rq1_linear_probing,
    rq2_knn_jaccard,
    rq3_trustworthiness,
    rq4_analogy,
    plot_summary_radar,
)

import matplotlib
matplotlib.use("Agg")

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

DEFAULT_OUTPUT_DIR = _HERE / "elemental_embeddings"
DEFAULT_FIGURES_DIR = _HERE / "figures"

PREFIX = "phase2_"


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Phase 2 – Representational quality assessment")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--figures-dir", type=Path, default=DEFAULT_FIGURES_DIR)
    parser.add_argument("--skip-rq3", action="store_true", help="Skip UMAP trustworthiness (slow)")
    args = parser.parse_args()

    args.figures_dir.mkdir(parents=True, exist_ok=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # ── Load Global embeddings ─────────────────────────────────────────────────
    global_path = args.output_dir / "global_mean_embeddings.h5"
    if not global_path.exists():
        logger.error("Global embeddings not found at %s. Run phase1_global_embeddings.py first.", global_path)
        sys.exit(1)

    # ── Load Hull-restricted embeddings ───────────────────────────────────────
    hull_path = args.output_dir / "hull_mean_embeddings.h5"
    if not hull_path.exists():
        logger.error("Hull embeddings not found at %s. Run phase2_hull_embeddings.py first.", hull_path)
        sys.exit(1)

    logger.info("Loading Global embeddings from %s", global_path)
    global_emb = load_embeddings_h5(global_path)

    logger.info("Loading Hull embeddings from %s", hull_path)
    hull_emb = load_embeddings_h5(hull_path)

    element_info = get_element_info()

    # Restrict to elements present in BOTH embeddings for fair comparison
    common_symbols = sorted(set(global_emb.keys()) & set(hull_emb.keys()))
    logger.info(
        "Common elements: %d  |  Global dim=%d  Hull dim=%d",
        len(common_symbols),
        next(iter(global_emb.values())).shape[0],
        next(iter(hull_emb.values())).shape[0],
    )

    global_emb_common = {s: global_emb[s] for s in common_symbols}
    hull_emb_common   = {s: hull_emb[s]   for s in common_symbols}

    embeddings_dict = {
        "MatterVial Global (all structures)": global_emb_common,
        "MatterVial Hull (stable only)":      hull_emb_common,
    }

    all_results: dict = {}

    # RQ1: Linear probing
    logger.info("=" * 60)
    all_results["rq1"] = rq1_linear_probing(embeddings_dict, element_info,
                                            args.figures_dir, prefix=PREFIX)

    # RQ2: k-NN Jaccard
    logger.info("=" * 60)
    all_results["rq2"] = rq2_knn_jaccard(embeddings_dict, element_info,
                                         args.figures_dir, prefix=PREFIX)

    # RQ3: UMAP Trustworthiness (optional – can be slow)
    logger.info("=" * 60)
    if not args.skip_rq3:
        all_results["rq3"] = rq3_trustworthiness(embeddings_dict, args.figures_dir,
                                                 prefix=PREFIX)
    else:
        logger.info("[RQ3] Skipped (--skip-rq3)")
        all_results["rq3"] = {}

    # RQ4: Chemical analogy
    logger.info("=" * 60)
    all_results["rq4"] = rq4_analogy(embeddings_dict, args.figures_dir, prefix=PREFIX)

    # Summary radar
    plot_summary_radar(all_results, args.figures_dir, prefix=PREFIX)

    # ── Save JSON ──────────────────────────────────────────────────────────────
    def _json_safe(obj):
        if isinstance(obj, (np.floating, np.integer)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, dict):
            return {k: _json_safe(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_json_safe(v) for v in obj]
        return obj

    out_json = args.figures_dir / "phase2_representational_quality.json"
    with open(out_json, "w") as f:
        json.dump(_json_safe(all_results), f, indent=2)
    logger.info("All results saved to %s", out_json)

    # ── Compact summary ────────────────────────────────────────────────────────
    logger.info("=" * 60)
    logger.info("SUMMARY – Global vs Hull embedding representational quality")
    logger.info("=" * 60)
    for emb_name in embeddings_dict:
        lp_metal  = all_results["rq1"].get(emb_name, {}).get("Metal/Non-metal",  float("nan"))
        lp_period = all_results["rq1"].get(emb_name, {}).get("Period",            float("nan"))
        lp_trans  = all_results["rq1"].get(emb_name, {}).get("Transition metal",  float("nan"))
        jaccard   = all_results["rq2"].get(emb_name, {}).get("Electronegativity", float("nan"))
        analogy   = all_results["rq4"].get(emb_name, {}).get("top1_accuracy",     float("nan"))
        logger.info(
            "  %-40s  LP(metal)=%.2f  LP(period)=%.2f  LP(trans)=%.2f"
            "  Jaccard(eneg)=%.3f  Analogy@1=%.2f",
            emb_name, lp_metal, lp_period, lp_trans, jaccard, analogy,
        )


if __name__ == "__main__":
    main()
