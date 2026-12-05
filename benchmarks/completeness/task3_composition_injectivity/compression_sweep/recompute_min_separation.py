#!/usr/bin/env python3
"""
Recompute the (previously buggy) `min_separation` column in
task3c_compression_sweep.csv for the specific (embedding, method, dim,
formula_source) cells cited in the paper, using the fixed self-distance
mask in run_compression_sweep.compute_metrics.

This avoids a full re-run of the 164-row grid (which took ~7h) by only
recomputing the handful of cells actually referenced in paper_v2.tex /
supplementary_v2.tex.

Usage:
    python recompute_min_separation.py \
        --synthetic-path ../results/synthetic_formulas.npz \
        --real-path ../results/real_compositions.npz \
        --csv ../results/task3c_compression_sweep.csv
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from run_compression_sweep import (
    build_embedding_matrix,
    compute_composition_descriptors,
    compute_metrics,
    load_for_grid,
)

logger = logging.getLogger("recompute_min_sep")

# Cells actually cited in the paper (main text + supplementary).
CELLS = [
    (emb, method, dim)
    for emb in ["substitution", "mattervial"]
    for method in ["pca", "jl", "jl_sparse", "nmf"]
    for dim in [15, 25, 50]
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--synthetic-path", type=str, default="../results/synthetic_formulas.npz")
    parser.add_argument("--real-path", type=str, default="../results/real_compositions.npz")
    parser.add_argument("--csv", type=str, default="../results/task3c_compression_sweep.csv")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    csv_path = Path(args.csv)
    df = pd.read_csv(csv_path)

    syn_data = np.load(args.synthetic_path, allow_pickle=True)
    syn_counts = syn_data["count_vectors"]
    real_data = np.load(args.real_path, allow_pickle=True)
    real_counts = real_data["count_vectors"]
    if len(real_counts) > 10000:
        idx = np.random.default_rng(42).choice(len(real_counts), 10000, replace=False)
        real_counts = real_counts[idx]
    formula_data = {"synthetic": syn_counts, "real": real_counts}

    for emb, method, dim in CELLS:
        emb_dict, dim_label = load_for_grid(emb, method, dim)
        emb_matrix = build_embedding_matrix(emb_dict)

        for source, counts in formula_data.items():
            mask = (
                (df["embedding"] == emb)
                & (df["method"] == method)
                & (pd.to_numeric(df["dim"], errors="coerce") == float(dim))
                & (df["formula_source"] == source)
            )
            if not mask.any():
                logger.warning(f"  No row for {emb}/{method}/{dim}/{source}, skipping")
                continue

            descriptors = compute_composition_descriptors(counts, emb_matrix)
            # We only need min_separation; true/recovered counts are irrelevant
            # to it, so pass counts as a dummy pair with zero error.
            metrics = compute_metrics(counts, counts, descriptors)
            df.loc[mask, "min_separation"] = metrics["min_separation"]
            logger.info(
                f"  {emb}/{method}{dim}/{source}: min_separation={metrics['min_separation']:.6g}"
            )

    df.to_csv(csv_path, index=False)
    logger.info(f"Updated {csv_path}")


if __name__ == "__main__":
    main()
