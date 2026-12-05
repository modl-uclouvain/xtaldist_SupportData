#!/usr/bin/env python3
"""
Phase A driver: build and lock the stratified 10K JARVIS subsample used as
the E6 benchmark arena (paper Sec 4.2, Task 1/2).

Usage:
    python build_subsample.py \
        --jarvis-structures data/jarvis_dft_3d_with_structures.csv \
        --jarvis-features data/jarvis_dft_3d_mattervial_features.csv \
        --output-dir results/subsample_10k \
        --n 10000

Writes:
    results/subsample_10k/locked_subset_jids.json  (the lock -- reused on every rerun)
    results/subsample_10k/ks_validation.csv        (per-property KS statistic + p-value)
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

_HERE = Path(__file__).parent
sys.path.insert(0, str(_HERE))

from jarvis_evaluation import load_jarvis_data, JARVIS_PROPERTIES
from jarvis_utils.sampling import build_and_lock_subsample

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Build the locked E6 10K stratified subsample")
    parser.add_argument("--jarvis-structures", type=Path, required=True)
    parser.add_argument("--jarvis-features", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=_HERE / "results" / "subsample_10k")
    parser.add_argument("--n", type=int, default=10000)
    parser.add_argument("--n-bins", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-per-bin", type=int, default=1,
                         help="Minimum guaranteed rows per occupied (property, bin) pair "
                              "(see jarvis_utils.sampling.stratified_sample docstring). Larger "
                              "values give stronger rare-value coverage guarantees at the cost "
                              "of a bigger KS deviation from the full distribution, especially "
                              "for low-support/skewed/near-discrete properties.")
    parser.add_argument("--full-inclusion-threshold", type=int, default=None,
                         help="Any property whose total valid-row count in the full dataset is "
                              "<= this threshold gets ALL its valid rows included unconditionally "
                              "in the arena, maximizing statistical power for low-support "
                              "properties. Defaults to --n.")
    args = parser.parse_args()

    logger.info("Loading full JARVIS dataset (this reads the full 76K structures once)...")
    df, structures = load_jarvis_data(args.jarvis_structures, args.jarvis_features, test_mode=False)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    subset = build_and_lock_subsample(
        df, JARVIS_PROPERTIES, args.output_dir,
        n=args.n, n_bins=args.n_bins, seed=args.seed, min_per_bin=args.min_per_bin,
        full_inclusion_threshold=args.full_inclusion_threshold,
    )
    logger.info(f"Locked subsample: {len(subset)} structures written under {args.output_dir}")


if __name__ == "__main__":
    main()
