#!/usr/bin/env python3
"""
E5 Task 3b: Real-100K composition extraction.

Load atomic_numbers for a random 100K sample of alex-mp-20 structures
and compute 89-D composition count vectors.  Also extract the element
vocabulary for use by the synthetic enumeration.

Outputs:
  - real_compositions.npz: count_vectors, material_ids, n_atoms_per_formula
  - element_vocab.json: list of elements present in the sample

Usage:
    python extract_compositions.py [--n-samples 100000] [--seed 42]
           [--output-dir ../results/]
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent.parent.parent))

from common.data_loading import load_composition_sample, ELEMENT_LIST  # noqa: E402

logger = logging.getLogger("task3b")


def main():
    parser = argparse.ArgumentParser(description="E5 Task 3b: real 100K composition extraction")
    parser.add_argument("--n-samples", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=str, default="../results")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    logger.info(f"Loading {args.n_samples} composition samples ...")
    count_vectors, material_ids = load_composition_sample(
        n_samples=args.n_samples, seed=args.seed
    )
    t1 = time.time()
    logger.info(f"Loaded {len(count_vectors)} compositions in {t1-t0:.1f}s")

    # Extract element vocabulary (elements present in at least one structure)
    col_sums = count_vectors.sum(axis=0)
    present_idx = np.where(col_sums > 0)[0]
    element_vocab = [ELEMENT_LIST[i] for i in present_idx]
    logger.info(f"Element vocabulary: {len(element_vocab)} elements")

    # Compute n_atoms per formula
    n_atoms = count_vectors.sum(axis=1)
    logger.info(f"n_atoms stats: min={n_atoms.min():.0f} max={n_atoms.max():.0f} mean={n_atoms.mean():.1f}")

    # Save
    out_path = output_dir / "real_compositions.npz"
    np.savez(out_path,
             count_vectors=count_vectors,
             material_ids=np.array(material_ids),
             n_atoms=n_atoms)
    logger.info(f"Saved to {out_path}")

    vocab_path = output_dir / "element_vocab.json"
    with open(vocab_path, "w") as f:
        json.dump(element_vocab, f, indent=2)
    logger.info(f"Saved element vocab to {vocab_path}")


if __name__ == "__main__":
    main()
