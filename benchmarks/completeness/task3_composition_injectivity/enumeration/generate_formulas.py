#!/usr/bin/env python3
"""
E5 Task 3a: Synthetic formula enumeration.

Generate synthetic composition count vectors for 2-6 element compounds
(binary through senary) with total atom count n <= 20.  Element vocabulary
is sampled from the real 100K composition sample.

Outputs a .npz file with count_vectors and formula_labels.

Usage:
    python generate_formulas.py [--n-max 20] [--seed 42]
           [--output-dir ../results/]
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from itertools import combinations_with_replacement
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent.parent.parent))

from common.data_loading import ELEMENT_LIST, ELEMENT_TO_IDX  # noqa: E402

logger = logging.getLogger("task3a")


def enumerate_formulas(
    n_elements: int,
    n_max: int,
    element_pool: list[str],
    n_samples: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, list[str]]:
    """Generate random composition count vectors.

    Parameters
    ----------
    n_elements : int
        Number of distinct elements (2=binary, 3=ternary, 4=quaternary).
    n_max : int
        Maximum total atom count.
    element_pool : list of str
        Available element symbols to sample from.
    n_samples : int
        Number of formulas to generate.
    rng : np.random.Generator

    Returns
    -------
    count_vectors : (n_samples, 89) array
    labels : list of str like "A2B3"
    """
    count_vectors = np.zeros((n_samples, len(ELEMENT_LIST)), dtype=np.float64)
    labels = []

    for i in range(n_samples):
        # Sample elements
        elems = list(rng.choice(element_pool, size=n_elements, replace=False))
        # Sample counts that sum to <= n_max, each >= 1
        # Use a stick-breaking approach
        remaining = rng.integers(n_elements, n_max + 1)
        counts = np.ones(n_elements, dtype=int)
        remaining -= n_elements
        while remaining > 0:
            j = rng.integers(0, n_elements)
            counts[j] += 1
            remaining -= 1

        for j, elem in enumerate(elems):
            count_vectors[i, ELEMENT_TO_IDX[elem]] = float(counts[j])

        # Build label
        parts = sorted(zip(elems, counts), key=lambda x: x[0])
        label = "".join(f"{e}{c}" for e, c in parts)
        labels.append(label)

    return count_vectors, labels


def main():
    parser = argparse.ArgumentParser(description="E5 Task 3a: synthetic formula enumeration")
    parser.add_argument("--n-max", type=int, default=20)
    parser.add_argument("--n-per-type", type=int, default=3000,
                        help="Formulas per element count (2-6), used if --per-type-list not given")
    parser.add_argument("--per-type-list", type=str, default=None,
                        help="Comma-separated per-type counts for binary,ternary,quaternary,pentanary,senary "
                             "(e.g. '10000,15000,20000,25000,30000')")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=str, default="../results")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(args.seed)

    # Element pool: use a diverse subset of common elements
    element_pool = [
        'H', 'Li', 'Be', 'B', 'C', 'N', 'O', 'F', 'Na', 'Mg', 'Al', 'Si',
        'P', 'S', 'Cl', 'K', 'Ca', 'Sc', 'Ti', 'V', 'Cr', 'Mn', 'Fe', 'Co',
        'Ni', 'Cu', 'Zn', 'Ga', 'Ge', 'As', 'Se', 'Br', 'Rb', 'Sr', 'Y',
        'Zr', 'Nb', 'Mo', 'Tc', 'Ru', 'Rh', 'Pd', 'Ag', 'Cd', 'In', 'Sn',
        'Sb', 'Te', 'I', 'Cs', 'Ba', 'La', 'Ce', 'Nd', 'Sm', 'Gd', 'Dy',
        'Er', 'Yb', 'Hf', 'Ta', 'W', 'Re', 'Os', 'Ir', 'Pt', 'Au', 'Hg',
        'Tl', 'Pb', 'Bi',
    ]

    all_vectors = []
    all_labels = []
    all_types = []

    type_names = {2: "binary", 3: "ternary", 4: "quaternary", 5: "pentanary", 6: "senary"}

    if args.per_type_list:
        per_type_counts = [int(x) for x in args.per_type_list.split(",")]
        if len(per_type_counts) != len(type_names):
            raise ValueError(f"--per-type-list must have {len(type_names)} values, got {len(per_type_counts)}")
    else:
        per_type_counts = [args.n_per_type] * len(type_names)

    for (n_elem, name), n_samples in zip(type_names.items(), per_type_counts):
        logger.info(f"Generating {n_samples} {name} formulas (n<={args.n_max}) ...")
        vecs, labels = enumerate_formulas(n_elem, args.n_max, element_pool, n_samples, rng)
        all_vectors.append(vecs)
        all_labels.extend(labels)
        all_types.extend([name] * n_samples)
        logger.info(f"  Done. Example: {labels[0]}")

    all_vectors = np.vstack(all_vectors)
    out_path = output_dir / "synthetic_formulas.npz"
    np.savez(out_path, count_vectors=all_vectors, labels=np.array(all_labels),
             formula_type=np.array(all_types))
    logger.info(f"Saved {len(all_vectors)} formulas to {out_path}")
    logger.info(f"  Breakdown: {', '.join(f'{n}={c}' for n, c in zip(type_names.values(), per_type_counts))}")


if __name__ == "__main__":
    main()
