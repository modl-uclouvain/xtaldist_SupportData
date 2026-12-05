#!/usr/bin/env python3
"""Verify that cached Wyckoff histograms are consistent with primitive-cell multiplicities and atom counts."""

import argparse
from pathlib import Path

import h5py
import numpy as np

from wyckoff_database_real import get_real_wyckoff_database
from wyckoff_masks import IDX_TO_WYCKOFF


def verify_cache(cache_path, limit=None):
    cache_path = Path(cache_path)
    if not cache_path.exists():
        raise FileNotFoundError(f"Cache not found: {cache_path}")
    print(f"\n{'='*60}")
    print(f"Verifying Wyckoff consistency: {cache_path}")
    print(f"{'='*60}")
    database = get_real_wyckoff_database()
    with h5py.File(cache_path, "r") as handle:
        counts = handle["count"][:]
        sgs = handle["sg"][:]
        histograms = handle["wyckoff_hist"][:]
        n = len(counts) if limit is None else min(len(counts), limit)
        integer_valued = np.allclose(histograms[:n], np.rint(histograms[:n]))
        print(f"\nInteger-valued check: {integer_valued}")
        if not integer_valued:
            print("  WARNING: Some Wyckoff histograms are not integer-valued")
        mismatches = 0
        integer_mismatches = 0
        checked = 0
        for i in range(n):
            count = int(counts[i])
            sg = int(sgs[i])
            hist = np.rint(histograms[i]).astype(np.int32)
            if not np.array_equal(hist, histograms[i]):
                integer_mismatches += 1
            mask = database.get_mask(sg).numpy().astype(bool)
            multiplicities = np.zeros(27, dtype=np.int32)
            for index in np.flatnonzero(mask):
                letter = IDX_TO_WYCKOFF[int(index)]
                mult = database.get_primitive_multiplicity(sg, letter)
                rounded = int(round(mult))
                if not np.isclose(mult, rounded, atol=1e-8, rtol=0.0):
                    print(f"  WARNING: Non-integer primitive multiplicity for SG {sg}, Wyckoff {letter}: {mult}")
                multiplicities[index] = rounded
            predicted_count = int(np.dot(hist, multiplicities))
            if predicted_count != count:
                if mismatches < 10:
                    print(f"  Mismatch at index {i}: count={count}, sg={sg}, predicted={predicted_count}")
                mismatches += 1
            checked += 1
        print(f"\nChecked {checked} samples")
        print(f"Integer-valued mismatches: {integer_mismatches}")
        print(f"Primitive-multiplicity count mismatches: {mismatches}")
        if mismatches == 0 and integer_mismatches == 0:
            print("All Wyckoff histograms are consistent with primitive-cell multiplicities.")
        else:
            print("WARNING: Some Wyckoff histograms are inconsistent with primitive-cell multiplicities.")
    return mismatches == 0 and integer_mismatches == 0


def main():
    parser = argparse.ArgumentParser(description="Verify Wyckoff histogram consistency")
    parser.add_argument("cache", type=Path, help="Path to cache file")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of samples to check")
    args = parser.parse_args()
    success = verify_cache(args.cache, args.limit)
    return 0 if success else 1


if __name__ == "__main__":
    exit(main())
