#!/usr/bin/env python3
"""Verify cache integrity: wyckoff_hist, occupation, and assignment_matrix consistency."""

import sys
from pathlib import Path

import h5py
import numpy as np

from wyckoff_database_real import get_real_wyckoff_database
from wyckoff_masks import IDX_TO_WYCKOFF


def verify_full_cache(cache_path, limit=None):
    cache_path = Path(cache_path)
    if not cache_path.exists():
        raise FileNotFoundError(f"Cache not found: {cache_path}")
    print(f"\n{'='*70}")
    print(f"Full cache verification: {cache_path}")
    print(f"{'='*70}")
    db = get_real_wyckoff_database()

    with h5py.File(cache_path, "r") as f:
        counts = f["count"][:]
        sgs = f["sg"][:]
        hists = f["wyckoff_hist"][:]
        occs = f["occupation"][:]
        comps = f["composition_histogram"][:]
        assignments = f["assignment_matrix"][:]

        n = len(counts) if limit is None else min(len(counts), limit)

        # --- Check 1: wyckoff_hist integer-valued ---
        print(f"\n[1] Wyckoff histogram integer check ({n} samples)")
        integer_ok = np.allclose(hists[:n], np.rint(hists[:n]))
        print(f"    Integer-valued: {integer_ok}")

        # --- Check 2: sum(orbit × prim_mult) == count ---
        print(f"\n[2] Wyckoff count consistency: sum(orbit × prim_mult) == count")
        wyckoff_mismatches = 0
        for i in range(n):
            count = int(counts[i])
            sg = int(sgs[i])
            hist = np.rint(hists[i]).astype(np.int32)
            mask = db.get_mask(sg).numpy().astype(bool)
            mults = np.zeros(27, dtype=np.int32)
            for idx in np.flatnonzero(mask):
                letter = IDX_TO_WYCKOFF[int(idx)]
                mults[idx] = int(round(db.get_primitive_multiplicity(sg, letter)))
            predicted = int(np.dot(hist, mults))
            if predicted != count:
                if wyckoff_mismatches < 5:
                    print(f"    MISMATCH idx={i}: count={count}, sg={sg}, predicted={predicted}")
                wyckoff_mismatches += 1
        print(f"    Mismatches: {wyckoff_mismatches}/{n}")

        # --- Check 3: occupation == atoms / (orbit_count × multiplicity) ---
        # occupation = atoms_at_site / (orbit_count × multiplicity)
        # This is the fraction of occupied positions at each Wyckoff site.
        print(f"\n[3] Occupation check: occ == atoms / (orbit_count × multiplicity)")
        occ_prim_mismatches = 0
        occ_conv_mismatches = 0
        for i in range(n):
            sg = int(sgs[i])
            z = db.get_centering_factor(sg)
            mask = db.get_mask(sg).numpy().astype(bool)
            prim_mults = np.zeros(27, dtype=np.float64)
            for idx in np.flatnonzero(mask):
                letter = IDX_TO_WYCKOFF[int(idx)]
                prim_mults[idx] = db.get_primitive_multiplicity(sg, letter)
            conv_mults = prim_mults * z

            atoms_per_site = assignments[i].sum(axis=0)  # (27,)
            orbits = np.rint(hists[i]).astype(np.int32)

            for site in range(27):
                if hists[i][site] > 0:
                    atoms = atoms_per_site[site]
                    orbit = orbits[site]
                    # Primitive: occ == atoms / (orbit × prim_mult)
                    expected_prim = atoms / (orbit * prim_mults[site]) if prim_mults[site] > 0 else 0
                    # Conventional: occ == atoms / (orbit × conv_mult)
                    expected_conv = atoms / (orbit * conv_mults[site]) if conv_mults[site] > 0 else 0

                    if not np.isclose(occs[i][site], expected_prim, atol=1e-4):
                        if occ_prim_mismatches < 5:
                            print(f"    PRIM MISMATCH idx={i} sg={sg} site={site}: "
                                  f"occ={occs[i][site]:.4f} expected={expected_prim:.4f} "
                                  f"atoms={atoms:.0f} orbit={orbit} prim_mult={prim_mults[site]:.1f}")
                        occ_prim_mismatches += 1
                    if not np.isclose(occs[i][site], expected_conv, atol=1e-4):
                        if occ_conv_mismatches < 5:
                            print(f"    CONV MISMATCH idx={i} sg={sg} site={site}: "
                                  f"occ={occs[i][site]:.4f} expected={expected_conv:.4f} "
                                  f"atoms={atoms:.0f} orbit={orbit} conv_mult={conv_mults[site]:.1f}")
                        occ_conv_mismatches += 1

        total_sites = int(np.count_nonzero(hists[:n]))
        print(f"    Matches primitive formula: {total_sites - occ_prim_mismatches}/{total_sites} sites "
              f"({occ_prim_mismatches} mismatches)")
        print(f"    Matches conventional formula: {total_sites - occ_conv_mismatches}/{total_sites} sites "
              f"({occ_conv_mismatches} mismatches)")

        if occ_prim_mismatches == 0 and occ_conv_mismatches > 0:
            print(f"    → Occupation is in PRIMITIVE format (adjusted)")
        elif occ_conv_mismatches == 0 and occ_prim_mismatches > 0:
            print(f"    → Occupation is in CONVENTIONAL format (not adjusted)")
        elif occ_prim_mismatches > 0 and occ_conv_mismatches > 0:
            print(f"    → WARNING: Occupation matches NEITHER format!")
        else:
            print(f"    → Occupation matches both (only P-type SGs in sample?)")

        # --- Check 4: assignment_matrix marginals ---
        print(f"\n[4] Assignment matrix: row sums == composition, col sums == atoms per site")
        assign_row_mismatches = 0
        assign_col_mismatches = 0
        for i in range(n):
            row_sums = assignments[i].sum(axis=1)  # (89,) should == composition
            col_sums = assignments[i].sum(axis=0)  # (27,) should == atoms per site

            if not np.allclose(row_sums, comps[i], atol=1e-4):
                if assign_row_mismatches < 5:
                    print(f"    ROW MISMATCH idx={i}: row_sums != composition")
                assign_row_mismatches += 1

            # Col sums should match orbit_count × prim_mult
            sg = int(sgs[i])
            mask = db.get_mask(sg).numpy().astype(bool)
            mults = np.zeros(27, dtype=np.float64)
            for idx in np.flatnonzero(mask):
                letter = IDX_TO_WYCKOFF[int(idx)]
                mults[idx] = db.get_primitive_multiplicity(sg, letter)
            expected_col = np.rint(hists[i]).astype(np.int32) * mults
            if not np.allclose(col_sums, expected_col, atol=1e-4):
                if assign_col_mismatches < 5:
                    print(f"    COL MISMATCH idx={i}: col_sums != orbit×prim_mult")
                    nonzero = np.where(hists[i] > 0)[0]
                    for s in nonzero:
                        print(f"      site {s}: col_sum={col_sums[s]:.1f} "
                              f"expected={expected_col[s]:.1f} "
                              f"orbit={int(hists[i][s])} prim_mult={mults[s]:.1f}")
                assign_col_mismatches += 1

        print(f"    Row sum mismatches: {assign_row_mismatches}/{n}")
        print(f"    Col sum mismatches: {assign_col_mismatches}/{n}")

        # --- Summary ---
        print(f"\n{'='*70}")
        print("SUMMARY")
        print(f"{'='*70}")
        all_ok = (wyckoff_mismatches == 0 and integer_ok)
        print(f"  Wyckoff hist integer:    {'PASS' if integer_ok else 'FAIL'}")
        print(f"  Wyckoff count match:     {'PASS' if wyckoff_mismatches == 0 else 'FAIL'} "
              f"({wyckoff_mismatches} mismatches)")
        if occ_prim_mismatches == 0 and occ_conv_mismatches > 0:
            print(f"  Occupation format:       PRIMITIVE (adjusted)")
        elif occ_conv_mismatches == 0 and occ_prim_mismatches > 0:
            print(f"  Occupation format:       CONVENTIONAL (not adjusted)")
        elif occ_prim_mismatches == 0 and occ_conv_mismatches == 0:
            print(f"  Occupation format:       AMBIGUOUS (all P-type?)")
        else:
            print(f"  Occupation format:       CORRUPTED (matches neither)")
            all_ok = False
        print(f"  Assignment row sums:     {'PASS' if assign_row_mismatches == 0 else 'FAIL'}")
        print(f"  Assignment col sums:     {'PASS' if assign_col_mismatches == 0 else 'FAIL'}")
        print(f"\n  Overall: {'PASS' if all_ok else 'FAIL'}")
        return all_ok


if __name__ == "__main__":
    cache = sys.argv[1] if len(sys.argv) > 1 else "cache/train_full_mattervial_pca_d40_k200_klat200_compmattervial_cache.h5"
    limit = int(sys.argv[2]) if len(sys.argv) > 2 else 10000
    verify_full_cache(cache, limit=limit)
