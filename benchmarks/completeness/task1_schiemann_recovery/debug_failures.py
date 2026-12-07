#!/usr/bin/env python3
"""Debug the 5 failing structures from task1 with different recovery settings.

Usage:
    python debug_failures.py
"""
from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
_SRC = _HERE.parent.parent.parent / "xtaldist-dev" / "src"
sys.path.insert(0, str(_SRC))
sys.path.insert(0, str(_HERE.parent.parent))

from xtaldist.lattice import (
    primitive_lattice, lattice_amd, recover_lattice,
    InsufficientSpectrumError, _lat_lengths, _cross_terms,
)

from common.data_loading import load_metadata, load_selected_structures, row_to_structure

warnings.filterwarnings("ignore")

# The 4 failing material IDs from the last run (job 14937636)
FAIL_IDS = [
    "alex<agm003651364>",
    "alex<agm003645794>",
    "alex<agm001937844>",
    "alex<agm002046146>",
]


def niggli_reduce(cell):
    from pymatgen.core import Lattice
    return np.array(Lattice(cell).get_niggli_reduced_lattice().matrix)


def cell_to_params(cell):
    a = np.linalg.norm(cell[0])
    b = np.linalg.norm(cell[1])
    c = np.linalg.norm(cell[2])
    alpha = np.degrees(np.arccos(np.clip(np.dot(cell[1], cell[2]) / (b * c), -1, 1)))
    beta = np.degrees(np.arccos(np.clip(np.dot(cell[0], cell[2]) / (a * c), -1, 1)))
    gamma = np.degrees(np.arccos(np.clip(np.dot(cell[0], cell[1]) / (a * b), -1, 1)))
    return np.array([a, b, c, alpha, beta, gamma])


def load_failed_structures():
    """Load the failed structures from the parquet data."""
    meta = load_metadata()
    # Filter to the failing IDs
    selected = meta[meta["material_id"].isin(FAIL_IDS)].copy()
    if len(selected) != len(FAIL_IDS):
        found = set(selected["material_id"])
        missing = set(FAIL_IDS) - found
        print(f"WARNING: Could not find: {missing}")
    heavy = load_selected_structures(selected)
    return {row["material_id"]: row for _, row in heavy.iterrows()}


def try_recovery(row, k_seed, k_loss, n_random, n_shell, timeout, max_comb_seeds=200, label=""):
    """Try recovering a single structure with given settings."""
    mid = row["material_id"]
    struct = row_to_structure(row)
    cell = np.array(struct.lattice.matrix, dtype=float)
    frac = np.array(struct.frac_coords, dtype=float)
    species = [str(s) for s in struct.species]

    true_prim = primitive_lattice(cell, frac, species)
    amd_lat = lattice_amd(true_prim, k=k_seed)

    t0 = time.time()
    try:
        rec_cell, residual = recover_lattice(
            amd_lat, n_shell=n_shell, n_random=n_random, seed=0,
            time_budget=timeout, k_loss=k_loss, max_comb_seeds=max_comb_seeds,
        )
    except InsufficientSpectrumError as e:
        print(f"  [{label}] {mid}: InsufficientSpectrumError - {e}")
        return None
    elapsed = time.time() - t0

    true_niggli = niggli_reduce(true_prim)
    rec_niggli = niggli_reduce(rec_cell)
    true_p = cell_to_params(true_niggli)
    rec_p = cell_to_params(rec_niggli)

    # Compute full-k residual too
    rec_amd_full = lattice_amd(rec_cell, k=k_seed)
    full_residual = float(np.linalg.norm(rec_amd_full - amd_lat))

    print(f"  [{label}] {mid}: residual={residual:.2e} full_residual={full_residual:.2e} "
          f"time={elapsed:.1f}s")
    print(f"    true  a,b,c={true_p[:3]}  angles={true_p[3:]}")
    print(f"    rec   a,b,c={rec_p[:3]}  angles={rec_p[3:]}")

    return {"residual": residual, "full_residual": full_residual,
            "time": elapsed, "rec_cell": rec_cell, "true_p": true_p, "rec_p": rec_p}


def diagnose_spectrum(row, k_seed=400):
    """Print diagnostic info about the AMD spectrum for a structure."""
    mid = row["material_id"]
    struct = row_to_structure(row)
    cell = np.array(struct.lattice.matrix, dtype=float)
    frac = np.array(struct.frac_coords, dtype=float)
    species = [str(s) for s in struct.species]

    true_prim = primitive_lattice(cell, frac, species)
    amd_lat = lattice_amd(true_prim, k=k_seed)
    T = np.sort(amd_lat ** 2)
    s1 = T[0]

    # Count distinct squared lengths in various windows
    for w in [10, 30, 50, 100, 200, 400]:
        distinct = len(sorted({round(t, 8) for t in T[:w]}))
        print(f"    window={w:3d}: {distinct} distinct squared lengths")

    # Check cross-term availability
    tol = 3e-3 * T[0]
    smalls = sorted({round(t, 8) for t in T[:200]})
    print(f"    s1={s1:.6f}, smalls[:5]={smalls[:5]}")

    # Check if |a+b|^2 and |a-b|^2 are in spectrum (should be 2*s1 for a=b case)
    for s2 in smalls[:5]:
        ct = _cross_terms(T, s1, s2, tol)
        if ct:
            print(f"    cross_terms(s1, {s2:.4f}) = {ct[:5]}")
        else:
            print(f"    cross_terms(s1, {s2:.4f}) = EMPTY")

    # Check cross-terms between all pairs of first few distinct
    for i, s2 in enumerate(smalls[:3]):
        for j, s3 in enumerate(smalls[:3]):
            if s3 < s2 - tol:
                continue
            ct12 = _cross_terms(T, s1, s2, tol)
            ct13 = _cross_terms(T, s1, s3, tol)
            ct23 = _cross_terms(T, s2, s3, tol)
            n_valid = 0
            for g12 in ct12:
                for g13 in ct13:
                    for g23 in ct23:
                        G = np.array([[s1, g12, g13], [g12, s2, g23], [g13, g23, s3]])
                        try:
                            np.linalg.cholesky(G)
                            n_valid += 1
                        except np.linalg.LinAlgError:
                            pass
            if n_valid > 0:
                print(f"    Gram(s2={s2:.4f}, s3={s3:.4f}): {n_valid} valid Cholesky seeds")


def main():
    print("=" * 70)
    print("Loading failed structures ...")
    structures = load_failed_structures()

    for mid in FAIL_IDS:
        if mid not in structures:
            print(f"\n--- {mid}: NOT FOUND ---")
            continue
        row = structures[mid]
        cs = row["crystal_system"]
        sg = row["sg_number"]
        print(f"\n{'=' * 70}")
        print(f"--- {mid} (cs={cs}, sg={sg}) ---")

        # Spectrum diagnosis
        print(f"  Spectrum diagnosis (k=400):")
        diagnose_spectrum(row, k_seed=400)

        # Baseline (current settings)
        print(f"  Recovery attempts:")
        try_recovery(row, k_seed=400, k_loss=50, n_random=40, n_shell=4,
                     timeout=15, label="baseline")

        # Retry settings (what the fallback uses)
        try_recovery(row, k_seed=400, k_loss=50, n_random=200, n_shell=4,
                     timeout=30, max_comb_seeds=1000, label="retry")


if __name__ == "__main__":
    main()
