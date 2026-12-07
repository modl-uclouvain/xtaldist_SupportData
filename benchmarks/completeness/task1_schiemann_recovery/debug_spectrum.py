#!/usr/bin/env python3
"""Deep diagnostic for InsufficientSpectrumError cases.

Prints the actual primitive cell, checks all cross-term pairs.
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np

_HERE = Path(__file__).resolve().parent
_SRC = _HERE.parent.parent.parent / "xtaldist-dev" / "src"
sys.path.insert(0, str(_SRC))
sys.path.insert(0, str(_HERE.parent.parent))

from xtaldist.lattice import (
    primitive_lattice, lattice_amd, _cross_terms, _in_spectrum,
)
from common.data_loading import load_metadata, load_selected_structures, row_to_structure

FAIL_IDS = ["alex<agm003380355>", "alex<agm003331028>"]


def main():
    meta = load_metadata()
    selected = meta[meta["material_id"].isin(FAIL_IDS)].copy()
    heavy = load_selected_structures(selected)

    for _, row in heavy.iterrows():
        mid = row["material_id"]
        cs = row["crystal_system"]
        sg = row["sg_number"]
        print(f"\n{'=' * 70}")
        print(f"--- {mid} (cs={cs}, sg={sg}) ---")

        struct = row_to_structure(row)
        cell = np.array(struct.lattice.matrix, dtype=float)
        frac = np.array(struct.frac_coords, dtype=float)
        species = [str(s) for s in struct.species]

        prim = primitive_lattice(cell, frac, species)
        print(f"  Primitive cell (rows = lattice vectors):")
        print(f"    {prim}")
        print(f"  Primitive cell params:")
        a = np.linalg.norm(prim[0])
        b = np.linalg.norm(prim[1])
        c = np.linalg.norm(prim[2])
        alpha = np.degrees(np.arccos(np.clip(np.dot(prim[1], prim[2]) / (b * c), -1, 1)))
        beta = np.degrees(np.arccos(np.clip(np.dot(prim[0], prim[2]) / (a * c), -1, 1)))
        gamma = np.degrees(np.arccos(np.clip(np.dot(prim[0], prim[1]) / (a * b), -1, 1)))
        print(f"    a={a:.6f} b={b:.6f} c={c:.6f}")
        print(f"    alpha={alpha:.4f} beta={beta:.4f} gamma={gamma:.4f}")

        # Gram matrix
        G = prim @ prim.T
        print(f"  Gram matrix:")
        print(f"    {G}")
        print(f"    diag: |a|^2={G[0,0]:.6f} |b|^2={G[1,1]:.6f} |c|^2={G[2,2]:.6f}")
        print(f"    off:  a·b={G[0,1]:.6f} a·c={G[0,2]:.6f} b·c={G[1,2]:.6f}")

        # Compute actual cross-terms
        for i, j, label in [(0,1,"a±b"), (0,2,"a±c"), (1,2,"b±c")]:
            si = G[i,i]
            sj = G[j,j]
            gij = G[i,j]
            apb = si + sj + 2*gij  # |vi+vj|^2
            amb = si + sj - 2*gij  # |vi-vj|^2
            print(f"  |{label}|^2 = {apb:.6f} (sum), {amb:.6f} (diff)")
            print(f"    g = {gij:.6f}")

        # AMD spectrum
        k = 800
        amd_lat = lattice_amd(prim, k=k)
        T = np.sort(amd_lat ** 2)
        s1 = T[0]
        tol = 3e-3 * T[0]

        print(f"\n  AMD spectrum (k={k}):")
        print(f"    s1 = {s1:.6f}")
        print(f"    T[:20] = {T[:20]}")

        # Check if actual cross-term squared lengths are in T
        for i, j, label in [(0,1,"a+b"), (0,2,"a+c"), (1,2,"b+c")]:
            si = G[i,i]
            sj = G[j,j]
            gij = G[i,j]
            apb = si + sj + 2*gij
            amb = si + sj - 2*gij
            in_apb = _in_spectrum(T, apb, tol)
            in_amb = _in_spectrum(T, amb, tol)
            # Find position in T
            pos_apb = np.searchsorted(T, apb)
            pos_amb = np.searchsorted(T, amb)
            print(f"  |{label}|^2={apb:.6f} in_T={in_apb} (pos~{pos_apb}), "
                  f"|{label[:1]}-{label[1:]}|^2={amb:.6f} in_T={in_amb} (pos~{pos_amb})")

        # Check ALL pairs of distinct smalls for cross_terms
        smalls = sorted({round(t, 8) for t in T[:200]})
        print(f"\n  Cross-terms for ALL pairs of first 10 distinct smalls:")
        for i, s2 in enumerate(smalls[:10]):
            for j, s3 in enumerate(smalls[:10]):
                if s3 < s2 - tol:
                    continue
                ct = _cross_terms(T, s2, s3, tol)
                if ct:
                    # Check if any resulting Gram is PD
                    n_pd = 0
                    for g in ct:
                        G_test = np.array([[s1, 0, 0], [0, s2, g], [0, g, s3]])
                        try:
                            np.linalg.cholesky(G_test)
                            n_pd += 1
                        except np.linalg.LinAlgError:
                            pass
                    print(f"    cross({s2:.4f}, {s3:.4f}) = {ct[:5]}{'...' if len(ct)>5 else ''} "
                          f"(PD: {n_pd})")

        # Key question: does the combinatorial search find (s2, s3) where
        # s2 = |b|^2 and s3 = |c|^2 from the actual primitive cell?
        print(f"\n  Actual diagonal values vs smalls:")
        for i, label in enumerate(["|a|^2", "|b|^2", "|c|^2"]):
            val = G[i, i]
            in_T = _in_spectrum(T, val, tol)
            pos = np.searchsorted(T, val)
            print(f"    {label} = {val:.6f}, in_T={in_T}, pos~{pos}")

        # Check cross_terms with actual diagonal values
        print(f"\n  Cross-terms with actual Gram diagonal values:")
        ct_ab = _cross_terms(T, G[0,0], G[1,1], tol)
        ct_ac = _cross_terms(T, G[0,0], G[2,2], tol)
        ct_bc = _cross_terms(T, G[1,1], G[2,2], tol)
        print(f"    cross(|a|^2, |b|^2) = {ct_ab[:5]}{'...' if len(ct_ab)>5 else ''}")
        print(f"    cross(|a|^2, |c|^2) = {ct_ac[:5]}{'...' if len(ct_ac)>5 else ''}")
        print(f"    cross(|b|^2, |c|^2) = {ct_bc[:5]}{'...' if len(ct_bc)>5 else ''}")

        # Check if actual g values are in the cross_terms
        if ct_ab:
            print(f"    actual a·b = {G[0,1]:.6f}, found: {any(abs(g - G[0,1]) < tol for g in ct_ab)}")
        if ct_ac:
            print(f"    actual a·c = {G[0,2]:.6f}, found: {any(abs(g - G[0,2]) < tol for g in ct_ac)}")
        if ct_bc:
            print(f"    actual b·c = {G[1,2]:.6f}, found: {any(abs(g - G[1,2]) < tol for g in ct_bc)}")


if __name__ == "__main__":
    main()
