#!/usr/bin/env python3
"""Compute the paper-tested Rext representation and compare two structures.

Rext (R^ext) is the extended representation from paper_v3 (Section
"Extended representation").  This script uses ``structure_to_rext``, which
bakes in the exact configuration validated by the paper:

    k           = 40
    AMD_chem    = MatterVial PCA-15
    composition = MatterVial NMF-30
    Gaussian    = modified Pettifor scale (1-D), 5-sigma
    descriptor  = global_mean

Usage
-----
    # Compare two CIFs (shape-only and composition-aware distances)
    python compute_rext.py --cif1 tests/cifs/SrTiO3/mp-4651.cif \
                           --cif2 tests/cifs/PbTiO3/mp-19845.cif

    # Inspect a single structure's blocks
    python compute_rext.py --cif1 tests/cifs/SrTiO3/mp-4651.cif

    # Use the paper's single-sigma Gaussian config
    python compute_rext.py --cif1 ... --cif2 ... --sigmas 1.0

Run from the XTALDIST root so the package resolves, or set PYTHONPATH:
    export PYTHONPATH="$(pwd)/src:${PYTHONPATH}"
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

# Make ``xtaldist`` importable when run from the repo root.
_HERE = Path(__file__).resolve().parent
_SRC = _HERE.parent / "src"
if _SRC.exists() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from xtaldist import structure_to_rext  # noqa: E402


def load_structure(cif_path: str):
    from pymatgen.core import Structure
    return Structure.from_file(cif_path)


def block_dict(rep) -> dict[str, np.ndarray]:
    """Return the Rext blocks as a name -> 1-D array dict."""
    return {
        "lc_geo": np.atleast_1d(rep.lc_geo).astype(float),
        "geo_shape": np.asarray(rep.geo_shape, float),
        "chem": np.asarray(rep.chem_embedding_dists, float),
        "lc_lat": np.atleast_1d(rep.lc_lat).astype(float),
        "lat_shape": np.asarray(rep.lat_shape, float),
        "composition": np.asarray(rep.composition_descriptor, float),
        "gaussian": np.asarray(rep.gaussian_descriptors, float),
    }


def rext_distance(
    rep_a,
    rep_b,
    *,
    shape_only: bool = False,
    include_gaussian: bool = True,
    norm: str = "l2",
) -> float:
    """Block-weighted distance between two Rext representations.

    Each block is normalised to unit norm before weighting, so blocks of
    different scales (lengths, shape vectors, composition) contribute
    comparably.  The paper uses per-block L∞/L2 norms depending on the
    experiment; this helper gives a configurable, sensible default.

    Parameters
    ----------
    shape_only : bool
        If True, use only the geometric + lattice blocks (chemistry-blind),
        matching the "shape-only" arm of E15.
    include_gaussian : bool
        If True (and not shape_only), include the Gaussian antistructure block.
    norm : {"l2", "linf"}
        Norm used per block.
    """
    a = block_dict(rep_a)
    b = block_dict(rep_b)

    if shape_only:
        block_names = ["lc_geo", "geo_shape", "lc_lat", "lat_shape"]
    else:
        block_names = [
            "lc_geo", "geo_shape", "chem", "lc_lat", "lat_shape",
            "composition",
        ]
        if include_gaussian and a["gaussian"].size > 0:
            block_names.append("gaussian")

    total = 0.0
    for name in block_names:
        va = a[name]
        vb = b[name]
        if va.shape != vb.shape:
            raise ValueError(
                f"block '{name}' shape mismatch: {va.shape} vs {vb.shape}")
        diff = va - vb
        if norm == "linf":
            d = float(np.max(np.abs(diff))) if diff.size else 0.0
        else:  # l2
            d = float(np.linalg.norm(diff))
        # normalise by the block's own scale (mean abs value) so blocks are
        # comparable; fall back to 1.0 for zero blocks
        scale = float(np.mean(np.abs(va))) if va.size else 0.0
        scale = scale if scale > 1e-12 else 1.0
        total += (d / scale) ** 2
    return float(np.sqrt(total))


def print_blocks(name: str, rep):
    blocks = block_dict(rep)
    print(f"\n=== {name} ===")
    print(f"  formula        : {rep.species}")
    print(f"  vector length  : {rep.vector().shape[0]}")
    for bname, arr in blocks.items():
        if arr.size == 0:
            print(f"  {bname:<14s}: <empty>")
        else:
            print(f"  {bname:<14s}: shape={arr.shape}  "
                  f"min={arr.min():.4g}  max={arr.max():.4g}  "
                  f"mean={arr.mean():.4g}")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cif1", required=True, help="first CIF file")
    p.add_argument("--cif2", default=None, help="second CIF file (optional)")
    p.add_argument("--k", type=int, default=50, help="neighbours, also the lattice-block size (paper: 50)")
    p.add_argument("--sigmas", type=float, nargs="*", default=None,
                   help="Gaussian widths; default = paper 5-sigma [0.25,0.5,1,2,4]")
    p.add_argument("--no-gaussian", action="store_true",
                   help="omit the Gaussian antistructure block")
    p.add_argument("--chem-sort", choices=["off", "unrestricted", "fixed_cell"],
                   default="off", help="AMD_chem ordering (paper default 'off')")
    args = p.parse_args()

    s1 = load_structure(args.cif1)
    rep1 = structure_to_rext(
        s1, k=args.k, sigmas=args.sigmas,
        with_gaussian=not args.no_gaussian,
        chem_sort_mode=args.chem_sort,
    )
    print_blocks("Structure 1", rep1)

    if args.cif2 is not None:
        s2 = load_structure(args.cif2)
        rep2 = structure_to_rext(
            s2, k=args.k, sigmas=args.sigmas,
            with_gaussian=not args.no_gaussian,
            chem_sort_mode=args.chem_sort,
        )
        print_blocks("Structure 2", rep2)

        d_shape = rext_distance(rep1, rep2, shape_only=True)
        d_comp = rext_distance(rep1, rep2, shape_only=False,
                               include_gaussian=not args.no_gaussian)
        print("\n=== Distances ===")
        print(f"  shape-only (geometry + lattice) : {d_shape:.6f}")
        print(f"  composition-aware (all blocks)   : {d_comp:.6f}")
    else:
        print("\n(pass --cif2 to compute a distance between two structures)")

    print("\nDone. Rext computed with the paper-tested configuration:")
    print("  AMD_chem = MatterVial PCA-15, composition = MatterVial NMF-30,")
    print("  Gaussian = Pettifor (1-D), k = {}, descriptor = global_mean".format(args.k))


if __name__ == "__main__":
    main()
