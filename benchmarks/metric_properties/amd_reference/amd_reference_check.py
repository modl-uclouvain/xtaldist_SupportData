"""Cross-check xtaldist's geometric AMD against the reference ``average-minimum-distance`` package.

Two checks, written to stdout (redirect to a file in results/):

1. reference: at chemical weight 0, ``xtaldist.amd.compute_amd`` must equal ``amd.AMD`` (Widdowson et al.,
   MATCH 2022). Structures: the CIFs under --cifs (default: xtaldist's tests/cifs) and three random
   low-symmetry cells; k = 20 and 100.
2. skewed: the same lattice written in skewed bases (unimodular integer matrices, entries up to 4) must give
   the same AMD. 20 random lattices x 3 bases x k = 20, 100 = 120 cases, one point per cell, compared
   with the AMD of the original basis. amd 1.6.1 (PyPI) fails many of these; the search in 2.0.0a1 does not
   (https://github.com/dwiddo/average-minimum-distance/issues/3). xtaldist is checked on the same cases.

Usage: python amd_reference_check.py --cifs <xtaldist>/tests/cifs > results/amd_reference_check_amd<version>.txt
"""
import argparse
import glob

import amd
import numpy as np
from pymatgen.core import Lattice, Structure

from xtaldist.amd import compute_amd
from xtaldist.augmented import build_augmented


def xtaldist_amd(s, k):
    aug = build_augmented(s.cart_coords, np.zeros((len(s), 1)), 0.0)
    return compute_amd(s, aug, k=k, w_chem=0.0)


def reference_amd(s, k):
    ps = amd.PeriodicSet(motif=s.cart_coords, cell=s.lattice.matrix,
                         types=np.array([sp.Z for sp in s.species]))
    return amd.AMD(ps, k)


def check_reference(cif_dir):
    cases = {f.split("/")[-1]: Structure.from_file(f)
             for f in sorted(glob.glob(cif_dir + "/**/*.cif", recursive=True))}
    rng = np.random.default_rng(0)
    for i in range(3):
        lat = Lattice.from_parameters(*rng.uniform(3, 7, 3), *rng.uniform(70, 110, 3))
        cases[f"random_{i}"] = Structure(lat, ["Si"] * 5, rng.random((5, 3)))
    worst = 0.0
    print("# 1. reference: xtaldist compute_amd (w_chem = 0) vs amd.AMD")
    for name, s in cases.items():
        for k in (20, 100):
            a, b = xtaldist_amd(s, k), reference_amd(s, k)
            d = np.max(np.abs(a - b)); worst = max(worst, d)
            print(f"{name:20s} n={len(s):3d} k={k:3d} max|diff|={d:.2e} rel={np.max(np.abs(a - b) / b):.2e}")
    print(f"structures {len(cases)}, cases {2 * len(cases)}, largest |diff| {worst:.2e}\n")


def check_skewed():
    rng = np.random.default_rng(1)

    def unimodular():
        while True:
            U = rng.integers(-4, 5, (3, 3))
            if round(abs(np.linalg.det(U))) == 1:
                return U

    n = bad_amd = bad_xd = 0
    worst = 0.0
    for _ in range(20):
        lat = Lattice.from_parameters(*rng.uniform(3, 7, 3), *rng.uniform(70, 110, 3)).matrix
        for _ in range(3):
            sk = unimodular() @ lat
            for k in (20, 100):
                ref = amd.AMD(amd.PeriodicSet(np.zeros((1, 3)), lat), k)
                a = amd.AMD(amd.PeriodicSet(np.zeros((1, 3)), sk), k)
                s = Structure(Lattice(sk), ["Si"], [[0, 0, 0]])
                x = xtaldist_amd(s, k)
                e = np.max(np.abs(a / ref - 1)); worst = max(worst, e)
                n += 1; bad_amd += e > 1e-9; bad_xd += np.max(np.abs(x / ref - 1)) > 1e-9
    print("# 2. skewed bases: AMD of a skewed basis vs the original basis (one point per cell)")
    print(f"amd {amd.__version__}: wrong {bad_amd}/{n}, largest relative error {worst:.2f}")
    print(f"xtaldist: wrong {bad_xd}/{n}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cifs", required=True, help="folder of CIFs (xtaldist's tests/cifs)")
    args = ap.parse_args()
    print(f"amd {amd.__version__}\n")
    check_reference(args.cifs)
    check_skewed()
