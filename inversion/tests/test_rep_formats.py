"""Test script to compare late-fusion and early-fusion R representations for SrTiO3 and BaTiO3."""

import sys
from pathlib import Path
import numpy as np
from pymatgen.core import Structure, Lattice
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

# Add XTALDIST src to path
XTALDIST_SRC = Path(__file__).parent.parent / "xtaldist-dev" / "src"
sys.path.insert(0, str(XTALDIST_SRC))

from xtaldist.representation import representation_vector, RepFormat


def make_standard_perovskite(A: str, a: float) -> Structure:
    """Create a cubic perovskite A Ti O3 and return its primitive standard structure."""
    s = Structure(
        Lattice.cubic(a),
        [A, "Ti", "O", "O", "O"],
        [[0, 0, 0], [0.5, 0.5, 0.5], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]],
    )
    return SpacegroupAnalyzer(s).get_primitive_standard_structure()


def print_rep(name: str, structure: Structure, k: int = 30):
    """Print both late-fusion and early-fusion representations."""
    print(f"\n{'='*80}")
    print(f"{name} (k={k})")
    print(f"{'='*80}")
    
    # Late-fusion spatial order (new default)
    R_late_so = representation_vector(structure, k=k, format=RepFormat.LATE_FUSION_SPATIAL_ORDER)
    print(f"\nLATE_FUSION_SPATIAL_ORDER (new default):")
    print(f"  Length: {len(R_late_so)}")
    print(f"  Expected: 2k + k_lat + 2 = {2*k + k + 2}")
    print(f"\n  R vector (full):")
    print(f"  {R_late_so}")

    # Late-fusion with chemical sorted by embedding distance
    R_late_cs = representation_vector(structure, k=k, format=RepFormat.LATE_FUSION_CHEM_SORTED)
    print(f"\nLATE_FUSION_CHEM_SORTED (chemical sorted by embedding distance):")
    print(f"  Length: {len(R_late_cs)}")
    print(f"  Expected: 2k + k_lat + 2 = {2*k + k + 2}")
    print(f"\n  R vector (full):")
    print(f"  {R_late_cs}")
    
    # Early-fusion (old)
    R_early = representation_vector(structure, k=k, format=RepFormat.EARLY_FUSION, 
                                      normalization="a0", w_chem=0.5)
    print(f"\nEARLY_FUSION (old, a0 normalization, w_chem=0.5):")
    print(f"  Length: {len(R_early)}")
    print(f"  Expected: k + k_lat + 2 = {k + k + 2}")
    print(f"\n  R vector (full):")
    print(f"  {R_early}")
    
    # Early-fusion with Lc normalization
    R_early_lc = representation_vector(structure, k=k, format=RepFormat.EARLY_FUSION,
                                       normalization="Lc", w_chem=0.5)
    print(f"\nEARLY_FUSION (old, Lc normalization, w_chem=0.5):")
    print(f"  Length: {len(R_early_lc)}")
    print(f"  Expected: k + k_lat + 2 = {k + k + 2}")
    print(f"\n  R vector (full):")
    print(f"  {R_early_lc}")
    
    # Component breakdown for late-fusion spatial order
    print(f"\nLATE_FUSION_SPATIAL_ORDER component breakdown:")
    print(f"  lc_geo: {R_late_so[0]:.6f}")
    print(f"  geo_shape (first 5): {R_late_so[1:6]}")
    print(f"  chem_embedding_dists (first 5): {R_late_so[k+1:k+6]}")
    print(f"  lc_lat: {R_late_so[2*k+1]:.6f}")
    print(f"  lat_shape (first 5): {R_late_so[2*k+2:2*k+7]}")

    # Component breakdown for late-fusion chem-sorted
    print(f"\nLATE_FUSION_CHEM_SORTED component breakdown:")
    print(f"  lc_geo: {R_late_cs[0]:.6f}")
    print(f"  geo_shape (first 5): {R_late_cs[1:6]}")
    print(f"  chem_embedding_dists (first 5): {R_late_cs[k+1:k+6]}")
    print(f"  lc_lat: {R_late_cs[2*k+1]:.6f}")
    print(f"  lat_shape (first 5): {R_late_cs[2*k+2:2*k+7]}")
    
    # Component breakdown for early-fusion
    print(f"\nEARLY_FUSION component breakdown (a0, w_chem=0.5):")
    print(f"  a0: {R_early[0]:.6f}")
    print(f"  crystal_shape (first 5): {R_early[1:6]}")
    print(f"  a0_lat: {R_early[k+1]:.6f}")
    print(f"  lattice_shape (first 5): {R_early[k+2:k+7]}")


if __name__ == "__main__":
    k = 30
    
    print("Testing new late-fusion vs early-fusion R representations")
    print("="*80)
    
    # SrTiO3
    srtio3 = make_standard_perovskite("Sr", 3.905)
    print_rep("SrTiO3", srtio3, k=k)
    
    # BaTiO3
    batio3 = make_standard_perovskite("Ba", 4.00)
    print_rep("BaTiO3", batio3, k=k)
    
    print(f"\n{'='*80}")
    print("Done!")
