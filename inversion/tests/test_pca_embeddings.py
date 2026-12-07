"""Test script for MatterVial PCA embeddings in XTALDIST."""

import sys
from pathlib import Path

# Add XTALDIST src to path
XTALDIST_SRC = Path(__file__).parent.parent / "xtaldist-dev" / "src"
sys.path.insert(0, str(XTALDIST_SRC))

import numpy as np
from pymatgen.core import Structure, Lattice
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

from xtaldist.embeddings import Embedding, load_pca_embeddings, load_embeddings
from xtaldist.representation import representation_vector, RepFormat


def make_standard_perovskite(A: str, a: float) -> Structure:
    s = Structure(
        Lattice.cubic(a),
        [A, "Ti", "O", "O", "O"],
        [[0, 0, 0], [0.5, 0.5, 0.5], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]],
    )
    return SpacegroupAnalyzer(s).get_primitive_standard_structure()


if __name__ == "__main__":
    print("Testing MatterVial PCA d=15 embeddings")
    print("=" * 80)

    # Test 1: load PCA embeddings directly
    element_dict = load_pca_embeddings(pca_dim=15)
    print(f"\nLoad test:")
    print(f"  Number of elements: {len(element_dict)}")
    print(f"  Embedding dimension: {len(element_dict['O'])}")
    print(f"  Sample (O): {element_dict['O'][:5]}")

    # Test 2: load with PCA object
    element_dict, pca = load_pca_embeddings(pca_dim=15, return_pca=True)
    print(f"\nPCA info:")
    print(f"  Explained variance ratio: {pca.explained_variance_ratio_.sum():.4f}")
    print(f"  Components shape: {pca.components_.shape}")

    # Test 3: representation_vector with PCA embeddings
    structure = make_standard_perovskite("Sr", 3.905)
    k = 30
    R = representation_vector(
        structure,
        k=k,
        embedding=Embedding.MATTERVIAL_PCA,
        pca_dim=15,
        format=RepFormat.LATE_FUSION_SPATIAL_ORDER,
    )
    print(f"\nR with MATTERVIAL_PCA d=15 (LATE_FUSION_SPATIAL_ORDER):")
    print(f"  Length: {len(R)}")
    print(f"  Expected: {2*k + k + 2}")
    print(f"  First 5: {R[:5]}")
    print(f"  chem_embedding_dists (first 5): {R[k+1:k+6]}")

    # Test 4: chem-sorted with PCA embeddings
    R_cs = representation_vector(
        structure,
        k=k,
        embedding=Embedding.MATTERVIAL_PCA,
        pca_dim=15,
        format=RepFormat.LATE_FUSION_CHEM_SORTED,
    )
    print(f"\nR with MATTERVIAL_PCA d=15 (LATE_FUSION_CHEM_SORTED):")
    print(f"  Length: {len(R_cs)}")
    print(f"  chem_embedding_dists (first 5): {R_cs[k+1:k+6]}")

    print("\n" + "=" * 80)
    print("Done!")
