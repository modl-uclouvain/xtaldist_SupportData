"""Tests for jax_refinement.py (JAX gradient-based refinement)."""

import sys
from pathlib import Path
import numpy as np
import pytest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))


def _jax_available():
    try:
        import jax
        import jax_utils
        return True
    except Exception:
        return False


def _make_simple_structure():
    from pymatgen.core import Structure, Lattice
    return Structure(Lattice.cubic(5.0), ["Li"], [[0.0, 0.0, 0.0]])


@pytest.mark.skipif(not _jax_available(), reason="JAX or local jax_utils module not available")
def test_build_target_rep():
    from jax_refinement import build_target_rep
    element_dict = {"Li": np.array([1.0, 2.0, 3.0])}
    target = build_target_rep(
        amd_geom=np.ones(10),
        amd_chem=np.ones(10),
        amd_lat=np.ones(10),
        element_dict=element_dict,
        k=10,
        k_lat=10,
    )
    assert target.ndim == 1
    assert target.shape[0] == 10 + 1 + 10 + 1  # a0 + crystal_shape + a0_lat + lattice_shape


@pytest.mark.skipif(not _jax_available(), reason="JAX or local jax_utils module not available")
def test_refine_motif_fixed_cell():
    from jax_refinement import refine_motif_fixed_cell, build_target_rep
    from alexandria_dataset import load_element_embeddings

    structure = _make_simple_structure()
    from xtaldist.embeddings import DATA_DIR
    path = DATA_DIR / "global_mean_embeddings.h5"
    if not path.exists():
        pytest.skip(f"embeddings file not found at {path}")
    _, element_dict = load_element_embeddings(str(path), pca_dim=3)

    amd_geom = np.ones(10)
    amd_chem = np.ones(10)
    amd_lat = np.ones(10)
    target_rep = build_target_rep(amd_geom, amd_chem, amd_lat, element_dict, k=10, k_lat=10)

    refined, residual, frac = refine_motif_fixed_cell(
        structure, target_rep, element_dict, k=10, k_lat=10, maxiter=100
    )
    assert refined is not None
    assert len(refined) == len(structure)
    assert frac.shape == (len(structure), 3)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
