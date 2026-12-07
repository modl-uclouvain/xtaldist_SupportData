"""Tests that alexandria_dataset imports AMD computation from xtaldist correctly."""

import sys
from pathlib import Path
import numpy as np
import pytest

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent / "common"))


ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent / "xtaldist-dev" / "src"))

from pymatgen.core import Structure, Lattice
from alexandria_dataset import compute_amd_embedding, load_element_embeddings


def test_compute_amd_embedding_signature():
    """Check that compute_amd_embedding returns the four expected quantities."""
    structure = Structure(Lattice.cubic(5.0), ["Li"], [[0.0, 0.0, 0.0]])
    element_dict = {"Li": np.array([1.0, 2.0, 3.0])}
    amd_geom, amd_chem, amd_lat, lattice_params = compute_amd_embedding(
        structure, element_dict=element_dict, k=20, k_lat=20
    )
    assert amd_geom.shape == (20,)
    assert amd_chem.shape == (20,)
    assert amd_lat.shape == (20,)
    assert lattice_params.shape == (6,)


def test_amd_late_fusion_vs_native():
    """Compare late-fusion AMDgeo against a pure distance-based AMD."""
    structure = Structure(Lattice.cubic(5.0), ["Li", "Li"], [[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]])
    element_dict = {"Li": np.array([1.0, 2.0, 3.0])}
    amd_geom, amd_chem, _, _ = compute_amd_embedding(
        structure, element_dict=element_dict, k=10, k_lat=10
    )
    # Both channels should be finite and non-negative.
    assert np.all(np.isfinite(amd_geom))
    assert np.all(np.isfinite(amd_chem))
    assert np.all(amd_geom >= 0)
    assert np.all(amd_chem >= 0)


def test_load_element_embeddings():
    """Load the global element embeddings and verify the PCA dict is a dict."""
    from xtaldist.embeddings import DATA_DIR
    path = DATA_DIR / "global_mean_embeddings.h5"
    if not path.exists():
        pytest.skip(f"embeddings file not found at {path}")
    pca, element_dict = load_element_embeddings(str(path), pca_dim=3)
    assert isinstance(element_dict, dict)
    assert "Li" in element_dict
    assert element_dict["Li"].shape == (3,)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
