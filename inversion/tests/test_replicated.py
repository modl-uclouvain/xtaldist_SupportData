"""Tests for the local replicated modules (lattice.py, _io.py, _jax.py)."""

import sys
from pathlib import Path
import numpy as np
import pytest

ROOT = Path(__file__).parent.parent
XTALDIST_ROOT = ROOT.parent / "xtaldist-dev" / "src"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(XTALDIST_ROOT))

from pymatgen.core import Structure, Lattice


def test_lattice_amd_shape():
    from xtaldist.lattice import lattice_amd
    cell = np.array([[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]])
    amd = lattice_amd(cell, k=40)
    assert amd.shape == (40,)
    assert amd[0] == pytest.approx(5.0, rel=0.01)


def test_recover_lattice_cubic():
    from xtaldist.lattice import recover_lattice, lattice_amd
    cell = np.array([[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]])
    amd = lattice_amd(cell, k=40)
    recovered, residual = recover_lattice(amd)
    assert recovered.shape == (3, 3)
    assert residual < 0.5


def test_site_embedding_disordered():
    from io_utils import site_embedding
    try:
        from pymatgen.core import Site
    except ImportError:
        pytest.skip("pymatgen not available")
    embeddings = {"Li": np.array([1.0, 2.0]), "Na": np.array([3.0, 4.0])}
    site = Site("Li", [0.0, 0.0, 0.0])
    assert np.allclose(site_embedding(site, embeddings), embeddings["Li"])


def test_structure_site_embeddings():
    from io_utils import structure_site_embeddings
    structure = Structure(Lattice.cubic(5.0), ["Li", "Na"], [[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]])
    embeddings = {"Li": np.array([1.0, 2.0]), "Na": np.array([3.0, 4.0])}
    site_emb = structure_site_embeddings(structure, embeddings)
    assert site_emb.shape == (2, 2)
    assert np.allclose(site_emb[0], embeddings["Li"])
    assert np.allclose(site_emb[1], embeddings["Na"])


def _jax_available():
    try:
        import jax
        import jax_utils
        return True
    except Exception:
        return False


@pytest.mark.skipif(not _jax_available(), reason="JAX or local jax_utils module not available")
def test_jax_make_shifts():
    from jax_utils import make_shifts
    shifts = make_shifts(2)
    assert shifts.shape[1] == 3
    assert shifts.shape[0] > 1


@pytest.mark.skipif(not _jax_available(), reason="JAX or local jax_utils module not available")
def test_jax_rep():
    from jax_utils import rep, make_shifts
    import jax.numpy as jnp
    frac = jnp.array([[0.0, 0.0, 0.0]])
    cell = jnp.array([[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]])
    shifts = make_shifts(2)
    R = rep(frac, cell, k=10, shifts=shifts, k_lat=10)
    assert R.ndim == 1
    assert R.shape[0] == 1 + 10 + 1 + 10


@pytest.mark.skipif(not _jax_available(), reason="JAX or local jax_utils module not available")
def test_jax_params_roundtrip():
    from jax_utils import frac_cell_to_params, params_to_frac_cell
    import jax.numpy as jnp
    frac = np.array([[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]])
    cell = np.array([[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]])
    x = frac_cell_to_params(frac, cell)
    frac_out, cell_out = params_to_frac_cell(jnp.asarray(x), n=2)
    assert np.allclose(np.asarray(frac_out), frac)
    assert np.allclose(np.asarray(cell_out), cell)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
