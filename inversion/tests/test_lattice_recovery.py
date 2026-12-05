"""Unit tests for lattice_recovery.py (primitive lattice recovery from AMD_lattice)."""

import sys
import os
from pathlib import Path
import numpy as np
import pytest

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent / "common"))


ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from lattice_recovery import (
    compute_amd_lattice,
    recover_lattice_from_amd,
    lattice_params_from_cell,
)


@pytest.fixture
def simple_cubic_structure():
    """A simple cubic test structure."""
    try:
        from pymatgen.core import Structure, Lattice
    except ImportError as exc:
        pytest.skip(f"pymatgen not available: {exc}")
    return Structure(Lattice.cubic(5.0), ["Li"], [[0.0, 0.0, 0.0]])


def test_compute_amd_lattice_shape(simple_cubic_structure):
    k = 40
    amd_lat = compute_amd_lattice(simple_cubic_structure, k=k)
    assert amd_lat.shape == (k,)
    assert amd_lat.dtype == np.float64
    assert amd_lat[0] > 0


def test_recover_lattice_from_amd(simple_cubic_structure):
    k = 40
    amd_lat = compute_amd_lattice(simple_cubic_structure, k=k)
    recovered_cell, _ = recover_lattice_from_amd(amd_lat)
    assert recovered_cell.shape == (3, 3)
    assert np.linalg.det(recovered_cell) > 0


def test_lattice_params_consistency(simple_cubic_structure):
    """For a cubic cell, recovered lattice params should be (a, a, a, 90, 90, 90)."""
    k = 40
    amd_lat = compute_amd_lattice(simple_cubic_structure, k=k)
    recovered_cell, _ = recover_lattice_from_amd(amd_lat)
    params = lattice_params_from_cell(recovered_cell)
    assert params.shape == (6,)
    a, b, c, alpha, beta, gamma = params
    # Tolerance is generous because recovery is approximate and uses a small k.
    assert a == pytest.approx(5.0, abs=0.5)
    assert alpha == pytest.approx(90.0, abs=5.0)
    assert beta == pytest.approx(90.0, abs=5.0)
    assert gamma == pytest.approx(90.0, abs=5.0)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
