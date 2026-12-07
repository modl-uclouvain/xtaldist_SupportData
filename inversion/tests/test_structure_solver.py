"""Tests for the MLIP + pyXtal structure solver.

Reconstructs small cubic perovskites (SrTiO3, BaTiO3) end-to-end, similar to the
xtaldist_inv_gm ``mace_motif_solver.py`` and ``end_to_end_decode.py`` experiments.

These tests are skipped if MACE or pyXtal are not installed, or if no CUDA/CPU
runtime is available.
"""

import sys
from pathlib import Path
import numpy as np
import pytest

ROOT = Path(__file__).parent.parent
XTALDIST_SRC = ROOT.parent / "xtaldist-dev" / "src"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(XTALDIST_SRC))

from pymatgen.symmetry.analyzer import SpacegroupAnalyzer


def _solver_available():
    try:
        from mlip import available_mlip_backends
        import jax_utils
        backends = available_mlip_backends()
        return backends.get("orb", False)
    except Exception as exc:
        print("[test_structure_solver] backend probe failed:", exc)
        return False


def _make_standard_perovskite(A, a):
    from structure_solver import cubic_perovskite
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
    s = cubic_perovskite(A, a)
    return SpacegroupAnalyzer(s).get_primitive_standard_structure()


@pytest.mark.skipif(not _solver_available(), reason="MLIP solver or JAX not available")
def test_reconstruct_srtio3_random():
    from mlip import get_calculator
    from structure_solver import reconstruct_structure

    calc = get_calculator("orb", model="orb_v3_direct_20_mpa", device="cpu")
    prim = _make_standard_perovskite("Sr", 3.905)
    info = reconstruct_structure(
        prim, calc, mode="random", n_starts=2, fmax=0.1, steps=40,
        k=30, k_lat=30, w_chem=0.5, seed=0,
    )
    print("[SrTiO3 ORB]", info)
    assert info["isometric"], f"SrTiO3 ORB reconstruction failed: {info}"


@pytest.mark.skipif(not _solver_available(), reason="MLIP solver or JAX not available")
def test_reconstruct_batio3_random():
    from mlip import get_calculator
    from structure_solver import reconstruct_structure

    calc = get_calculator("orb", model="orb_v3_direct_20_mpa", device="cpu")
    prim = _make_standard_perovskite("Ba", 4.00)
    info = reconstruct_structure(
        prim, calc, mode="random", n_starts=2, fmax=0.1, steps=40,
        k=30, k_lat=30, w_chem=0.5, seed=1,
    )
    print("[BaTiO3 ORB]", info)
    assert info["isometric"], f"BaTiO3 ORB reconstruction failed: {info}"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
