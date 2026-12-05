"""
Coulomb matrix baseline (Tier b external unsupervised baseline).

Computes the Coulomb matrix descriptor via dscribe with two permutation
variants:

1. ``coulomb_eigen`` — sorted eigenvalues of the Coulomb matrix
   (n_atoms_max dimensions).  Compact, loses some information.
2. ``coulomb_sorted`` — full sorted matrix flattened
   (n_atoms_max^2 dimensions).  Retains all information but larger.

The matrix is padded with zeros to ``n_atoms_max`` so that all structures
produce the same-dimensional vector, essential for pairwise distance
computation.

Mirrors the pattern used by ``soap_baseline.py``.
"""

from __future__ import annotations

import logging

import numpy as np
from pymatgen.core import Structure

logger = logging.getLogger(__name__)

DEFAULT_N_ATOMS_MAX = 100


def _pymatgen_to_ase(structure: Structure):
    from pymatgen.io.ase import AseAtomsAdaptor
    return AseAtomsAdaptor.get_atoms(structure)


def _compute_n_atoms_max(structures: list[Structure]) -> int:
    """Determine n_atoms_max from the atom-count distribution."""
    from xtaldist.baselines.coulomb import _compute_n_atoms_max as _cnam
    return _cnam(structures)


def compute_coulomb_features(
    structures: list[Structure],
    permutation: str = "eigenspectrum",
    n_atoms_max: int | None = None,
    n_jobs: int = -1,
) -> np.ndarray:
    """Compute Coulomb matrix features for a list of structures."""
    from xtaldist.baselines.coulomb import compute_coulomb_features as _ccf
    return _ccf(structures, permutation=permutation, n_atoms_max=n_atoms_max, n_jobs=n_jobs)


def compute_coulomb_eigen_features(
    structures: list[Structure],
    n_atoms_max: int | None = None,
    n_jobs: int = -1,
) -> np.ndarray:
    """Coulomb matrix eigenspectrum features (n_atoms_max dims)."""
    from xtaldist.baselines.coulomb import compute_coulomb_eigen_features as _ccef
    return _ccef(structures, n_atoms_max=n_atoms_max, n_jobs=n_jobs)


def compute_coulomb_sorted_features(
    structures: list[Structure],
    n_atoms_max: int | None = None,
    n_jobs: int = -1,
) -> np.ndarray:
    """Coulomb matrix sorted-l2 features (n_atoms_max^2 dims)."""
    from xtaldist.baselines.coulomb import compute_coulomb_sorted_features as _ccsf
    return _ccsf(structures, n_atoms_max=n_atoms_max, n_jobs=n_jobs)
