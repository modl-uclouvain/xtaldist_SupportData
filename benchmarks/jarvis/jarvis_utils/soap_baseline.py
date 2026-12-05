"""
SOAP-average baseline (Tier b external unsupervised baseline, paper Sec 4.2).

Computes the Smooth Overlap of Atomic Positions (SOAP) descriptor per atom
via dscribe, average-pools over atoms to get one fixed-size vector per
structure, and returns pairwise Euclidean distances -- mirroring the
pattern already used for the ``mattervial_features`` baseline in
``jarvis_utils.distance_utils.compute_euclidean_distance_matrix``.

Three SOAP variants are supported:

1. ``soap_average`` (full, no compression): The standard SOAP power spectrum
   with all cross-species terms.  For JARVIS (~90+ elements) this produces
   ~3.1M-dimensional vectors — impractically large for KNN on 10K structures.
   Included for completeness on small subsets.

2. ``soap_mu1nu1`` (tensor-reduced + PCA): Uses the mu=1, nu=1 compression
   scheme from Darby et al., which scales linearly with species count
   (~53K dims for 118 elements).  Then PCA-compressed to 832 dimensions to
   match the MatterVial embedding size for a fair KNN comparison.

3. ``soap_mu2_z`` (compact + atomic-number weighting): Uses the mu=2
   element-agnostic compression (252 dims, independent of species count)
   with atomic-number species weighting to retain some chemical
   information.  This is the "compact SOAP" baseline.
"""

from __future__ import annotations

import logging

import numpy as np
from pymatgen.core import Structure

logger = logging.getLogger(__name__)

DEFAULT_RCUT = 6.0
DEFAULT_NMAX = 8
DEFAULT_LMAX = 6
DEFAULT_SIGMA = 0.5
DEFAULT_PCA_DIM = 832


def _pymatgen_to_ase(structure: Structure):
    from pymatgen.io.ase import AseAtomsAdaptor
    return AseAtomsAdaptor.get_atoms(structure)


def _z_weighting(species: list[str]) -> dict[str, float]:
    """Return atomic-number species weights for SOAP mu2 compression."""
    from xtaldist.baselines.soap import _z_weighting as _zw
    return _zw(species)


def _compute_soap_raw(
    structures: list[Structure],
    species: list[str],
    rcut: float,
    nmax: int,
    lmax: int,
    sigma: float,
    compression: dict | None,
    n_jobs: int = -1,
) -> np.ndarray:
    """Core SOAP computation with optional compression."""
    from xtaldist.baselines.soap import _compute_soap_raw as _csr
    return _csr(structures, species, rcut, nmax, lmax, sigma, compression, n_jobs)


def compute_soap_average_features(
    structures: list[Structure],
    rcut: float = DEFAULT_RCUT,
    nmax: int = DEFAULT_NMAX,
    lmax: int = DEFAULT_LMAX,
    sigma: float = DEFAULT_SIGMA,
    n_jobs: int = -1,
) -> np.ndarray:
    """Full SOAP (no compression). For small species sets only."""
    from xtaldist.baselines.soap import compute_soap_average_features as _csaf
    return _csaf(structures, rcut=rcut, nmax=nmax, lmax=lmax, sigma=sigma, n_jobs=n_jobs)


def compute_soap_mu1nu1_pca_features(
    structures: list[Structure],
    rcut: float = DEFAULT_RCUT,
    nmax: int = DEFAULT_NMAX,
    lmax: int = DEFAULT_LMAX,
    sigma: float = DEFAULT_SIGMA,
    pca_dim: int = DEFAULT_PCA_DIM,
    n_jobs: int = -1,
) -> np.ndarray:
    """SOAP mu1nu1 (Darby et al.) + PCA compression to pca_dim."""
    from xtaldist.baselines.soap import compute_soap_mu1nu1_pca_features as _csmp
    return _csmp(structures, rcut=rcut, nmax=nmax, lmax=lmax, sigma=sigma,
                 pca_dim=pca_dim, n_jobs=n_jobs)


def compute_soap_mu2_z_features(
    structures: list[Structure],
    rcut: float = DEFAULT_RCUT,
    nmax: int = DEFAULT_NMAX,
    lmax: int = DEFAULT_LMAX,
    sigma: float = DEFAULT_SIGMA,
    n_jobs: int = -1,
) -> np.ndarray:
    """SOAP mu2 (element-agnostic, 252 dims) with atomic-number weighting."""
    from xtaldist.baselines.soap import compute_soap_mu2_z_features as _csmzf
    return _csmzf(structures, rcut=rcut, nmax=nmax, lmax=lmax, sigma=sigma, n_jobs=n_jobs)
