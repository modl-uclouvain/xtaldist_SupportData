"""
Average Minimum Distance in augmented space.

AMD_k(S)[j] = (1/m) Σ_i d_{i,j+1}   for j = 0, ..., k-1

where d_{i,1} ≤ ... ≤ d_{i,k} are the k nearest augmented-space
neighbor distances for site i, and m is the number of sites.

The distance between two structures is the L∞ norm of their AMD vectors,
which is a continuous isometry invariant: d=0 iff the two periodic point
sets are congruent in the augmented space.
"""

import numpy as np
from pymatgen.core import Structure

from .augmented import build_augmented, knearest_augmented


def compute_amd(
    structure: Structure,
    aug: np.ndarray,
    k: int = 100,
    w_chem: float = 0.5,
) -> np.ndarray:
    """
    Compute the k-dimensional AMD vector in augmented space.

    Parameters
    ----------
    structure : pymatgen Structure
    aug       : (m, 3+d) augmented coordinates from build_augmented()
    k         : number of nearest neighbors
    w_chem    : chemical weight (must match the value used in build_augmented)

    Returns
    -------
    amd : (k,) vector
    """
    dists = knearest_augmented(structure, aug, k, w_chem=w_chem)  # (m, k)
    return dists.mean(axis=0)


def amd_distance(amd1: np.ndarray, amd2: np.ndarray) -> float:
    """L∞ norm between two AMD vectors (the AMD-literature primitive)."""
    return float(np.max(np.abs(amd1 - amd2)))


def shape_distance(shape1: np.ndarray, shape2: np.ndarray, norm: str = "l2") -> float:
    """Norm between two (scale-free) shape descriptors AMD_λ/a0.

    Used inside the scale-aware distance D_{λ,μ}. ``norm="l2"`` (the paper
    default, Sec. 3.3) uses the Euclidean norm; ``norm="linf"`` recovers the
    sup-norm of the AMD literature."""
    diff = np.asarray(shape1, float) - np.asarray(shape2, float)
    if norm == "l2":
        return float(np.sqrt(diff @ diff))
    if norm == "linf":
        return float(np.max(np.abs(diff)))
    raise ValueError(f"norm must be 'l2' or 'linf', got {norm!r}")
