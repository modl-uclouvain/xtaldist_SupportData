"""
XRD-pattern-distance baseline (Tier b external unsupervised baseline,
paper Sec 4.2).

Simulates powder XRD patterns with pymatgen's XRDCalculator, resamples each
pattern's intensities onto a common 2-theta grid (Gaussian-broadened so the
representation is smooth and comparable across structures with different
peak counts), and returns a pairwise distance matrix between the resulting
fixed-size intensity vectors.
"""

from __future__ import annotations

import logging

import numpy as np
from pymatgen.core import Structure

logger = logging.getLogger(__name__)

DEFAULT_TWO_THETA_RANGE = (5.0, 90.0)
DEFAULT_N_BINS = 900
DEFAULT_PEAK_WIDTH = 0.15


def _pattern_to_grid(
    two_theta: np.ndarray,
    intensity: np.ndarray,
    grid: np.ndarray,
    peak_width: float,
) -> np.ndarray:
    """Gaussian-broaden discrete (2theta, intensity) peaks onto a fixed grid."""
    from xtaldist.baselines.xrd import _pattern_to_grid as _ptg
    return _ptg(two_theta, intensity, grid, peak_width)


def compute_xrd_profiles(
    structures: list[Structure],
    two_theta_range: tuple[float, float] = DEFAULT_TWO_THETA_RANGE,
    n_bins: int = DEFAULT_N_BINS,
    peak_width: float = DEFAULT_PEAK_WIDTH,
    wavelength: str = "CuKa",
) -> np.ndarray:
    """Simulate and grid-resample XRD patterns for each structure."""
    from xtaldist.baselines.xrd import compute_xrd_profiles as _cxp
    return _cxp(structures, two_theta_range=two_theta_range, n_bins=n_bins,
                peak_width=peak_width, wavelength=wavelength)


def compute_xrd_distance_matrix(
    structures: list[Structure],
    two_theta_range: tuple[float, float] = DEFAULT_TWO_THETA_RANGE,
    n_bins: int = DEFAULT_N_BINS,
    peak_width: float = DEFAULT_PEAK_WIDTH,
    metric: str = "cosine",
) -> np.ndarray:
    """Pairwise distance matrix between simulated XRD profiles."""
    from xtaldist.baselines.xrd import compute_xrd_distance_matrix as _cxdm
    return _cxdm(structures, two_theta_range=two_theta_range, n_bins=n_bins,
                 peak_width=peak_width, metric=metric)
