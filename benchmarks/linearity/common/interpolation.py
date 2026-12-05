#!/usr/bin/env python3
"""
Interpolation builders for E9/E10/E11 linearity experiments.

E9: Vegard's-law lattice interpolation + fractional occupancy of substituted site.
E10: Linear interpolation of fractional coordinates + lattice (distortion ramp).
E11: Fixed coordinates, interpolated lattice + fractional occupancy (alchemical).

All builders require the two endmembers to be mapped to the same primitive
orientation via Niggli standardization + StructureMatcher atom-to-atom mapping.
"""

from __future__ import annotations

import logging
import signal
import sys
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from pymatgen.core import Structure, Lattice


def _interpolate_lattice(s0: Structure, s1: Structure, x: float) -> Lattice | None:
    """Interpolate lattice between two standardized structures.

    Uses direct cell-matrix interpolation when it produces valid (non-degenerate)
    intermediate lattices — this guarantees exact endpoints.  Falls back to
    parameter-space interpolation (a, b, c, α, β, γ) for pairs whose endpoint
    cells have different orientations, where direct matrix interpolation would
    pass through singular configurations.
    """
    cell0 = np.array(s0.lattice.matrix, dtype=float)
    cell1 = np.array(s1.lattice.matrix, dtype=float)

    # Direct matrix interpolation — exact at endpoints, preserves orientation.
    cell_x = (1 - x) * cell0 + x * cell1
    lattice = Lattice(cell_x)
    if _lattice_is_reasonable(lattice):
        return lattice

    # Fallback: interpolate scalar parameters to avoid degenerate lattices.
    a0, b0, c0, alpha0, beta0, gamma0 = s0.lattice.parameters
    a1, b1, c1, alpha1, beta1, gamma1 = s1.lattice.parameters
    a = (1 - x) * a0 + x * a1
    b = (1 - x) * b0 + x * b1
    c = (1 - x) * c0 + x * c1
    alpha = (1 - x) * alpha0 + x * alpha1
    beta = (1 - x) * beta0 + x * beta1
    gamma = (1 - x) * gamma0 + x * gamma1
    canonical = Lattice.from_parameters(a, b, c, alpha, beta, gamma)
    if not _lattice_is_reasonable(canonical):
        return None

    # Rotate canonical cell back to s0's frame.
    C0 = np.array(Lattice.from_parameters(*s0.lattice.parameters).matrix, dtype=float)
    R = cell0 @ np.linalg.inv(C0)
    cell_x = R @ np.array(canonical.matrix, dtype=float)
    return Lattice(cell_x)


@contextmanager
def time_limit(seconds: float):
    """Context manager that raises TimeoutError after `seconds`."""
    def _handler(signum, frame):
        raise TimeoutError(f"Exceeded {seconds}s time limit")
    old_handler = signal.signal(signal.SIGALRM, _handler)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old_handler)


def _lattice_is_reasonable(lattice: Lattice, min_param: float = 1.5,
                            max_param: float = 50.0,
                            max_ratio: float = 10.0,
                            min_volume: float = 1.0,
                            min_angle: float = 5.0) -> bool:
    """Check that interpolated lattice parameters are physically reasonable."""
    a, b, c = lattice.abc
    if a < min_param or b < min_param or c < min_param:
        return False
    if a > max_param or b > max_param or c > max_param:
        return False
    if max(a, b, c) / min(a, b, c) > max_ratio:
        return False
    if lattice.volume < min_volume:
        return False
    alpha, beta, gamma = lattice.angles
    if min(alpha, beta, gamma) < min_angle:
        return False
    if max(alpha, beta, gamma) > 180.0 - min_angle:
        return False
    return True
from pymatgen.analysis.structure_matcher import StructureMatcher

logger = logging.getLogger(__name__)


def standardize_pair(s0: Structure, s1: Structure,
                      skip_sm: bool = False) -> tuple[Structure, Structure, np.ndarray | None]:
    """Map two structures to the same primitive orientation.

    Returns (standardized_s0, standardized_s1, permutation) where permutation[i]
    gives the index in s1 that corresponds to site i in s0.  Returns None for
    permutation if mapping fails.

    If skip_sm=True, skip StructureMatcher fit check and go directly to
    Hungarian algorithm mapping (used for E10 where structures are genuinely
    different polymorphs).
    """
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
    from scipy.optimize import linear_sum_assignment

    # Get primitive standard structures
    try:
        ps0 = SpacegroupAnalyzer(s0).get_primitive_standard_structure()
        ps1 = SpacegroupAnalyzer(s1).get_primitive_standard_structure()
    except Exception:
        ps0 = s0
        ps1 = s1

    # Try StructureMatcher for mapping (works for similar structures)
    mapping = None
    if not skip_sm:
        sm = StructureMatcher(primitive_cell=False, stol=0.5, angle_tol=10.0)
        try:
            if ps0.composition.reduced_formula == ps1.composition.reduced_formula:
                fits = sm.fit(ps0, ps1)
            else:
                fits = sm.fit_anonymous(ps0, ps1)
        except Exception:
            fits = False

        if not fits:
            return ps0, ps1, None

        try:
            mapping = sm.get_mapping(ps0, ps1)
        except Exception:
            pass

    # Fallback: Hungarian algorithm on periodic fractional-coordinate distances
    if mapping is None:
        f0 = np.array(ps0.frac_coords, dtype=float)
        f1 = np.array(ps1.frac_coords, dtype=float)
        if len(f0) != len(f1):
            return ps0, ps1, None

        # Species labels for constraint
        sp0 = [site.specie.symbol if len(site.species) == 1 else
               str(max(site.species, key=site.species.get)) for site in ps0]
        sp1 = [site.specie.symbol if len(site.species) == 1 else
               str(max(site.species, key=site.species.get)) for site in ps1]

        # Periodic distance matrix
        diff = f0[:, None, :] - f1[None, :, :]
        diff = np.mod(diff + 0.5, 1.0) - 0.5
        dists = np.linalg.norm(diff, axis=-1)

        # Forbid cross-species assignments (same composition, different ordering)
        sp0_set = set(sp0)
        sp1_set = set(sp1)
        if sp0_set == sp1_set:
            for i in range(len(sp0)):
                for j in range(len(sp1)):
                    if sp0[i] != sp1[j]:
                        dists[i, j] = 1e18

        # Optimal assignment
        row_ind, col_ind = linear_sum_assignment(dists)
        mapping = col_ind

    # Reorder ps1 to match ps0's site ordering
    mapping = np.array(mapping)
    species1 = [ps1[i].species for i in mapping]
    coords1 = [ps1[i].frac_coords for i in mapping]
    ps1_reordered = Structure(ps1.lattice, species1, coords1,
                               coords_are_cartesian=False)
    return ps0, ps1_reordered, mapping


def interpolate_solid_solution(
    s0: Structure,
    s1: Structure,
    x: float,
    perm: np.ndarray | None = None,
) -> Structure | None:
    """Build (1-x)*S0 + x*S1 solid-solution structure.

    - Lattice: Vegard's law interpolation
    - Substituted sites: fractional occupancy {elem_0: 1-x, elem_1: x}
    - Other sites: ordered (from S0)

    Assumes s0 and s1 are already standardized and mapped (same site ordering).
    """
    if perm is not None:
        # Reorder s1 to match s0
        species1 = [s1[i].species for i in perm]
        coords1 = [s1[i].frac_coords for i in perm]
        s1 = Structure(s1.lattice, species1, coords1, coords_are_cartesian=False)

    # Interpolate lattice via Vegard's law on parameters (a, b, c, α, β, γ)
    lattice = _interpolate_lattice(s0, s1, x)
    if lattice is None:
        return None

    # Build species: for each site, check if elements differ
    species = []
    frac_coords = []
    for i in range(len(s0)):
        elem0 = list(s0[i].species.keys())[0]
        elem1 = list(s1[i].species.keys())[0]
        fc = s0[i].frac_coords  # coords stay fixed (special positions)

        if elem0 == elem1:
            species.append(elem0)
        elif x == 0.0:
            species.append(elem0)
        elif x == 1.0:
            species.append(elem1)
        else:
            species.append({str(elem0): 1 - x, str(elem1): x})
        frac_coords.append(fc)

    return Structure(lattice, species, frac_coords, coords_are_cartesian=False)


def interpolate_distortion(
    s0: Structure,
    s1: Structure,
    x: float,
    perm: np.ndarray | None = None,
) -> Structure | None:
    """Build (1-x)*S0 + x*S1 distortion interpolation.

    - Lattice: linear interpolation
    - Fractional coordinates: linear interpolation per site
    - Species: same throughout (same composition)

    Assumes s0 and s1 are already standardized and mapped.
    """
    if perm is not None:
        species1 = [s1[i].species for i in perm]
        coords1 = [s1[i].frac_coords for i in perm]
        s1 = Structure(s1.lattice, species1, coords1, coords_are_cartesian=False)

    # Interpolate lattice via Vegard's law on parameters (a, b, c, α, β, γ)
    lattice = _interpolate_lattice(s0, s1, x)
    if lattice is None:
        return None

    # Interpolate fractional coordinates
    frac0 = np.array(s0.frac_coords, dtype=float)
    frac1 = np.array(s1.frac_coords, dtype=float)

    # Handle periodic boundary: wrap differences to [-0.5, 0.5]
    diff = frac1 - frac0
    diff = np.mod(diff + 0.5, 1.0) - 0.5
    frac_x = frac0 + x * diff
    frac_x = np.mod(frac_x, 1.0)

    # Species from s0 (same composition; preserve full occupancies so the
    # composition descriptor is exactly constant along the path)
    species = [s0[i].species for i in range(len(s0))]

    return Structure(lattice, species, frac_x, coords_are_cartesian=False)


def interpolate_alchemical(
    s0: Structure,
    s1: Structure,
    x: float,
    perm: np.ndarray | None = None,
) -> Structure | None:
    """Build (1-x)*S0 + x*S1 alchemical interpolation.

    - Lattice: linear interpolation
    - Fractional coordinates: fixed (from S0)
    - Species: fractional occupancy {elem_0: 1-x, elem_1: x} per site

    Assumes s0 and s1 are already standardized and mapped.
    """
    if perm is not None:
        species1 = [s1[i].species for i in perm]
        coords1 = [s1[i].frac_coords for i in perm]
        s1 = Structure(s1.lattice, species1, coords1, coords_are_cartesian=False)

    # Interpolate lattice via Vegard's law on parameters (a, b, c, α, β, γ)
    lattice = _interpolate_lattice(s0, s1, x)
    if lattice is None:
        return None

    # Fixed coords from s0, species interpolated
    species = []
    frac_coords = []
    for i in range(len(s0)):
        elem0 = list(s0[i].species.keys())[0]
        elem1 = list(s1[i].species.keys())[0]
        fc = s0[i].frac_coords

        if elem0 == elem1:
            species.append(elem0)
        elif x == 0.0:
            species.append(elem0)
        elif x == 1.0:
            species.append(elem1)
        else:
            species.append({str(elem0): 1 - x, str(elem1): x})
        frac_coords.append(fc)

    return Structure(lattice, species, frac_coords, coords_are_cartesian=False)
