#!/usr/bin/env python3
"""
Single-degree-of-freedom (DOF) path builders for the redesigned E9'/E10'/E11ext
linearity experiments.

Each builder takes ONE parent structure (already relaxed / from the dataset)
and a signed or unsigned path parameter, and returns a new Structure with
exactly one physical degree of freedom varied:

  strain path        (E9')     : lattice only, coordinates + species fixed
  displacement path   (E10')    : atomic positions only, lattice + species fixed
  chemistry path      (E11ext)  : species (fractional occupancy) only,
                                   lattice + coordinates fixed

No atom-to-atom mapping, no StructureMatcher, no Hungarian algorithm is
needed anywhere in this module -- every path has exact atom correspondence
by construction, and both endpoints of every sweep are exact (no lattice
re-canonicalization is ever applied).

Path parameterization
----------------------
Every path is swept over x in [0, 1] exactly like the old pair-based
experiments, so the existing 11-point grid + delta.compute_deltas machinery
is reused unchanged:

  strain / displacement : x=0 -> t=-t_max, x=0.5 -> t=0 (== parent, exact),
                           x=1 -> t=+t_max   (signed, symmetric sweep)
  chemistry              : x=0 -> parent element, x=1 -> substituted
                            element (occupancy fraction, unsigned)
"""

from __future__ import annotations

import numpy as np
from pymatgen.core import Structure, Lattice, Element


# --------------------------------------------------------------------------
# Physicality checks
# --------------------------------------------------------------------------

def min_interatomic_distance(structure: Structure) -> float:
    """Minimum pairwise distance (periodic-image aware) in the structure."""
    dm = structure.distance_matrix.copy()
    np.fill_diagonal(dm, np.inf)
    return float(dm.min())


def _covalent_radius(el: Element, default: float = 1.5) -> float:
    r = el.atomic_radius
    return float(r) if r is not None else default


def physicality_gate(structure: Structure, min_ratio: float = 0.7) -> bool:
    """True if the closest pair of atoms is not closer than
    ``min_ratio`` times the sum of their (pymatgen) atomic radii.

    Used to reject displacement-path intermediates that would collide.
    """
    dm = structure.distance_matrix.copy()
    np.fill_diagonal(dm, np.inf)
    idx = np.unravel_index(np.argmin(dm), dm.shape)
    i, j = idx
    d_min = dm[i, j]
    ri = _covalent_radius(structure[i].specie)
    rj = _covalent_radius(structure[j].specie)
    return d_min > min_ratio * (ri + rj)


# --------------------------------------------------------------------------
# E9': strain path
# --------------------------------------------------------------------------

def strain_tensor(mode: str, t: float) -> np.ndarray:
    """3x3 strain tensor for the given mode and signed magnitude t.

    mode: "hydro" (isotropic), "uniaxial" (along lattice vector a),
          "shear" (volume-preserving simple shear in the a-b plane).
    """
    e = np.zeros((3, 3))
    if mode == "hydro":
        e = t * np.eye(3)
    elif mode == "uniaxial":
        e[0, 0] = t
    elif mode == "shear":
        e[0, 1] = t
    else:
        raise ValueError(f"Unknown strain mode: {mode}")
    return e


def build_strain_structure(parent: Structure, mode: str, t: float) -> Structure | None:
    """Deform the parent lattice by strain tensor E(mode, t); F = I + E.

    Fractional coordinates and species are exactly preserved -- Cartesian
    coordinates change automatically because the lattice changes.
    """
    F = np.eye(3) + strain_tensor(mode, t)
    new_matrix = np.asarray(parent.lattice.matrix, dtype=float) @ F.T
    lattice = Lattice(new_matrix)
    if lattice.volume < 1.0:
        return None
    return Structure(
        lattice,
        [site.species for site in parent],
        [site.frac_coords for site in parent],
        coords_are_cartesian=False,
    )


def strain_path(parent: Structure, mode: str, eps_max: float, x: float) -> Structure | None:
    """x in [0,1] -> t = x*eps_max (one-sided, parent at x=0, fully sheared at x=1)."""
    t = x * eps_max
    return build_strain_structure(parent, mode, t)


# --------------------------------------------------------------------------
# E10': displacement path
# --------------------------------------------------------------------------

def random_displacement_direction(parent: Structure, seed: int) -> np.ndarray:
    """Unit-Frobenius-norm random Cartesian displacement pattern (N,3),
    with the net (rigid-translation) component projected out.

    A rigid translation of the whole crystal leaves every representation
    invariant, so leaving it in would silently dilute the displacement
    amplitude with a null direction.
    """
    rng = np.random.default_rng(seed)
    n = len(parent)
    d = rng.standard_normal((n, 3))
    d -= d.mean(axis=0, keepdims=True)  # remove rigid translation
    norm = np.linalg.norm(d)
    if norm < 1e-12:
        # Degenerate draw (n=1, or exact cancellation) -- resample once.
        d = rng.standard_normal((n, 3))
        d -= d.mean(axis=0, keepdims=True)
        norm = np.linalg.norm(d)
        if norm < 1e-12:
            return d  # caller will see near-zero displacement; harmless
    return d / norm


def build_displacement_structure(
    parent: Structure, direction: np.ndarray, cart_amplitude: float,
) -> Structure | None:
    """Apply a Cartesian displacement ``cart_amplitude * direction`` (Å) to
    the parent's atomic positions. Lattice and species are exactly fixed.
    """
    cart0 = parent.lattice.get_cartesian_coords(parent.frac_coords)
    cart_x = cart0 + cart_amplitude * direction
    frac_x = parent.lattice.get_fractional_coords(cart_x)
    frac_x = np.mod(frac_x, 1.0)
    return Structure(
        parent.lattice,
        [site.species for site in parent],
        frac_x,
        coords_are_cartesian=False,
    )


def displacement_path(
    parent: Structure, direction: np.ndarray, f_max: float, d_min: float, x: float,
) -> Structure | None:
    """x in [0,1] -> t = x*f_max (fraction of d_min), one-sided.

    x=0 is the parent, x=1 is the parent displaced by ``f_max * d_min``
    along ``direction``. ``d_min`` is the parent's minimum interatomic
    distance, used so that ``f_max`` is a dimensionless amplitude comparable
    across structures of very different bond lengths (hydrides vs.
    intermetallics).
    """
    t = x * f_max
    return build_displacement_structure(parent, direction, t * d_min)


# --------------------------------------------------------------------------
# E11ext: chemistry (Pettifor substitution) path
# --------------------------------------------------------------------------

def build_chemistry_structure(
    parent: Structure,
    substitution_map: dict[str, str],
    x: float,
    site_mask: np.ndarray | None = None,
) -> Structure:
    """Fractional-occupancy substitution path. Lattice + coordinates fixed.

    ``substitution_map``: {original_element_symbol: target_element_symbol}.
    ``site_mask``: optional boolean array (len == len(parent)); sites where
    False keep their original (unsubstituted) species at every x. If None,
    every site whose element is in ``substitution_map`` is substituted.

    x=0 -> pure original elements, x=1 -> pure target elements,
    0<x<1 -> fractional occupancy {orig: 1-x, target: x} per substituted site.
    """
    species = []
    for i, site in enumerate(parent):
        elem0 = list(site.species.keys())[0]
        do_sub = (str(elem0) in substitution_map) and (
            site_mask is None or bool(site_mask[i])
        )
        if not do_sub:
            species.append(elem0)
            continue
        elem1 = substitution_map[str(elem0)]
        if x <= 0.0:
            species.append(elem0)
        elif x >= 1.0:
            species.append(elem1)
        else:
            species.append({str(elem0): 1 - x, str(elem1): x})
    return Structure(
        parent.lattice,
        species,
        [site.frac_coords for site in parent],
        coords_are_cartesian=False,
    )


def chemistry_path(
    parent: Structure, substitution_map: dict[str, str], x: float,
    site_mask: np.ndarray | None = None,
) -> Structure | None:
    return build_chemistry_structure(parent, substitution_map, x, site_mask)
