#!/usr/bin/env python3
"""
Tier-2 control for the E10' displacement path: real Gamma-point phonon
eigenvectors (via ASE ``Phonons`` + the ORB v3 MLIP calculator) instead of
random directions.

Purpose: show that the Tier-1 (random-direction, all 1000 parents) headline
result is not an artifact of the arbitrary random draw. Run only on a small
subset (~50 structures) -- this requires 6N supercell force evaluations per
structure and is far more expensive than Tier 1.

Requires the orb_env conda environment (orb-models, torch, ase). Import is
deferred into functions so the rest of the E_linearity package (Tier 1,
strain, chemistry paths) never needs orb_env.
"""

from __future__ import annotations

import logging

import numpy as np
from pymatgen.core import Structure

logger = logging.getLogger("phonon_paths")


def _orb_calculator(device: str = "cpu"):
    from orb_models.forcefield import pretrained
    from orb_models.forcefield.calculator import ORBCalculator

    orbff = pretrained.orb_v3_conservative_inf_omat(device=device, compile=False)
    return ORBCalculator(orbff, device=device)


def gamma_phonon_directions(
    parent: Structure,
    n_modes: int = 3,
    delta: float = 0.01,
    device: str = "cpu",
) -> list[np.ndarray]:
    """Compute the ``n_modes`` lowest-frequency non-acoustic Gamma-point
    eigenvectors of ``parent`` using a finite-difference force-constant
    calculation with the ORB MLIP.

    Returns a list of (N, 3) real Cartesian displacement patterns, each
    normalized to unit Frobenius norm with the net translation projected
    out (should already be ~0 for true phonon eigenvectors; projected
    again defensively).

    Notes
    -----
    - The 3 acoustic (translational) zero-frequency modes at Gamma are
      dropped automatically (lowest |frequency| are skipped).
    - This is a Gamma-only (single unit cell, no supercell) calculation --
      adequate for optical-mode "internal distortion" character, not for
      acoustic/long-wavelength phonons.
    """
    from ase.io import read
    from ase.phonons import Phonons
    from pymatgen.io.ase import AseAtomsAdaptor

    atoms = AseAtomsAdaptor.get_atoms(parent)
    atoms.calc = _orb_calculator(device=device)

    ph = Phonons(atoms, atoms.calc, supercell=(1, 1, 1), delta=delta)
    try:
        ph.run()
        freqs, modes = ph.band_structure([[0, 0, 0]], modes=True)
        # modes shape: (1, 3N, N, 3) at the single q-point
        modes_q0 = modes[0]  # (3N, N, 3)
        freqs_q0 = freqs[0]  # (3N,)
    finally:
        ph.clean()

    order = np.argsort(np.abs(freqs_q0))
    # skip the 3 (near-)zero acoustic modes
    non_acoustic = order[3:]

    directions = []
    for idx in non_acoustic[:n_modes]:
        d = np.real(modes_q0[idx])
        d -= d.mean(axis=0, keepdims=True)
        norm = np.linalg.norm(d)
        if norm < 1e-12:
            continue
        directions.append(d / norm)
    return directions
