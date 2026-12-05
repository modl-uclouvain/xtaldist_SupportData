"""
``xtaldist.jax`` -- a differentiable (JAX) implementation of the AMD descriptor
and the extended representation, with a gradient-based / basin-hopping inversion
driver.

This subpackage is optional and requires JAX (``pip install "xtaldist[jax]"`` or
``pip install "jax[cpu]"``). The base ``xtaldist`` package does not import it, so
JAX is only needed when you explicitly ``import xtaldist.jax``.

Quick start
-----------
    import xtaldist.jax as xj
    xj.enable_x64()                        # recommended: float64 gradients

    frac, cell, site_emb = xj.arrays_from_structure(structure)
    rep_fn = xj.make_rep(k=40, w_chem=0.0)  # -> jitted rep_fn(frac, cell)
    R = rep_fn(frac, cell)                 # differentiable representation R

    # invert a target representation back to a structure
    res = xj.reconstruct(rep_fn, R_target, n=len(frac))
    frac_hat, cell_hat = xj.params_to_frac_cell(res.x, len(frac))
"""
from __future__ import annotations

from .descriptor import make_shifts, amd, lattice_amd, rep, make_rep
from .bridge import arrays_from_structure, structure_from_arrays
from ..lattice import recover_lattice, recover_lattice_from_rep  # env-agnostic (numpy/scipy)
from .invert import (
    params_to_frac_cell,
    frac_cell_to_params,
    make_loss,
    local_invert,
    basin_hopping_invert,
    reconstruct,
    polish_motif,
    decode_occupancy,
)

__all__ = [
    "enable_x64",
    # descriptors
    "make_shifts",
    "amd",
    "lattice_amd",
    "rep",
    "make_rep",
    # pymatgen bridge
    "arrays_from_structure",
    "structure_from_arrays",
    # lattice recovery (Stage 1 of a two-stage decode)
    "recover_lattice",
    "recover_lattice_from_rep",
    # inversion
    "params_to_frac_cell",
    "frac_cell_to_params",
    "make_loss",
    "local_invert",
    "basin_hopping_invert",
    "reconstruct",
    "polish_motif",
    "decode_occupancy",
]


def enable_x64() -> None:
    """Enable JAX double precision (float64) globally. Recommended before
    building descriptors so that gradients and the inversion driver are accurate;
    JAX defaults to float32. Must be called early (before arrays are created)."""
    import jax
    jax.config.update("jax_enable_x64", True)
