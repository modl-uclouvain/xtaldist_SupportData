"""
Bridge between pymatgen ``Structure`` objects and the JAX arrays used by the
differentiable descriptors. This is the only part of ``xtaldist.jax`` that
touches pymatgen / the embedding loaders.
"""
from __future__ import annotations

from typing import Any

import numpy as np
from pymatgen.core import Structure, Lattice

from ..embeddings import Embedding, load_embeddings
from ..io import structure_site_embeddings

__all__ = ["arrays_from_structure", "structure_from_arrays"]


def arrays_from_structure(
    structure: Structure,
    embedding: Embedding = Embedding.PETTIFOR,
    **embedding_kwargs: Any,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(frac, cell, site_emb)`` for a pymatgen ``Structure``.

    ``site_emb`` is the per-site elemental embedding used by the augmented AMD
    when ``w_chem > 0``; pass it (or ignore it) to ``xtaldist.jax`` descriptors."""
    cell = np.array(structure.lattice.matrix, dtype=float)
    frac = np.mod(np.array(structure.frac_coords, dtype=float), 1.0)
    emb_dict = load_embeddings(embedding, **embedding_kwargs)
    site_emb = structure_site_embeddings(structure, emb_dict)
    return frac, cell, site_emb


def structure_from_arrays(frac, cell, species) -> Structure:
    """Build a pymatgen ``Structure`` from JAX/numpy ``frac`` and ``cell`` arrays
    and a list of element symbols (e.g. to inspect an inversion result)."""
    return Structure(
        Lattice(np.asarray(cell, dtype=float)),
        list(species),
        np.asarray(frac, dtype=float),
        coords_are_cartesian=False,
    )
