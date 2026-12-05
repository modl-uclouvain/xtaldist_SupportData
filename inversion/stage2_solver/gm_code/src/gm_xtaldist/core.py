"""
Top-level interface for crystal structure distance computation.

The distance is the scale-aware metric of the paper (Sec. 3.3),

    D_{λ,μ}(A, B) = sqrt( μ·(a0_A − a0_B)²  +  ‖ AMD_λ^A/a0_A − AMD_λ^B/a0_B ‖² ),

which splits each structure into

    a0        : the length scale = AMD(1), the average nearest-neighbour
                distance (always purely geometric, so it stays a physical length),
    AMD_λ/a0  : the dimensionless *shape* descriptor (scale-free geometry+chemistry).

Two weights act at different levels:

    λ = w_chem ∈ [0, 1]   inside the descriptor (chemistry vs. geometry in the
                          neighbour ordering; augmented distance
                          d_w = √((1−w)|Δr|² + w|Δe|²)),
    μ ≥ 0                 outside the descriptor (length-scale vs. shape).

Setting μ = 0 yields a distance invariant to isotropic rescaling (NaCl vs. KCl
→ 0). Because a0 is a length (Å) and the shape term is dimensionless, μ carries
units of Å⁻².

The shape difference is measured with an L2 norm by default (as written in the
paper); pass ``norm="linf"`` to recover the sup-norm of the AMD literature. The
scale term is always combined Euclidean-style under the outer square root.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from pymatgen.core import Structure

from .amd import compute_amd, shape_distance
from .augmented import build_augmented
from .embeddings import Embedding, load_embeddings
from .io import standardize, structure_site_embeddings


def amd_vector(
    structure: Structure,
    k: int = 100,
    *,
    lam: float | None = None,
    w_chem: float = 0.0,
    embedding: Embedding = Embedding.PETTIFOR,
    **embedding_kwargs: Any,
) -> np.ndarray:
    """The raw (un-normalised) augmented AMD vector of a crystal.

    A convenience wrapper around ``build_augmented`` + ``compute_amd`` that
    returns the length-``k`` augmented AMD directly from a ``Structure``.

    Chemistry can be weighted either through the interpolated weight
    ``w_chem`` ∈ [0, 1] (the library convention) or through the additive
    weight ``lam`` = λ ≥ 0 of the paper; when ``lam`` is given it overrides
    ``w_chem`` via w = λ / (1 + λ) (so λ ∈ {0, 0.5, 2} ↦ w ∈ {0, 1/3, 2/3}).

    This is the raw augmented AMD building block; the scale/shape representation
    R is assembled by ``representation_vector`` / ``structure_to_rep``. It is
    *not* the metric distance."""
    w = lam / (1.0 + lam) if lam is not None else w_chem
    emb_dict = load_embeddings(embedding, **embedding_kwargs)
    site_emb = structure_site_embeddings(structure, emb_dict)
    aug = build_augmented(structure.cart_coords, site_emb, w)
    return compute_amd(structure, aug, k, w_chem=w)


def _a0_and_shape(
    s: Structure,
    emb_dict: dict[str, np.ndarray],
    w_chem: float,
    k: int,
) -> tuple[float, np.ndarray]:
    """Return (a0, shape) for one structure, where a0 = AMD(1) is purely
    geometric and shape = AMD_λ(k) / a0 is the scale-free descriptor."""
    site_emb = structure_site_embeddings(s, emb_dict)

    # a0 = AMD(1): average nearest-neighbour distance, purely geometric (w=0)
    # so that it remains a physical length regardless of w_chem.
    aug_geom = build_augmented(s.cart_coords, site_emb, 0.0)
    a0 = float(compute_amd(s, aug_geom, 1, w_chem=0.0)[0])

    aug = build_augmented(s.cart_coords, site_emb, w_chem)
    amd = compute_amd(s, aug, k, w_chem=w_chem)
    return a0, amd / a0


def calculate_distance(
    structure1: Structure,
    structure2: Structure,
    *,
    embedding: Embedding = Embedding.SUBSTITUTION,
    w_chem: float = 0.5,
    mu: float = 1.0,
    k: int = 100,
    norm: str = "l2",
    standardize_cells: bool = True,
    **embedding_kwargs: Any,
) -> dict[str, Any]:
    """
    Scale-aware AMD distance D_{λ,μ} between two pymatgen Structures (Sec. 3.3).

        D = sqrt( μ·(a0_1 − a0_2)²  +  ‖ shape_1 − shape_2 ‖²_norm )

    with a0 = AMD(1) and shape = AMD_λ(k) / a0. Each site enters the augmented
    AMD as x_i = [ √(1−w)·r_i | √w·e_i ], where w = w_chem and e_i is the
    occupancy-weighted elemental embedding.

    Parameters
    ----------
    structure1, structure2 : pymatgen Structure objects
    embedding              : elemental embedding (PETTIFOR, SUBSTITUTION, MATTERVIAL)
    w_chem                 : chemical weight λ ∈ [0, 1] inside the descriptor
                             (0 = pure geometry, 1 = pure chemistry)
    mu                     : length-scale weight μ ≥ 0 outside the descriptor.
                             μ=0 → invariant to isotropic rescaling; larger μ
                             weights the a0 difference more (units Å⁻²).
    k                      : number of nearest neighbours for AMD
    norm                   : "l2" (paper default) or "linf" for the shape term
    standardize_cells      : reduce both structures to primitive standard cell first
    **embedding_kwargs     : forwarded to the embedding loader (e.g. descriptor=)

    Returns
    -------
    dict with keys:
        d_total : float, the scale-aware distance D_{λ,μ}
        a0_1, a0_2   : length scales (Å)
        shape1, shape2 : (k,) scale-free shape descriptors AMD_λ/a0
        structure1, structure2 : the (optionally standardized) structures
    """
    if mu < 0:
        raise ValueError(f"mu must be >= 0, got {mu}")
    emb_dict = load_embeddings(embedding, **embedding_kwargs)

    s1 = standardize(structure1) if standardize_cells else structure1
    s2 = standardize(structure2) if standardize_cells else structure2

    a0_1, shape1 = _a0_and_shape(s1, emb_dict, w_chem, k)
    a0_2, shape2 = _a0_and_shape(s2, emb_dict, w_chem, k)

    shape_term = shape_distance(shape1, shape2, norm=norm)
    d_total = float(np.sqrt(mu * (a0_1 - a0_2) ** 2 + shape_term ** 2))

    return {
        "d_total": d_total,
        "a0_1": a0_1,
        "a0_2": a0_2,
        "shape1": shape1,
        "shape2": shape2,
        "structure1": s1,
        "structure2": s2,
    }


def distance_matrix(
    structures: list[Structure],
    *,
    embedding: Embedding = Embedding.SUBSTITUTION,
    w_chem: float = 0.5,
    mu: float = 1.0,
    k: int = 100,
    norm: str = "l2",
    standardize_cells: bool = True,
    **embedding_kwargs: Any,
) -> np.ndarray:
    """
    Pairwise scale-aware AMD distance matrix D_{λ,μ} for a list of Structures.

    Parameters are as in ``calculate_distance``.

    Returns
    -------
    D : (n, n) symmetric matrix with D[i,j] = D_{λ,μ}(structures[i], structures[j])
    """
    if mu < 0:
        raise ValueError(f"mu must be >= 0, got {mu}")
    emb_dict = load_embeddings(embedding, **embedding_kwargs)

    structs = [standardize(s) if standardize_cells else s for s in structures]

    a0s: list[float] = []
    shapes: list[np.ndarray] = []
    for s in structs:
        a0, shape = _a0_and_shape(s, emb_dict, w_chem, k)
        a0s.append(a0)
        shapes.append(shape)

    n = len(structs)
    D = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            shape_term = shape_distance(shapes[i], shapes[j], norm=norm)
            d = float(np.sqrt(mu * (a0s[i] - a0s[j]) ** 2 + shape_term ** 2))
            D[i, j] = d
            D[j, i] = d

    return D
