"""
Cross-parameter caching layer for the E6 JARVIS sweep.

Rationale
---------
For ``late_fusion`` and ``matrix_fingerprint``, the periodic-neighbour search
(``xtaldist.fusion._knearest_spatial`` / ``_knearest_spatial_completed``) is
completely independent of ``w_chem``, and only depends on the embedding
source through a cheap follow-up aggregation. The naive sweep (loop over
embedding source, then loop over w_chem, recomputing from scratch each time)
redoes the expensive periodic search ``len(embedding_sources) * len(w_chem_values)``
times per structure instead of once.

This module builds two cache layers:

1. ``StructureGeometryCache`` — computed once per structure, independent of
   embedding source, w_chem, fusion mode, and norm. Holds the spatially
   ordered neighbour shells, the purely-geometric AMD vector, and both
   characteristic length scales (a0, ellc).
2. ``StructureChemCache`` — computed once per (structure, embedding source),
   independent of w_chem. Holds ``amd_chem`` (late fusion) and the raw
   ``(G, C)`` matrix-fingerprint components.

Combining into the final w_chem/norm/char_length-swept distance matrices is
then a cheap vectorized step over the cached arrays (see
``jarvis_utils.distance_utils``).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Literal

import numpy as np
from pymatgen.core import Structure

logger = logging.getLogger(__name__)

CharLength = Literal["a0", "ellc"]


@dataclass
class StructureGeometryCache:
    """Per-structure, sweep-independent geometric quantities."""

    site_dists: list[np.ndarray]   # per-site sorted spatial distances (shell-completed)
    site_idx: list[list[int]]      # per-site neighbour indices, aligned with site_dists
    amd_geom: np.ndarray           # (k,) purely geometric AMD vector
    a0: float                      # AMD(1): mean nearest-neighbour spatial distance
    ellc: float                    # (V / n)^(1/3): mean-spacing characteristic length

    def scale(self, char_length: CharLength) -> float:
        if char_length == "a0":
            return self.a0
        elif char_length == "ellc":
            return self.ellc
        raise ValueError(f"Unknown char_length: {char_length!r}")


@dataclass
class StructureChemCache:
    """Per-(structure, embedding-source), w_chem-independent chemical quantities."""

    amd_chem: np.ndarray   # (k,) late-fusion chemical AMD, spatially ordered
    G: np.ndarray           # (k, 1) raw matrix-fingerprint geometry column
    C: np.ndarray           # (k, d) raw matrix-fingerprint chemistry columns


def compute_geometry_cache(structure: Structure, k_amd: int = 50, tol: float = 1e-3) -> StructureGeometryCache:
    """
    Run the periodic-neighbour search exactly once for a structure and derive
    every geometry-only quantity needed across the whole (w_chem, fusion,
    norm, char_length) sweep grid for late_fusion / matrix_fingerprint.
    """
    from xtaldist.fusion import _knearest_spatial_completed

    site_dists, site_idx = _knearest_spatial_completed(structure, k_amd, tol=tol)

    m = len(structure)
    geom_rows = np.zeros((m, k_amd))
    for i in range(m):
        geom_rows[i] = site_dists[i][:k_amd]
    amd_geom = geom_rows.mean(axis=0)

    a0 = float(amd_geom[0])
    n = m
    volume = structure.volume
    ellc = float((volume / n) ** (1.0 / 3.0))

    return StructureGeometryCache(
        site_dists=site_dists,
        site_idx=site_idx,
        amd_geom=amd_geom,
        a0=a0,
        ellc=ellc,
    )


def compute_chem_cache(
    structure: Structure,
    site_emb: np.ndarray,
    geometry: StructureGeometryCache,
    k_amd: int = 50,
    tol: float = 1e-3,
) -> StructureChemCache:
    """
    Given a precomputed ``StructureGeometryCache`` (spatial shells already
    found), compute the embedding-dependent, w_chem-independent chemical
    components: the late-fusion ``amd_chem`` vector and the raw
    matrix-fingerprint ``(G, C)`` components. No periodic-neighbour search is
    re-run here — everything is derived from ``geometry.site_dists`` /
    ``geometry.site_idx``.
    """
    m = len(structure)
    _, d = site_emb.shape

    chem_rows = np.zeros((m, k_amd))
    G = np.zeros((k_amd, 1))
    C = np.zeros((k_amd, d))

    for i in range(m):
        dist_i = geometry.site_dists[i]
        idx_i = geometry.site_idx[i]
        n_shell = len(dist_i)

        raw_chem = np.array(
            [np.linalg.norm(site_emb[j] - site_emb[i]) for j in idx_i],
            dtype=np.float64,
        )

        # Multiplicity-average chemical distances within equidistant shells
        # (mirrors xtaldist.fusion.compute_amd_late_fusion's shell-averaging).
        avg_chem = raw_chem.copy()
        start = 0
        for s in range(1, n_shell + 1):
            if s == n_shell or (dist_i[s] - dist_i[start]) > tol:
                avg_chem[start:s] = raw_chem[start:s].mean()
                start = s

        chem_rows[i] = avg_chem[:k_amd]

        # Matrix-fingerprint raw accumulation (geometry column reuses dist_i;
        # chemistry columns use the un-averaged per-neighbour embedding,
        # matching xtaldist.fusion.compute_amd_matrix_fingerprint_raw).
        for shell, j in enumerate(idx_i[:k_amd]):
            G[shell, 0] += dist_i[shell]
            C[shell] += site_emb[j]

    amd_chem = chem_rows.mean(axis=0)
    G /= m
    C /= m

    return StructureChemCache(amd_chem=amd_chem, G=G, C=C)


def recommended_alpha_values(
    embedding: dict[str, np.ndarray],
    multipliers: tuple[float, ...] = (0.25, 0.5, 1.0, 2.0, 4.0),
) -> list[float]:
    """
    Scale-appropriate alpha grid for the cross_term fusion mode
    (d_cross = d_spatial * exp(alpha * d_chem)), derived from the actual
    magnitude of pairwise distances in a given embedding dictionary.

    A single fixed alpha grid (e.g. [0.1, 0.5, 1, 2, 5]) is only sensible
    for embeddings normalised to O(1) scale (e.g. Pettifor in [0,1]). Raw,
    un-normalised embeddings (e.g. 832-D MatterVial) can have pairwise
    distances of O(10), for which alpha=5 gives exponents that saturate
    xtaldist.fusion's overflow cap (50) and make the neighbour search
    degenerate. This computes alpha values so that
    ``alpha * typical_d_chem`` lands in a comparable, moderate range
    (~[0.25, 4]) regardless of the embedding's raw scale/dimensionality --
    consistent with the ``alpha ~ 1/sqrt(d)`` guidance in
    ``xtaldist.fusion._knearest_cross_term``'s overflow warning, but
    calibrated empirically rather than from dimensionality alone.
    """
    from scipy.spatial.distance import pdist

    vectors = np.stack(list(embedding.values()))
    if len(vectors) < 2:
        return list(multipliers)  # degenerate embedding, fall back to raw multipliers

    pairwise = pdist(vectors, metric="euclidean")
    pairwise = pairwise[pairwise > 0]
    typical_scale = float(np.median(pairwise)) if len(pairwise) else 1.0
    if typical_scale <= 0:
        typical_scale = 1.0

    return [float(m / typical_scale) for m in multipliers]


def normalize_amd(amd: np.ndarray, scale: float) -> np.ndarray:
    """Divide an AMD vector by a characteristic length (a0 or ellc)."""
    if scale <= 0:
        raise ValueError(f"Non-positive characteristic length: {scale}")
    return amd / scale


# ─────────────────────────────────────────────────────────────────────────────
# Tier 3 caching: early_fusion / cross_term
# ─────────────────────────────────────────────────────────────────────────────
#
# Unlike late_fusion / matrix_fingerprint, the neighbour *ordering* for
# early_fusion (d_aug = sqrt((1-lambda)|dr|^2 + lambda|de|^2)) and cross_term
# (d_cross = |dr| * exp(alpha*|de|)) depends on lambda/alpha, so a single
# fixed-size neighbour list cannot serve every sweep value exactly by
# construction. However, both distances satisfy a monotonic lower bound in
# the purely spatial distance:
#
#   early_fusion:  d_aug   >= sqrt(1-lambda) * d_spatial   (lambda in [0,1))
#   cross_term:    d_cross >= d_spatial                    (alpha >= 0)
#
# so any candidate excluded from a geometric buffer of radius R (i.e.
# d_spatial > R) satisfies d_aug/d_cross > threshold(R), which lets us
# VERIFY, after combining lambda/alpha with the SAME cached geometric
# buffer, whether the result is provably correct (no excluded candidate
# could have beaten the selected top-k). When verification fails for a
# structure, the caller should fall back to the exact (slow) recomputation
# for that one (structure, lambda/alpha) pair -- this is expected to be rare
# if the buffer is generous (e.g. 3-4x k_amd).


@dataclass
class StructureCandidateBuffer:
    """
    Per-structure geometric candidate buffer for the early_fusion/cross_term
    Tier 3 cache: the ``k_buffer`` nearest periodic neighbours by pure
    spatial distance, independent of lambda/alpha/embedding source.
    """

    site_dists: np.ndarray        # (m, k_buffer) sorted spatial distances
    site_idx: np.ndarray          # (m, k_buffer) neighbour indices (int)
    max_reached: np.ndarray       # (m,) the k_buffer-th (largest cached) spatial distance per site


def compute_candidate_buffer(structure: Structure, k_buffer: int) -> StructureCandidateBuffer:
    """Build the shared geometric candidate buffer used by both early_fusion
    and cross_term Tier 3 caching. ``k_buffer`` should be a generous multiple
    (e.g. 3-4x) of the AMD order ``k_amd`` actually needed downstream."""
    from xtaldist.fusion import _knearest_spatial

    site_dists, site_idx_list = _knearest_spatial(structure, k_buffer)
    site_idx = np.array(site_idx_list, dtype=np.int64)
    max_reached = site_dists[:, -1].copy()
    return StructureCandidateBuffer(site_dists=site_dists, site_idx=site_idx, max_reached=max_reached)


def combine_cross_term_from_buffer(
    buffer: StructureCandidateBuffer,
    site_emb: np.ndarray,
    alpha: float,
    k_amd: int,
) -> tuple[np.ndarray | None, bool]:
    """
    Combine a cached candidate buffer into the cross_term AMD vector for a
    given alpha, without re-running the periodic neighbour search.

    Returns:
        (amd_cross or None, is_verified). ``is_verified`` is True iff the
        pruning bound guarantees no candidate outside the buffer could have
        beaten the selected top-k for EVERY site (i.e. the result is exactly
        equal to the uncached ``compute_amd_cross_term``). If False, the
        caller should fall back to an exact recompute for this structure.
    """
    m, k_buffer = buffer.site_dists.shape
    if k_amd > k_buffer:
        return None, False

    d_chem = np.linalg.norm(
        site_emb[buffer.site_idx] - site_emb[:, None, :], axis=2
    )  # (m, k_buffer)
    d_cross = buffer.site_dists * np.exp(np.clip(alpha * d_chem, None, 50.0))

    sorted_d = np.sort(d_cross, axis=1)[:, :k_amd]
    kth = sorted_d[:, -1]
    verified = bool(np.all(kth <= buffer.max_reached))

    amd_cross = sorted_d.mean(axis=0)
    return amd_cross, verified


def combine_early_fusion_from_buffer(
    buffer: StructureCandidateBuffer,
    site_emb: np.ndarray,
    w_chem: float,
    k_amd: int,
) -> tuple[np.ndarray | None, bool]:
    """
    Combine a cached candidate buffer into the early_fusion AMD vector for a
    given w_chem < 1, without re-running the periodic neighbour search.
    Callers should handle w_chem == 1.0 separately (see module docstring --
    the spatial pruning bound is vacuous at w_chem=1 but the exact algorithm
    is cheap there anyway).

    Returns:
        (amd_aug or None, is_verified) -- semantics match
        ``combine_cross_term_from_buffer``.
    """
    m, k_buffer = buffer.site_dists.shape
    if k_amd > k_buffer or w_chem >= 1.0:
        return None, False

    d_chem_sq = np.sum(
        (site_emb[buffer.site_idx] - site_emb[:, None, :]) ** 2, axis=2
    )  # (m, k_buffer)
    d_spatial_sq = buffer.site_dists ** 2
    d_aug = np.sqrt((1.0 - w_chem) * d_spatial_sq + w_chem * d_chem_sq)

    sorted_d = np.sort(d_aug, axis=1)[:, :k_amd]
    kth = sorted_d[:, -1]
    threshold = np.sqrt(1.0 - w_chem) * buffer.max_reached
    verified = bool(np.all(kth <= threshold))

    amd_aug = sorted_d.mean(axis=0)
    return amd_aug, verified
