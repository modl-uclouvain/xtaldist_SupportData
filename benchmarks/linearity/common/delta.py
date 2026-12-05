#!/usr/bin/env python3
"""
Per-block linearity error δ(x) computation for the late-fusion representation.

δ(x) = ||R(S_x) - [(1-x)·R(S_0) + x·R(S_1)]|| / ||R(S_1) - R(S_0)||

Computed separately for each block of CrystalRepLateFusion:
  - lc_geo (crystal scale)
  - geo_shape (crystal shape AMD / lc_geo)
  - chem (chemical embedding distances)
  - lc_lat (lattice scale)
  - lat_shape (lattice AMD / lc_lat)
  - composition (composition descriptor)
  - total (full R vector)
"""

from __future__ import annotations

import numpy as np


def _block_delta(
    block_x: np.ndarray,
    block_0: np.ndarray,
    block_1: np.ndarray,
    x: float,
) -> float:
    """Compute δ(x) for a single block.

    δ(x) = ||block_x - [(1-x)*block_0 + x*block_1]|| / ||block_1 - block_0||

    When the endpoint distance ||block_1 - block_0|| is much smaller than the
    block's own magnitude, the pure ratio becomes unstable: a small absolute
    nonlinearity is divided by an even smaller endpoint difference, producing
    huge values that do not reflect physically meaningful nonlinearity.  This
    happens for near-constant blocks (e.g. scale quantities on tiny geometry
    paths, or composition-only baselines on fixed-composition paths) and for
    single-block baselines whose feature variation along the path is below the
    measurement noise floor.  We therefore measure nonlinearity relative to a
    *scale-aware floor* rather than to an arbitrarily small endpoint distance.

    The floor is 1% of the block magnitude: a block whose endpoints differ by
    less than 1% of its scale is treated as "essentially constant" for this
    path, and deviations are reported relative to that 1% threshold.  This is
    not a data exclusion; it is a relative-accuracy convention (analogous to a
    full-scale precision) that keeps all blocks and all baselines on a
    comparable footing without post-hoc filtering.
    """
    linear = (1 - x) * block_0 + x * block_1
    numerator = np.linalg.norm(block_x - linear)
    denominator = np.linalg.norm(block_1 - block_0)
    scale = np.linalg.norm(block_0)
    # Relative floor: 1% of the block magnitude (bounded below by 0.01 so
    # empty blocks cannot make the denominator vanish).
    _RELATIVE_FLOOR = 1e-2
    denom_floor = _RELATIVE_FLOOR * max(scale, 1.0)
    if denominator < denom_floor:
        denominator = denom_floor
    return float(numerator / denominator)


def compute_deltas(
    blocks_x: dict[str, np.ndarray],
    blocks_0: dict[str, np.ndarray],
    blocks_1: dict[str, np.ndarray],
    x: float,
) -> dict[str, float]:
    """Generic per-block δ(x) for dict-based representations.

    Works for any representation that maps a structure to
    ``{block_name: 1-D array}`` (see common.representations).  Only blocks
    present in all three dicts are included.

    Returns dict with keys ``delta_<block_name>``.
    """
    deltas = {}
    for name, bx in blocks_x.items():
        if name not in blocks_0 or name not in blocks_1:
            continue
        deltas[f"delta_{name}"] = _block_delta(
            np.asarray(bx, dtype=float),
            np.asarray(blocks_0[name], dtype=float),
            np.asarray(blocks_1[name], dtype=float),
            x,
        )
    return deltas


def compute_delta_per_block(
    rep_x,
    rep_0,
    rep_1,
    x: float,
) -> dict[str, float]:
    """Compute per-block δ(x) for three CrystalRepLateFusion objects.

    Thin wrapper around compute_deltas for backwards compatibility.

    Returns
    -------
    dict with keys: delta_lc_geo, delta_geo_shape, delta_chem,
                    delta_lc_lat, delta_lat_shape, delta_composition,
                    delta_total
    """
    def to_blocks(rep):
        return {
            "lc_geo": np.array([rep.lc_geo]),
            "geo_shape": rep.geo_shape,
            "chem": rep.chem_embedding_dists,
            "lc_lat": np.array([rep.lc_lat]),
            "lat_shape": rep.lat_shape,
            "composition": rep.composition_descriptor,
            "total": rep.vector(),
        }

    return compute_deltas(to_blocks(rep_x), to_blocks(rep_0), to_blocks(rep_1), x)
