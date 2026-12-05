"""Farthest-point sampling on a descriptor matrix (ecumetric-style coresets)."""

from __future__ import annotations

import numpy as np


def fps_order(feats: np.ndarray, n_select: int, seed: int = 0,
              start_idx: int | None = None, metric: str = "eucl"):
    """Greedy FPS ordering.

    Returns (order, pick_dist) where ``order`` lists selected row indices
    in selection order and ``pick_dist[t]`` is the distance of pick t to
    the previously selected set (= the new coverage radius at that level).
    ``metric`` is ``"eucl"`` (L2) or ``"cheb"`` (L_inf); apply coordinate
    weights to ``feats`` beforehand for weighted Chebyshev variants.
    """
    feats = np.asarray(feats, float)
    if metric == "eucl":
        def dfun(x):
            return np.sqrt(((feats - x) ** 2).sum(1))
    elif metric == "cheb":
        def dfun(x):
            return np.abs(feats - x).max(1)
    else:
        raise ValueError(f"unknown fps metric {metric!r}")
    n = len(feats)
    first = int(start_idx if start_idx is not None
                else np.random.default_rng(seed).integers(n))
    order = [first]
    # distance of every point to the selected set
    d_sel = dfun(feats[first])
    pick_dist = [0.0]
    for _ in range(1, min(n_select, n)):
        nxt = int(np.argmax(d_sel))
        order.append(nxt)
        pick_dist.append(float(d_sel[nxt]))
        np.minimum(d_sel, dfun(feats[nxt]), out=d_sel)
    return order, pick_dist


def coverage_at_levels(order: list[int], pick_dist: list[float],
                       levels: list[int]) -> dict[int, dict]:
    """Coverage radius + separation for power-of-two prefix levels."""
    out = {}
    for k in levels:
        if k <= len(order):
            sel = order[:k]
            out[k] = {
                "coverage": float(pick_dist[k - 1]) if k - 1 < len(pick_dist) else 0.0,
                "n": k,
                "sel": sel,
            }
    return out
