"""Optimal-transport scoring utilities (TNovD / CFTD), featurizer-agnostic.

Faithful numpy/POT port of the BAM implementations
(external/TransportNoveltyDistance, external/cftd), operating on cost
matrices instead of torch feature tensors so that any ground metric —
Euclidean-on-features or the exact R metric — plugs in identically.

One deliberate fix vs the reference implementation: when the calibration
set equals the training set, 1-NN excludes the self-match (their code
keeps the zero self-distance, which trivialises the memorization rule).
"""

from __future__ import annotations

import numpy as np
import ot


def pairwise_euclidean(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """(n_a, n_b) Euclidean cost matrix."""
    return np.sqrt(
        np.maximum(
            (a * a).sum(1)[:, None] + (b * b).sum(1)[None, :] - 2.0 * (a @ b.T),
            0.0,
        )
    )


def ot_plan(cost: np.ndarray, num_iter_max: int = 10_000_000) -> np.ndarray:
    """Uniform-weight OT coupling via the exact (Hungarian) solver."""
    n, m = cost.shape
    a = np.full(n, 1.0 / n)
    b = np.full(m, 1.0 / m)
    return ot.emd(a, b, np.asarray(cost, float), numItermax=num_iter_max)


def tnovd(cost: np.ndarray, pi: np.ndarray, tau: float, m_weight: float):
    """TNovD = sum pi * [ (d - tau)_+  +  M * (tau - d)_+ ].

    Returns (total, quality, memorization).
    """
    qual = float(np.sum(pi * np.maximum(cost - tau, 0.0)))
    mem = float(np.sum(pi * np.maximum(tau - cost, 0.0))) * m_weight
    return qual + mem, qual, mem


def cftd(
    cost_id: np.ndarray,
    cost_mace: np.ndarray,
    pi: np.ndarray,
    tau_mem: float,
    tau_qual: float,
    m_weight: float,
):
    """CFTD = sum pi * [ M*ReLU(tau_mem - C_id) + ReLU(C_mace - tau_qual) ].

    The coupling ``pi`` is computed on the averaged cost
    0.5*cost_id + 0.5*cost_mace by the caller.
    Returns (total, quality, memorization).
    """
    mem = float(np.sum(pi * np.maximum(tau_mem - cost_id, 0.0))) * m_weight
    qual = float(np.sum(pi * np.maximum(cost_mace - tau_qual, 0.0)))
    return qual + mem, qual, mem


def calibrate_tau(query_feats: np.ndarray | None,
                  ref_feats: np.ndarray | None,
                  n_steps: int = 500,
                  cost_matrix: np.ndarray | None = None):
    """Memorization threshold via the diffusion d2/9 rule.

    For each query point, the rule flags it "memorized" when
    d1^2 <= d2^2/9 over its 1- and 2-NN in ref. tau is the 1-NN threshold
    best predicting that label (grid search, mean absolute error).
    Pass either (query_feats, ref_feats) or a ready ``cost_matrix``
    (query x ref). When query and ref are the same array the self-match
    is excluded.

    NOTE: the rule is density-fragile — on dense reference sets no
    threshold separates, and it degenerates to tau ~= 0 (memorization
    term disabled). calibrate_goldilocks is the robust alternative.
    """
    if cost_matrix is not None:
        d = np.asarray(cost_matrix, float)
        same = d.shape[0] == d.shape[1] and np.allclose(np.diag(d), 0.0)
    else:
        same = query_feats is ref_feats or (
            query_feats.shape == ref_feats.shape
            and np.allclose(query_feats, ref_feats))
        d = pairwise_euclidean(query_feats, ref_feats)
    if same:
        np.fill_diagonal(d, np.inf)
    nn = np.partition(d, 2, axis=1)[:, :2]
    d1, d2 = nn[:, 0], nn[:, 1]
    y_true = (d1**2 <= (d2**2 / 9.0)).astype(float)
    best_tau, best_err = 0.0, np.inf
    for t in np.linspace(0.0, float(np.max(d1)), n_steps):
        err = np.mean(np.abs((d1 <= t).astype(float) - y_true))
        if err < best_err:
            best_err, best_tau = err, t
    return float(best_tau)


def calibrate_m(feats_a: np.ndarray, feats_b: np.ndarray, tau: float) -> float:
    """Equilibrium weight: M = P(coupled distance > tau) / P(<= tau),
    computed on the split-half OT coupling of the training set."""
    cost = pairwise_euclidean(feats_a, feats_b)
    pi = ot_plan(cost)
    p_close = float(pi[cost <= tau].sum())
    p_far = float(pi[cost > tau].sum())
    return p_far / max(p_close, 1e-8)


def calibrate_goldilocks(
    query_cost: np.ndarray,
    ref_feats_a: np.ndarray | None = None,
    ref_feats_b: np.ndarray | None = None,
    cost_ab: np.ndarray | None = None,
    beta: float = 0.6,
) -> tuple[float, float]:
    """CFTD-style calibration: tau = weighted q_{tail} of the *coupled*
    query->ref distances (tail = (1-beta)/2), then M = p_far/p_close on
    a reference-side self-coupling (split halves, or a supplied cost).

    Unlike the d2/9 rule this never degenerates to tau=0 and M stays
    O(1): by construction ~tail of query mass couples below tau.
    ``query_cost`` is (n_query, n_ref); ``cost_ab`` the split-half
    reference cost for M (falls back to ref_feats pair)."""
    pi = ot_plan(query_cost)
    tail = 0.5 * (1.0 - beta)
    tau = weighted_quantile(query_cost, pi, tail)
    if cost_ab is None:
        cost_ab = pairwise_euclidean(ref_feats_a, ref_feats_b)
    pi_ab = ot_plan(cost_ab)
    p_close = float(pi_ab[cost_ab <= tau].sum())
    p_far = float(pi_ab[cost_ab > tau].sum())
    return float(tau), p_far / max(p_close, 1e-8)


def weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    """Weighted quantile over a cost matrix with coupling weights —
    exact port of the CFTD convention: zero-weight entries dropped,
    step-function CDF (first index where cumulative weight >= q)."""
    v = np.asarray(values).ravel()
    w = np.asarray(weights).ravel()
    keep = w > 0
    v, w = v[keep], w[keep]
    order = np.argsort(v)
    v, w = v[order], w[order]
    cdf = np.cumsum(w)
    cdf /= cdf[-1]
    idx = int(np.searchsorted(cdf, q))
    return float(v[min(idx, len(v) - 1)])


def calibrate_tau_qual(
    cost: np.ndarray, pi: np.ndarray, frac_penalized: float
) -> float:
    """CFTD quality threshold: the quantile of *coupled* cost at which
    ``frac_penalized`` of transported mass sits above the threshold —
    i.e. tau_qual such that sum pi[cost > tau_qual] = frac_penalized."""
    order = np.argsort(cost, axis=None)[::-1]  # descending cost
    cflat, pflat = cost.ravel()[order], pi.ravel()[order]
    cum = np.cumsum(pflat)
    j = int(np.searchsorted(cum, frac_penalized))
    return float(cflat[min(j, len(cflat) - 1)])


def w2_sinkhorn(a: np.ndarray, b: np.ndarray, reg: float = 0.1) -> float:
    """Entropic 2-Wasserstein distance between feature clouds."""
    n, m = len(a), len(b)
    cost = pairwise_euclidean(a, b) ** 2
    pi = ot.sinkhorn(np.full(n, 1 / n), np.full(m, 1 / m), cost, reg)
    return float(np.sqrt(np.sum(pi * cost)))


def mmd_squared(a: np.ndarray, b: np.ndarray, sigma: float | None = None) -> float:
    """MMD^2 with an RBF kernel (median heuristic)."""
    aa, bb, ab = pairwise_euclidean(a, a), pairwise_euclidean(b, b), pairwise_euclidean(a, b)
    if sigma is None:
        sigma = float(np.median(ab[ab > 0])) or 1.0
    k = lambda d: np.exp(-(d**2) / (2 * sigma**2))
    return float(k(aa).mean() + k(bb).mean() - 2 * k(ab).mean())
