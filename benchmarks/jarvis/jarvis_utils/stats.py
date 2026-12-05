"""
Statistics utilities for the E6 locked-10K benchmark arena:
bootstrap confidence intervals over structure subsamples, and paired
Wilcoxon signed-rank tests for method-vs-method comparisons.
"""

from __future__ import annotations

import logging
from typing import Callable

import numpy as np
from scipy.stats import wilcoxon

logger = logging.getLogger(__name__)


def bootstrap_ci(
    metric_fn: Callable[[np.ndarray], float],
    distance_matrix: np.ndarray,
    n_boot: int = 1000,
    ci: float = 0.95,
    seed: int = 0,
    sample_frac: float = 1.0,
) -> tuple[float, float, float]:
    """
    Bootstrap confidence interval for a scalar metric computed over
    structure subsamples of a (locked) distance matrix.

    ``metric_fn`` takes an array of row-indices (into ``distance_matrix``)
    and returns a scalar (e.g. a wrapper around ``knn_regression_error`` or
    ``morans_i`` that subsets both the distance matrix and the property
    vector to those indices before computing the metric).

    Returns:
        (point_estimate, ci_lower, ci_upper)
    """
    rng = np.random.default_rng(seed)
    n = distance_matrix.shape[0]
    sample_size = max(2, int(round(n * sample_frac)))

    point_estimate = metric_fn(np.arange(n))

    boot_values = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.choice(n, size=sample_size, replace=True)
        try:
            boot_values[b] = metric_fn(idx)
        except Exception as e:
            logger.warning(f"bootstrap_ci: iteration {b} failed ({e}); using NaN")
            boot_values[b] = np.nan

    boot_values = boot_values[~np.isnan(boot_values)]
    if len(boot_values) == 0:
        return point_estimate, np.nan, np.nan

    alpha = 1.0 - ci
    lower = float(np.percentile(boot_values, 100 * alpha / 2))
    upper = float(np.percentile(boot_values, 100 * (1 - alpha / 2)))
    return float(point_estimate), lower, upper


def paired_wilcoxon(
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    alternative: str = "two-sided",
) -> tuple[float, float]:
    """
    Paired Wilcoxon signed-rank test between two arrays of per-structure (or
    per-property) scores computed on the SAME locked subset / same items, in
    the same order (e.g. per-structure squared KNN residuals for method A vs
    method B). Returns (statistic, p_value).

    NaNs are dropped pairwise (a row is excluded if either score is NaN).
    """
    scores_a = np.asarray(scores_a, dtype=np.float64)
    scores_b = np.asarray(scores_b, dtype=np.float64)
    if scores_a.shape != scores_b.shape:
        raise ValueError(f"Shape mismatch: {scores_a.shape} vs {scores_b.shape}")

    valid = ~(np.isnan(scores_a) | np.isnan(scores_b))
    a, b = scores_a[valid], scores_b[valid]
    if len(a) < 10:
        logger.warning(f"paired_wilcoxon: only {len(a)} valid paired samples; result may be unreliable")
    if len(a) == 0 or np.allclose(a, b):
        return np.nan, np.nan

    try:
        result = wilcoxon(a, b, alternative=alternative, zero_method="wilcox")
    except ValueError as e:
        logger.warning(f"paired_wilcoxon failed ({e}); returning NaN")
        return np.nan, np.nan
    return float(result.statistic), float(result.pvalue)


def per_structure_knn_residuals(
    distance_matrix: np.ndarray,
    properties: np.ndarray,
    k: int = 10,
) -> np.ndarray:
    """
    Per-structure absolute KNN-regression residual, suitable as the paired
    sample fed into ``paired_wilcoxon`` when comparing two methods on the
    identical locked structure ordering.
    """
    from xtaldist.evaluation.local_metrics import _get_k_nearest_neighbors  # jarvis_utils.local_metrics was removed as a duplicate

    n = distance_matrix.shape[0]
    valid_mask = ~np.isnan(properties)
    residuals = np.full(n, np.nan)

    valid_idx = np.where(valid_mask)[0]
    if len(valid_idx) < k + 2:
        return residuals

    sub_matrix = distance_matrix[np.ix_(valid_idx, valid_idx)]
    neighbor_idx = _get_k_nearest_neighbors(sub_matrix, k)  # indices into valid_idx

    y = properties[valid_idx]
    preds = y[neighbor_idx].mean(axis=1)
    res = np.abs(preds - y)
    residuals[valid_idx] = res
    return residuals
