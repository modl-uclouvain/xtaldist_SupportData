"""Statistics helpers: correlations+CI, ROC-AUC, GFRE/LFRE, kNN nMAE."""

from __future__ import annotations

import numpy as np
from scipy import stats as sstats
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import KNeighborsRegressor


def corr_with_ci(x: np.ndarray, y: np.ndarray, n_boot: int = 1000,
                 frac: float = 0.3, seed: int = 42) -> dict:
    """Pearson r (+p), Spearman rho, m-out-of-n bootstrap 95% CI for r —
    same conventions as the T5 benchmarks."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    if len(x) < 3 or np.std(x) == 0.0 or np.std(y) == 0.0:
        return {
            "pearson_r": 0.0, "pearson_p": 1.0, "spearman_rho": 0.0,
            "bootstrap_ci_95": [0.0, 0.0], "spearman_ci_95": [0.0, 0.0],
            "n": int(len(x)),
        }
    r, p = sstats.pearsonr(x, y)
    rho = sstats.spearmanr(x, y).statistic
    rng = np.random.default_rng(seed)
    m = max(8, int(frac * len(x)))
    boots, boots_rho = [], []
    for _ in range(n_boot):
        idx = rng.choice(len(x), m, replace=False)
        boots.append(sstats.pearsonr(x[idx], y[idx])[0])
        boots_rho.append(sstats.spearmanr(x[idx], y[idx]).statistic)
    return {
        "pearson_r": float(r), "pearson_p": float(p),
        "spearman_rho": float(rho),
        "bootstrap_ci_95": [float(np.percentile(boots, 2.5)),
                            float(np.percentile(boots, 97.5))],
        "spearman_ci_95": [float(np.percentile(boots_rho, 2.5)),
                           float(np.percentile(boots_rho, 97.5))],
        "n": int(len(x)),
    }


def nn_distance(query: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """1-NN Euclidean distance of each query row to the reference set."""
    d2 = ((query * query).sum(1)[:, None]
          + (ref * ref).sum(1)[None, :]
          - 2.0 * (query @ ref.T))
    return np.sqrt(np.maximum(d2.min(1), 0.0))


def memorization_auc(d_novel: np.ndarray, d_equiv: np.ndarray) -> dict:
    """AUC of the 1-NN distance for separating novel vs equivalent
    (leaked/augmented) queries. Positive class = novel (higher
    distance); AUC 1.0 = perfect memorisation detection."""
    y = np.concatenate([np.ones(len(d_novel)), np.zeros(len(d_equiv))])
    s = np.concatenate([d_novel, d_equiv])
    return {"auc": float(roc_auc_score(y, s)),
            "median_novel": float(np.median(d_novel)),
            "median_equiv": float(np.median(d_equiv))}


def gfre(source: np.ndarray, target: np.ndarray, alpha: float = 1e-4) -> float:
    """Global feature reconstruction error: ridge regression target ~ source
    on a 50/50 split, RMSE normalised by target std (same role as the
    ecumetric paper's GFRE)."""
    n = len(source)
    idx = np.random.default_rng(0).permutation(n)
    tr, te = idx[: n // 2], idx[n // 2:]
    reg = Ridge(alpha=alpha).fit(source[tr], target[tr])
    pred = reg.predict(source[te])
    rmse = np.sqrt(np.mean((pred - target[te]) ** 2))
    return float(rmse / (target[te].std() + 1e-12))


def knn_nmae(feats: np.ndarray, y: np.ndarray, k: int = 10) -> float:
    """kNN-regression MAE normalised by target std (E6 nMAE convention)."""
    n = len(feats)
    idx = np.random.default_rng(0).permutation(n)
    tr, te = idx[: n // 2], idx[n // 2:]
    reg = KNeighborsRegressor(n_neighbors=k).fit(feats[tr], y[tr])
    return float(np.mean(np.abs(reg.predict(feats[te]) - y[te]))
                 / (y[te].std() + 1e-12))
