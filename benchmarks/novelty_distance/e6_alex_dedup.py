"""E6 — Alexandria deduplication with R.

Featurizes the full Alex-MP-20 val split (67,521 structures) with
w_chem=0.5, lc scale, z-scores using MP20 training statistics, and
finds all pairs within τ* via a BallTree range query.  Audits a random
sample with StructureMatcher to report the false-merge rate.

τ* = 0.192 (mattergen, best F1 from D1 SM array).  Results are also
reported at 0.10, 0.15, 0.20, 0.25, 0.30 for reference.

Output: data/n6_dedup_alex_lc.json
Usage (xtaldist_env):
  python e6_alex_dedup.py --n-jobs 32
"""

from __future__ import annotations

import argparse
import json
import logging
import signal
import sys
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from scipy.spatial import cKDTree
from sklearn.neighbors import BallTree

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_HERE.parent.parent / "src"))

from ndutils.paths import DATA_DIR, STATIC_EMB_H5  # noqa: E402
from ndutils.rfeatures import load_static_embeddings, r_feature_matrix  # noqa: E402
from ndutils.structures import load_alex_mp20  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger("e6")

TAU_STAR = 0.192          # mattergen τ* (best F1 from D1)
TAU_SWEEP = [0.10, 0.15, 0.192, 0.20, 0.25, 0.30]
SM_AUDIT_N = 500          # pairs to audit below τ* and in (τ*, 1.5*τ*)
SM_TIMEOUT_S = 60
OUT = DATA_DIR / "n6_dedup_alex_lc.json"
FEAT_CACHE = DATA_DIR / "n4_cache_lc" / "alex_mp20_val_all.npz"
TRAIN_CACHE = DATA_DIR / "n9_cache" / "train_lc.npz"   # 107-dim, same as τ* calibration

# R_crys block: crystal scale + crystal shape, dims [0:51]
RCRYS_DIMS = slice(0, 51)


class _SMTimeout(BaseException):
    pass


def _sm_fit_timed(a, b, timeout=SM_TIMEOUT_S):
    from pymatgen.analysis.structure_matcher import StructureMatcher
    sm = StructureMatcher(ltol=0.2, stol=0.3, angle_tol=5)

    def _handler(signum, frame):
        raise _SMTimeout()

    old = signal.signal(signal.SIGALRM, _handler)
    signal.alarm(timeout)
    try:
        result = sm.fit(a, b)
        return 1 if result else 0
    except _SMTimeout:
        return -1
    except Exception:
        return -2
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)


def featurize_all(structs, emb, n_jobs):
    logger.info("Featurizing %d structures ...", len(structs))
    if FEAT_CACHE.exists():
        logger.info("Loading cached features from %s", FEAT_CACHE)
        d = np.load(FEAT_CACHE)
        feats, ok = d["feats"], d["ok"]
        if len(feats) == len(structs):
            return feats, ok
        logger.warning("Cache size mismatch (%d vs %d), refeaturizing",
                       len(feats), len(structs))
    feats = r_feature_matrix(structs, emb, k=50, w_chem=0.5, scale="lc",
                             n_jobs=n_jobs)
    ok = np.isfinite(feats).all(1)
    np.savez_compressed(FEAT_CACHE, feats=feats, ok=ok)
    logger.info("Featurized: %d ok / %d total", ok.sum(), len(structs))
    return feats, ok


def zscored(feats, mu, sd):
    return (feats - mu) / sd


def dedup_stats(z, tau):
    """Return (n_pairs, n_components, largest_component, pair_indices)."""
    tree = BallTree(z, metric="euclidean")
    ind = tree.query_radius(z, r=tau)
    # symmetric pairs (i < j only)
    pairs = set()
    for i, nbrs in enumerate(ind):
        for j in nbrs:
            if j > i:
                pairs.add((i, int(j)))
    pairs = list(pairs)
    if not pairs:
        return 0, 0, 0, pairs
    # connected components via union-find
    parent = list(range(len(z)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x, y):
        parent[find(x)] = find(y)

    for i, j in pairs:
        union(i, j)
    roots = {}
    for i in range(len(z)):
        r = find(i)
        roots.setdefault(r, 0)
        roots[r] += 1
    # only components of size >= 2
    comp_sizes = [v for v in roots.values() if v >= 2]
    return len(pairs), len(comp_sizes), max(comp_sizes) if comp_sizes else 0, pairs


def sm_audit(pairs_below, pairs_above, structs, rng):
    """Audit random samples; return (fp_rate_below, fp_rate_above)."""
    def _audit(pairs, label):
        if not pairs:
            return None, []
        idx = rng.choice(len(pairs), min(SM_AUDIT_N, len(pairs)), replace=False)
        sample = [pairs[i] for i in idx]
        results = []
        for k, (i, j) in enumerate(sample):
            if k % 50 == 0:
                logger.info("%s audit %d/%d", label, k, len(sample))
            r = _sm_fit_timed(structs[i], structs[j])
            results.append(int(r))
        n_timeout = results.count(-1)
        n_err = results.count(-2)
        n_match = results.count(1)
        n_nomatch = results.count(0)
        total_decided = n_match + n_nomatch
        fp_rate = n_nomatch / total_decided if total_decided > 0 else None
        return fp_rate, {"n_match": n_match, "n_nomatch": n_nomatch,
                         "n_timeout": n_timeout, "n_err": n_err,
                         "fp_rate": fp_rate}
    fp_b, stats_b = _audit(pairs_below, "below_tau")
    fp_a, stats_a = _audit(pairs_above, "above_tau")
    return stats_b, stats_a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-jobs", type=int, default=32)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--skip-audit", action="store_true",
                    help="Skip SM audit (faster, for debugging)")
    args = ap.parse_args()
    if OUT.exists():
        logger.warning("%s already exists; refusing to overwrite", OUT)
        sys.exit(0)

    rng = np.random.default_rng(args.seed)
    emb = load_static_embeddings(STATIC_EMB_H5)

    logger.info("Loading Alex-MP-20 val split ...")
    structs, labels = load_alex_mp20("val", n=None)
    mids = list(labels.index) if hasattr(labels, "index") else list(range(len(structs)))
    logger.info("Loaded %d structures", len(structs))

    feats, ok = featurize_all(structs, emb, args.n_jobs)

    # z-score using MP20 training statistics
    logger.info("Loading MP20 training features for z-score normalization ...")
    tr = np.load(TRAIN_CACHE)
    tr_feats, tr_ok = tr["rows"], tr["ok"]   # 107-dim, same as τ* calibration
    mu = np.nanmean(tr_feats[tr_ok], axis=0)
    sd = np.nanstd(tr_feats[tr_ok], axis=0) + 1e-12

    # restrict to valid structures
    keep = np.where(ok)[0]
    F = feats[keep]
    Z = zscored(F, mu, sd)
    structs_ok = [structs[i] for i in keep]
    logger.info("Valid structures: %d / %d", len(keep), len(structs))

    # R_crys: crystal scale + crystal shape (dims 0:51 of 107-dim vector)
    Z_crys = Z[:, RCRYS_DIMS]

    results = {
        "dataset": "alex_mp20_val",
        "n_total": len(structs),
        "n_valid": int(len(keep)),
        "tau_star": TAU_STAR,
        "tau_sweep": {},
        "sm_audit": None,
    }

    logger.info("Running BallTree dedup sweep ...")
    pairs_below_primary = []
    pairs_above_primary = []
    for tau in TAU_SWEEP:
        logger.info("  tau=%.3f (full R) ...", tau)
        n_pairs, n_comp, largest, pairs = dedup_stats(Z, tau)
        results["tau_sweep"][f"{tau:.3f}"] = {
            "metric": "full_R_eucl_z",
            "n_pairs": n_pairs,
            "n_components": n_comp,
            "largest_component": largest,
            "dedup_fraction": float(len(keep) - n_comp) / len(keep) if n_comp else 0.0,
        }
        logger.info("    tau=%.3f: %d pairs, %d groups, largest=%d",
                    tau, n_pairs, n_comp, largest)
        if abs(tau - TAU_STAR) < 1e-6:
            pairs_below_primary = pairs[:]

        # R_crys dedup at same tau
        n_pairs_c, n_comp_c, largest_c, _ = dedup_stats(Z_crys, tau)
        results["tau_sweep"][f"{tau:.3f}"]["r_crys"] = {
            "n_pairs": n_pairs_c, "n_components": n_comp_c,
            "largest_component": largest_c,
        }

    # pairs just above τ* for the SM audit
    tau_hi = 1.5 * TAU_STAR
    _, _, _, pairs_hi = dedup_stats(Z, tau_hi)
    pairs_above_primary = [(i, j) for i, j in pairs_hi
                           if (i, j) not in set(pairs_below_primary)
                           and (j, i) not in set(pairs_below_primary)]

    if not args.skip_audit:
        logger.info("SM audit: %d pairs below τ*, %d pairs just above",
                    len(pairs_below_primary), len(pairs_above_primary))
        stats_b, stats_a = sm_audit(pairs_below_primary, pairs_above_primary,
                                     structs_ok, rng)
        results["sm_audit"] = {
            "below_tau_star": stats_b,
            "above_tau_star": stats_a,
        }
        if stats_b:
            logger.info("SM audit below τ*: fp_rate=%.3f (%d match, %d no-match)",
                        stats_b.get("fp_rate", float("nan")),
                        stats_b["n_match"], stats_b["n_nomatch"])
        if stats_a:
            logger.info("SM audit above τ*: fp_rate=%.3f (%d match, %d no-match)",
                        stats_a.get("fp_rate", float("nan")),
                        stats_a["n_match"], stats_a["n_nomatch"])

    with open(OUT, "w") as fh:
        json.dump(results, fh, indent=1)
    logger.info("Wrote %s", OUT)


if __name__ == "__main__":
    main()
