"""D6 — bootstrap confidence intervals for TNovD scores.

Wraps the existing feature cache (n1_cache/mp20_k50_w0.5_lc/) with two
resampling loops:
  1. Generated set: bootstrap with replacement (B iterations).
  2. Calibration split: 5 random half-splits of the calib set, each
     recalibrating tau and M (Goldilocks rule).

The combined 95% percentile interval across B * n_calib_seeds samples
quantifies both gen-set sampling variance and calibration uncertainty.

Methods covered: eucl_gold (the main reported TNovD variant).
Add more by extending METHODS below.

Usage (xtaldist_env):
  python b11_tnovd_uncertainty.py --n-jobs 16 --n-bootstrap 200 --n-calib 5
Output:
  data/n11_uncertainty_lc.json
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

from ndutils.ot_metrics import calibrate_goldilocks, ot_plan, tnovd  # noqa: E402
from ndutils.paths import DATA_DIR  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger("b11")

N1_CACHE = DATA_DIR / "n1_cache" / "mp20_k50_w0.5_lc"
GEN_SETS = ["xtalmet_adit", "xtalmet_cdvae", "xtalmet_chemeleon", "xtalmet_diffcsp"]


def _load_feats(name: str) -> tuple[np.ndarray, np.ndarray]:
    """Load (rows, ok) from n1_cache."""
    d = np.load(N1_CACHE / f"{name}.npz")
    return d["rows"], d["ok"]


def _score_one(gen_rows, eval_rows, calib_rows, seed: int) -> dict:
    """Single (bootstrap-gen, calib-seed) TNovD eucl_gold score.

    gen_rows: pre-resampled gen features (n_gen, d)
    eval_rows: fixed eval reference  (n_eval, d)
    calib_rows: full calib features; we subsample half for calibration
    seed: controls calib subsample
    """
    rng = np.random.default_rng(seed)
    # Random half-split of calib for Goldilocks calibration
    n_half = len(calib_rows) // 2
    idx = rng.choice(len(calib_rows), 2 * n_half, replace=False)
    calib_a = calib_rows[idx[:n_half]]
    calib_b = calib_rows[idx[n_half:]]

    from ndutils.ot_metrics import pairwise_euclidean
    cost_ab = pairwise_euclidean(calib_a, calib_b)
    cost_gen_eval = pairwise_euclidean(gen_rows, eval_rows)

    tau, m = calibrate_goldilocks(cost_gen_eval, cost_ab=cost_ab)
    pi = ot_plan(cost_gen_eval)
    total, qual, mem = tnovd(cost_gen_eval, pi, tau, m)
    return {"total": total, "qual": qual, "mem": mem, "tau": tau, "m": m}


def bootstrap_gen_set(gen_name: str, eval_rows: np.ndarray, eval_ok: np.ndarray,
                      calib_rows: np.ndarray, calib_ok: np.ndarray,
                      n_bootstrap: int, n_calib: int, n_jobs: int) -> dict:
    """Full bootstrap for one generator."""
    gen_rows, gen_ok = _load_feats(f"gen_{gen_name}")
    gen_rows = gen_rows[gen_ok]
    eval_rows_ok = eval_rows[eval_ok]
    calib_rows_ok = calib_rows[calib_ok]

    # Also get the original single-seed calibration score (for comparison)
    orig = _score_one(gen_rows, eval_rows_ok, calib_rows_ok, seed=0)
    logger.info("[%s] original score: total=%.4f tau=%.4f m=%.4f",
                gen_name, orig["total"], orig["tau"], orig["m"])

    def _one_pair(b_idx, c_seed):
        # Per-call seed derived from b_idx so loky workers get independent bootstrap samples.
        rng = np.random.default_rng(b_idx)
        boot_idx = rng.integers(0, len(gen_rows), len(gen_rows))
        gen_b = gen_rows[boot_idx]
        return _score_one(gen_b, eval_rows_ok, calib_rows_ok, seed=c_seed + 1000)

    pairs = [(b, c) for b in range(n_bootstrap) for c in range(n_calib)]
    logger.info("[%s] running %d bootstrap × %d calib = %d OT solves ...",
                gen_name, n_bootstrap, n_calib, len(pairs))

    results = Parallel(n_jobs=n_jobs, backend="loky")(
        delayed(_one_pair)(b, c) for b, c in pairs)

    totals = np.array([r["total"] for r in results])
    quals  = np.array([r["qual"]  for r in results])
    mems   = np.array([r["mem"]   for r in results])

    ci95 = lambda x: [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]
    return {
        "original": orig,
        "total_ci95": ci95(totals),
        "qual_ci95": ci95(quals),
        "mem_ci95": ci95(mems),
        "total_std": float(np.std(totals)),
        "n_bootstrap": n_bootstrap,
        "n_calib_seeds": n_calib,
        "n_pairs": len(pairs),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-bootstrap", type=int, default=200)
    ap.add_argument("--n-calib", type=int, default=5)
    ap.add_argument("--n-jobs", type=int, default=16)
    args = ap.parse_args()

    out = DATA_DIR / "n11_uncertainty_lc.json"
    if out.exists():
        logger.warning("%s already exists; refusing to overwrite", out)
        sys.exit(0)

    eval_rows, eval_ok = _load_feats("eval_5000")
    calib_rows, calib_ok = _load_feats("calib_5000")
    logger.info("eval: %d ok / %d, calib: %d ok / %d",
                eval_ok.sum(), len(eval_ok), calib_ok.sum(), len(calib_ok))

    results = {"method": "eucl_gold", "scale": "lc",
               "n_bootstrap": args.n_bootstrap, "n_calib": args.n_calib,
               "gen_sets": {}}

    for gen_name in GEN_SETS:
        path = N1_CACHE / f"gen_{gen_name}.npz"
        if not path.exists():
            logger.warning("missing: %s — skip", path)
            continue
        logger.info("=== %s ===", gen_name)
        res = bootstrap_gen_set(gen_name, eval_rows, eval_ok,
                                calib_rows, calib_ok,
                                args.n_bootstrap, args.n_calib, args.n_jobs)
        results["gen_sets"][gen_name] = res

    with open(out, "w") as fh:
        json.dump(results, fh, indent=1)
    logger.info("Wrote %s", out)


if __name__ == "__main__":
    main()
