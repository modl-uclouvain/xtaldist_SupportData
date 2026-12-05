"""Bootstrap intervals for the TNovD R_eucl (Goldilocks) generator scores,
on the same protocol as the n1 leaderboard (b1_tnovd_r / b1_rescore /
b1_gensets_tnovd).

b11_tnovd_uncertainty.py scored generated sets against the 5000-structure
validation set (raw f_R, no z-scoring) and set tau from each generated
set's own coupling, so its numbers are not the quantity in the paper.
This script keeps the paper protocol:
  * features: 5-block f_R (append_gauss), z-scored on train_20000 stats;
  * reference: train_20000;
  * tau: 20% weighted quantile of the coupled eval->train cost;
    M = (1-p)/p, p = coupled train split-half mass below tau.
Resampling (half-sampling without replacement; resampling with replacement
duplicates support points and biased the OT score so that intervals
excluded the point estimate):
  * calibration replicate c>=1: random half of the eval set
    (c=0 is the full calibration, i.e. the paper's tau, M);
  * generator replicate b>=1: random half of the generated set
    (b=0 is the full set). The OT plan does not depend on (tau, M),
    so one solve per (set, b) is scored under every calibration.
A half-sample's deviation from the full-sample value has about the
full-sample sampling variance, so intervals are point + percentiles of
the replicate deviations from their own mean (removes the subset-size
level shift).
Checkpoints: one JSON per calibration replicate and per (set, b) under
data/n11b_halfsub_ckpt<tag>/; reruns skip finished pieces.

Usage (xtaldist_env):
  python b11b_tnovd_uncertainty_ref.py --n-jobs 16 --n-bootstrap 200 --n-calib 20
  python b11b_tnovd_uncertainty_ref.py --limit 600 --n-bootstrap 3 --n-calib 2 --tag _debug
Output: data/n11b_uncertainty_halfsub_lc<tag>.json
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

from ndutils.ot_metrics import ot_plan, pairwise_euclidean, tnovd, weighted_quantile  # noqa: E402
from ndutils.paths import DATA_DIR  # noqa: E402
from ndutils.rfeatures import append_gauss, reucl_z  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("b11b")

CACHE = DATA_DIR / "n1_cache" / "mp20_k50_w0.5_lc"
N_GAUSS = 5
SETS = ["clean_test", "xtalmet_adit", "xtalmet_cdvae", "xtalmet_chemeleon",
        "xtalmet_diffcsp", "xtalmet_diffcsppp", "xtalmet_mattergen"]


def load(fname: str, gname: str) -> np.ndarray:
    d = np.load(CACHE / fname)
    rows, ok = append_gauss(d["rows"], d["ok"], gname)
    return rows[ok]


def _sub(x: np.ndarray, limit: int | None, seed: int) -> np.ndarray:
    if limit is None or len(x) <= limit:
        return x
    return x[np.random.default_rng(seed).choice(len(x), limit, replace=False)]


def _dump(path: Path, obj) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj))
    tmp.replace(path)


def calib_one(c: int, F_ev_z, F_tr_z, path: Path) -> None:
    if path.exists():
        return
    t0 = time.time()
    if c == 0:
        Q = F_ev_z
    else:
        rng = np.random.default_rng([11, 0, c])
        Q = F_ev_z[rng.choice(len(F_ev_z), len(F_ev_z) // 2, replace=False)]
    cost = pairwise_euclidean(Q, F_tr_z)
    tau = weighted_quantile(cost, ot_plan(cost), 0.2)
    _dump(path, {"c": c, "tau": tau, "sec": time.time() - t0})


def gen_one(name: str, si: int, b: int, F_g_z, F_tr_z, cal, path: Path) -> None:
    if path.exists():
        return
    t0 = time.time()
    if b == 0:
        G = F_g_z
    else:
        rng = np.random.default_rng([11, 1 + si, b])
        G = F_g_z[rng.choice(len(F_g_z), len(F_g_z) // 2, replace=False)]
    cost = pairwise_euclidean(G, F_tr_z)
    pi = ot_plan(cost)
    rows = [tnovd(cost, pi, tau, m) for tau, m in cal]
    _dump(path, {"set": name, "b": b, "n": len(G),
                 "total": [r[0] for r in rows], "qual": [r[1] for r in rows],
                 "mem": [r[2] for r in rows], "sec": time.time() - t0})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-bootstrap", type=int, default=200)
    ap.add_argument("--n-calib", type=int, default=20)
    ap.add_argument("--n-jobs", type=int, default=16)
    ap.add_argument("--limit", type=int, default=None,
                    help="subsample every set to this size (debug only)")
    ap.add_argument("--sets", nargs="*", default=SETS)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    ck = DATA_DIR / f"n11b_halfsub_ckpt{args.tag}"
    ck.mkdir(exist_ok=True)
    out = DATA_DIR / f"n11b_uncertainty_halfsub_lc{args.tag}.json"

    F_tr = _sub(load("train_20000.npz", "train_20000"), 4 * args.limit if args.limit else None, 1)
    F_ev = _sub(load("eval_5000.npz", "eval_5000"), args.limit, 2)
    mu, sd = F_tr[:, :-N_GAUSS].mean(0), F_tr[:, :-N_GAUSS].std(0) + 1e-12
    F_tr_z, F_ev_z = reucl_z(F_tr, mu, sd), reucl_z(F_ev, mu, sd)
    logger.info("train %s eval %s", F_tr_z.shape, F_ev_z.shape)

    # M only needs the train split-half coupling, computed once.
    pi_tt_path = ck / "pi_tt_cost_sorted.npz"
    half = len(F_tr_z) // 2
    if pi_tt_path.exists():
        d = np.load(pi_tt_path)
        c_tt, w_tt = d["cost"], d["w"]
    else:
        t0 = time.time()
        cost_tt = pairwise_euclidean(F_tr_z[:half], F_tr_z[half:])
        pi_tt = ot_plan(cost_tt)
        keep = pi_tt > 0
        order = np.argsort(cost_tt[keep])
        c_tt, w_tt = cost_tt[keep][order], pi_tt[keep][order]
        np.savez(pi_tt_path, cost=c_tt, w=w_tt)
        logger.info("train split-half OT %.1fs", time.time() - t0)
    cw_tt = np.cumsum(w_tt)

    def m_of(tau: float) -> float:
        p = float(cw_tt[np.searchsorted(c_tt, tau, side="right") - 1]) if tau >= c_tt[0] else 0.0
        return (1.0 - p) / max(p, 1e-8)

    calibs = list(range(args.n_calib + 1))
    Parallel(n_jobs=args.n_jobs, backend="loky")(
        delayed(calib_one)(c, F_ev_z, F_tr_z, ck / f"calib_{c:04d}.json")
        for c in calibs)
    taus = [json.loads((ck / f"calib_{c:04d}.json").read_text())["tau"] for c in calibs]
    cal = [(t, m_of(t)) for t in taus]
    logger.info("calibration c=0 tau=%.4f M=%.4f", *cal[0])

    feats = {}
    for name in args.sets:
        F = load(f"gen_{name}.npz", f"gen_{name}")
        feats[name] = reucl_z(_sub(F, args.limit, 3), mu, sd)
    jobs = [(name, si, b) for si, name in enumerate(args.sets)
            for b in range(args.n_bootstrap + 1)]
    logger.info("%d OT solves (%d sets x %d replicates)", len(jobs),
                len(args.sets), args.n_bootstrap + 1)
    Parallel(n_jobs=args.n_jobs, backend="loky", verbose=5)(
        delayed(gen_one)(n, si, b, feats[n], F_tr_z, cal,
                         ck / f"gen_{n}_{b:04d}.json")
        for n, si, b in jobs)

    def ci(x, point):
        d = np.asarray(x) - np.mean(x)
        return [float(point + np.percentile(d, 2.5)), float(point + np.percentile(d, 97.5))]

    res = {"protocol": "n1 eucl_gold: f_R+gauss z-scored on train, ref train, "
                       "tau=q0.2 of eval->train coupling, M from train split-half; "
                       "half-sampling without replacement, CI = point + centred replicate percentiles",
           "n_train": len(F_tr_z), "n_eval": len(F_ev_z), "limit": args.limit,
           "n_bootstrap": args.n_bootstrap, "n_calib": args.n_calib,
           "calibration": {"tau": taus, "m": [m for _, m in cal]},
           "sets": {}}
    arr = {}
    for name in args.sets:
        recs = [json.loads((ck / f"gen_{name}_{b:04d}.json").read_text())
                for b in range(args.n_bootstrap + 1)]
        A = {k: np.array([r[k] for r in recs]) for k in ("total", "qual", "mem")}
        arr[name] = A
        res["sets"][name] = {
            "n": recs[0]["n"],
            "point": {k: float(A[k][0, 0]) for k in A},
            "ci95_combined": {k: ci(A[k][1:, 1:].ravel(), A[k][0, 0]) for k in A},
            "ci95_gen_only": {k: ci(A[k][1:, 0], A[k][0, 0]) for k in A},
            "ci95_calib_only": {k: ci(A[k][0, 1:], A[k][0, 0]) for k in A},
            "sec_per_solve_median": float(np.median([r["sec"] for r in recs])),
        }
    if "clean_test" in arr:
        base = arr["clean_test"]["total"]
        for name in args.sets:
            if name == "clean_test":
                continue
            r = arr[name]["total"] / base   # replicates paired by index
            res["sets"][name]["ratio_to_clean_test"] = {
                "point": float(r[0, 0]), "ci95_combined": ci(r[1:, 1:].ravel(), r[0, 0])}
    _dump(out, res)
    logger.info("wrote %s", out)


if __name__ == "__main__":
    main()
