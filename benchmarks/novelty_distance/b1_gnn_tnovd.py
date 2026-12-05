"""N1 addendum — TNovD under the reference contrastive-GNN featuriser.

b1_rescore.py scores the seven-corruption sweep under the two R
instantiations only; this adds the original TNovD featuriser
(cftd_gnn, the contrastive GNN trained on MP-20) so the R variants
can be read against the score as published.

Features: pre-feurised parquets.  ``data/features/n1_gnn/`` holds the
train (20k) and eval (5k) references featurised by
run_n1_gnn_feat.sh; the 77 corrupted sets reuse the B2 parquets in
``data/features/b2_mp20/`` (same corruptions, same seeds).  The train
reference here is 20k rows (vs 10k in B2) so all three curves share
the same reference set size.

Cost geometry: Euclidean on the L2-normed 128-d GNN embedding, the
same geometry the TNovD reference implementation uses.  Calibrations
(d2/9 and quantile/"gold") are recomputed on the GNN features; the
per-variant (tau, M) are stored under ``gnn`` in the calibration
block and merged into ``data/n1_tnovd_r_mp20<sfx>.json`` as
``{tnovd,qual,mem}_gnn_{d29,gold}`` columns.

Usage (xtaldist_env):
  python b1_gnn_tnovd.py --scale lc --n-jobs 14
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

from ndutils.ot_metrics import (  # noqa: E402
    calibrate_tau, ot_plan, pairwise_euclidean, tnovd, weighted_quantile,
)
from ndutils.paths import DATA_DIR  # noqa: E402
from b1_tnovd_r import LEVELS  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger("b1gnn")

CORRUPT_NAMES = ["train_leak", "gaussian_noise", "lattice_shear",
                 "supercell", "sub_random", "sub_group", "sub_pettifor"]
FEAT_DIR = DATA_DIR / "features"


def gnn_col(path: Path) -> np.ndarray:
    v = np.vstack(pd.read_parquet(path)["cftd_gnn"])
    return v[np.isfinite(v).all(1)]


def score_one(cname: str, lev: float, F_eval_all: np.ndarray,
              ok_ev_g: np.ndarray, F_train: np.ndarray, cal: dict,
              cache: Path, newcache: Path) -> dict:
    # intersect with the f_R ok mask so every featuriser column in
    # the sweep is scored on the same structures
    if lev == 0.0:
        ok_r = np.load(cache / "eval_5000.npz")["ok"]
        keep = ok_r & ok_ev_g
        F_c = F_eval_all[keep]
    else:
        if cname == "train_leak" and lev in (0.10, 0.20):
            npz = newcache / f"train_leak_{lev:.2f}.npz"
        else:
            npz = cache / f"gen_corrupt_{cname}_{lev:.2f}.npz"
        ok_r = np.load(npz)["ok"]
        G_all = np.vstack(pd.read_parquet(
            FEAT_DIR / "b2_mp20" / f"corrupt_{cname}_{lev:.2f}.parquet")
            ["cftd_gnn"])
        keep = ok_r & np.isfinite(G_all).all(1)
        F_c = G_all[keep]
    cost = pairwise_euclidean(F_c, F_train)
    pi = ot_plan(cost)
    out = {"level": float(lev), "n_c": int(len(F_c))}
    for v in ("d29", "gold"):
        tot, qu, me = tnovd(cost, pi, *cal[f"gnn_{v}"])
        out[f"tnovd_gnn_{v}"], out[f"qual_gnn_{v}"], out[f"mem_gnn_{v}"] = \
            tot, qu, me
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-jobs", type=int, default=8)
    ap.add_argument("--scale", choices=["a0", "lc"], default="lc")
    args = ap.parse_args()
    sfx = "" if args.scale == "a0" else "_lc"
    out_json = DATA_DIR / f"n1_tnovd_r_mp20{sfx}.json"
    if not out_json.exists():
        raise SystemExit(f"{out_json} missing — run b1_rescore first")

    cache = DATA_DIR / "n1_cache" / f"mp20_k50_w0.5{sfx}"
    newcache = DATA_DIR / f"n1_rescore_cache{sfx}"
    F_train = gnn_col(FEAT_DIR / "n1_gnn" / "train_20000.parquet")
    F_eval_all = np.vstack(pd.read_parquet(
        FEAT_DIR / "n1_gnn" / "eval_5000.parquet")["cftd_gnn"])
    ok_ev_g = np.isfinite(F_eval_all).all(1)
    ok_ev_r = np.load(cache / "eval_5000.npz")["ok"]
    F_eval = F_eval_all[ok_ev_g & ok_ev_r]
    logger.info("gnn feats: train %s eval %s", F_train.shape, F_eval.shape)

    # ── calibrations, same scheme as b1 ──────────────────────────────
    cost_ev = pairwise_euclidean(F_eval, F_train)
    half = len(F_train) // 2
    cost_tt = pairwise_euclidean(F_train[:half], F_train[half:])
    tau_d29 = calibrate_tau(F_eval, F_train)
    pi_tt = ot_plan(cost_tt)
    m_d29 = float(pi_tt[cost_tt > tau_d29].sum()
                  / max(pi_tt[cost_tt <= tau_d29].sum(), 1e-8))
    pi_ev = ot_plan(cost_ev)
    tau_gold = weighted_quantile(cost_ev, pi_ev, 0.2)
    p_c = float(pi_tt[cost_tt <= tau_gold].sum())
    m_gold = (1.0 - p_c) / max(p_c, 1e-8)
    cal = {"gnn_d29": (tau_d29, m_d29), "gnn_gold": (tau_gold, m_gold)}
    for k_, v_ in cal.items():
        logger.info("%-9s tau=%.5f M=%.3f", k_, *v_)

    tasks = [(c, float(l)) for c in CORRUPT_NAMES for l in LEVELS]
    outs = Parallel(n_jobs=args.n_jobs, verbose=5)(
        delayed(score_one)(c, l, F_eval_all, ok_ev_g, F_train, cal,
                           cache, newcache) for c, l in tasks)

    with open(out_json) as fh:
        results = json.load(fh)
    results["calibration"]["gnn_d29"] = list(cal["gnn_d29"])
    results["calibration"]["gnn_gold"] = list(cal["gnn_gold"])
    for (cname, _lev), row in zip(tasks, outs):
        c = results["curves"][cname]
        i = c["level"].index(row["level"])
        assert abs(c["level"][i] - row["level"]) < 1e-9
        for k_, v_ in row.items():
            if k_ in ("level", "n_c"):
                continue
            lst = c.setdefault(k_, [None] * len(c["level"]))
            if len(lst) != len(c["level"]):
                lst += [None] * (len(c["level"]) - len(lst))
            lst[i] = v_
    with open(out_json, "w") as fh:
        json.dump(results, fh, indent=1)
    logger.info("merged gnn columns -> %s", out_json)


if __name__ == "__main__":
    main()
