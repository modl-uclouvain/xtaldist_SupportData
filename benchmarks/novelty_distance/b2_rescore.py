"""N2 addendum — scale-normalised identity costs inside CFTD.

In the reference coupling C = 0.5*D_id + 0.5*D_qual both terms are
O(1): GNN feats are L2-normed and MACE feats are divided by the mean
train norm. The stored R variants plugged raw costs in: segwise L-inf
on f_R is ~0.02-0.1 (identity channel nearly invisible in the
coupling), z-scored Euclidean is ~4.5 (identity channel dominates).
The near-agreement of cftd_r_exact with cftd_gnn is therefore largely
the shared MACE quality term, not equivalent representations.

This adds *_n variants that rescale every channel cost by its mean
calibration (calib->train) cost so identity and quality channels enter
the 0.5/0.5 coupling with equal average magnitude:

  cftd_gnn_n, cftd_r_eucl_n, cftd_r_exact_n

Calibrations are recomputed on the normalised costs. Features come
from the same caches/parquets as b2 — only costs + OT plans are
recomputed.

Usage (xtaldist_env):
  python b2_rescore.py --n-jobs 14
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.spatial.distance import cdist

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

from ndutils.ot_metrics import ot_plan, pairwise_euclidean  # noqa: E402
from ndutils.paths import DATA_DIR  # noqa: E402
from ndutils.rfeatures import (  # noqa: E402
    GAUSS_DIR, append_gauss, load_rext, reucl_z)
from b2_cftd_r import ALPHA, cftd_calibration, cftd_score, load_feat_parquet, stack  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger("b2rescore")

CACHE = DATA_DIR / "n1_cache" / "mp20_k50_w0.5"
REXT_DIR = DATA_DIR / "rext_cache"
N_GAUSS = 5  # 5-sigma Pettifor detector block kept raw (see b1_rescore)
FEATS_DIR = DATA_DIR / "features" / "b2_mp20"


def rext_mixed(A, mu, sd):
    """z-score graded dims 0:152; Gaussian block stays raw."""
    return np.hstack([(A[:, :-N_GAUSS] - mu) / sd, A[:, -N_GAUSS:]])
K_AMD = 50
JSON = DATA_DIR / "n2_cftd_r_mp20.json"


def linf_cost(a, b, chunk=512):
    out = np.empty((len(a), len(b)))
    for i0 in range(0, len(a), chunk):
        out[i0:i0 + chunk] = cdist(a[i0:i0 + chunk], b, "chebyshev")
    return out


def load_r(name):
    d = np.load(CACHE / name)
    return d["rows"], d["ok"]


def gen_costs(name, F_tr, mu, sd, G_tr, M_tr, mace_scale, cache,
              R_tr, mu_r, sd_r):
    """All cost matrices (gen rows x train cols) for one gen set."""
    d = np.load(cache / f"gen_{name}.npz")
    gname = f"gen_{name}"
    if not (GAUSS_DIR / f"{gname}.npz").exists():
        gname = name  # corrupt_* stems are cached without the gen_ prefix
    F_g_all, ok_r = append_gauss(d["rows"], d["ok"], gname)
    R_g_all, ok_x = load_rext(gname)
    gfeats = load_feat_parquet(FEATS_DIR / f"{name}.parquet")
    gids = [f"row{i}" for i in range(len(F_g_all))]
    _, ok_g = stack(gfeats, gids, "cftd_gnn")
    _, ok_m = stack(gfeats, gids, "mace_proj128")
    keep = ok_r & ok_g & ok_m & ok_x
    order = np.where(keep)[0]
    G_g = np.stack([np.asarray(gfeats[gids[i]]["cftd_gnn"]) for i in order])
    M_g = np.stack([np.asarray(gfeats[gids[i]]["mace_proj128"]) for i in order])
    F_g = F_g_all[keep]
    F_g_z = reucl_z(F_g, mu, sd)
    R_g_z = rext_mixed(R_g_all[keep], mu_r, sd_r)
    return {
        "gnn": pairwise_euclidean(G_g, G_tr),
        "qual": pairwise_euclidean(M_g, M_tr) / mace_scale,
        "r_eucl": pairwise_euclidean(F_g_z, reucl_z(F_tr, mu, sd)),
        "r_exact": linf_cost(F_g, F_tr),
        "rext": pairwise_euclidean(R_g_z, R_tr),
    }


def score_one(name, costs, norms, cals, cals_raw=None):
    out = {}
    qualn = costs["qual"] / norms["qual"]
    for var in ("gnn", "r_eucl", "r_exact", "rext"):
        idn = costs[var] / norms[var]
        out[f"cftd_{var}_n"] = dict(zip(
            ("total", "qual", "mem"),
            cftd_score(idn, qualn, *cals[var])))
        if cals_raw is not None:
            out[f"cftd_{var}"] = dict(zip(
                ("total", "qual", "mem"),
                cftd_score(costs[var], costs["qual"], *cals_raw[var])))
    return {"name": name, "scores": out}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-jobs", type=int, default=14)
    ap.add_argument("--scale", choices=["a0", "lc"], default="a0")
    ap.add_argument("--out-tag", type=str, default="",
                    help="append this tag before .json (e.g. '_v2')")
    args = ap.parse_args()
    sfx = "" if args.scale == "a0" else "_lc"
    cache = DATA_DIR / "n1_cache" / f"mp20_k50_w0.5{sfx}"
    out_json = JSON.with_name(f"{JSON.stem}{sfx}{args.out_tag}.json")

    if sfx:
        results = {"dataset": "mp20", "scale": args.scale,
                   "k_amd": K_AMD, "w_chem": 0.5,
                   "alpha": ALPHA, "calibration": {}, "gen_sets": {}}
        gen_names = sorted(p.stem for p in
                           (DATA_DIR / "gen_sets" / "mp20").glob("*.pkl"))
    else:
        with open(JSON) as fh:
            results = json.load(fh)
        gen_names = sorted(results["gen_sets"].keys())

    d = np.load(cache / "train_10000.npz")
    ok_fr_tr = d["ok"]
    F_a, ok_f_tr = append_gauss(d["rows"], ok_fr_tr, "train_10000")
    d = np.load(cache / "calib_5000.npz")
    ok_fr_cal = d["ok"]
    F_a_cal, ok_f_cal = append_gauss(d["rows"], ok_fr_cal, "eval_5000")
    R_tr_all, ok_x_tr = load_rext("train_10000")
    R_cal_all, ok_x_cal = load_rext("eval_5000")

    tr_feats = load_feat_parquet(FEATS_DIR / "train.parquet")
    cal_feats = load_feat_parquet(FEATS_DIR / "calib.parquet")
    # learned parquet ids enumerate the f_R-ok positions; map the joint
    # mask (f_R & gauss & rext & learned) back into the full frame
    pos_tr = np.where(ok_fr_tr)[0]
    pos_cal = np.where(ok_fr_cal)[0]
    ids_all_tr = np.array([f"row{i}" for i in range(len(pos_tr))])
    ids_all_cal = np.array([f"row{i}" for i in range(len(pos_cal))])
    _, ok_g_tr0 = stack(tr_feats, list(ids_all_tr), "cftd_gnn")
    _, ok_m_tr0 = stack(tr_feats, list(ids_all_tr), "mace_proj128")
    _, ok_g_cal0 = stack(cal_feats, list(ids_all_cal), "cftd_gnn")
    _, ok_m_cal0 = stack(cal_feats, list(ids_all_cal), "mace_proj128")
    joint_tr = (ok_f_tr & ok_x_tr)
    joint_tr[pos_tr] &= ok_g_tr0 & ok_m_tr0
    joint_cal = (ok_f_cal & ok_x_cal)
    joint_cal[pos_cal] &= ok_g_cal0 & ok_m_cal0

    F_tr, F_cal = F_a[joint_tr], F_a_cal[joint_cal]
    mu, sd = (F_tr[:, :-N_GAUSS].mean(0),
              F_tr[:, :-N_GAUSS].std(0) + 1e-12)
    R_tr_ok = R_tr_all[joint_tr]
    mu_r, sd_r = (R_tr_ok[:, :-N_GAUSS].mean(0),
                  R_tr_ok[:, :-N_GAUSS].std(0) + 1e-12)
    R_tr = rext_mixed(R_tr_ok, mu_r, sd_r)
    R_cal = R_cal_all[joint_cal]
    R_cal_z = rext_mixed(R_cal, mu_r, sd_r)
    tr_ids = list(ids_all_tr[joint_tr[pos_tr]])
    cal_ids = list(ids_all_cal[joint_cal[pos_cal]])
    G_tr, _ = stack(tr_feats, tr_ids, "cftd_gnn")
    M_tr, _ = stack(tr_feats, tr_ids, "mace_proj128")
    G_cal, _ = stack(cal_feats, cal_ids, "cftd_gnn")
    M_cal, _ = stack(cal_feats, cal_ids, "mace_proj128")
    logger.info("train %s calib %s rext %s/%s", F_tr.shape, F_cal.shape,
                R_tr.shape, R_cal.shape)
    mace_scale = float(np.linalg.norm(M_tr, axis=1).mean())
    logger.info("mace_scale=%.4f", mace_scale)

    # calibration costs (calib rows x train cols)
    qual_cal = pairwise_euclidean(M_cal, M_tr) / mace_scale
    id_cal = {
        "gnn": pairwise_euclidean(G_cal, G_tr),
        "r_eucl": pairwise_euclidean(reucl_z(F_cal, mu, sd),
                                     reucl_z(F_tr, mu, sd)),
        "r_exact": linf_cost(F_cal, F_tr),
        "rext": pairwise_euclidean(R_cal_z, R_tr),
    }
    norms = {v: float(id_cal[v].mean()) for v in id_cal}
    norms["qual"] = float(qual_cal.mean())
    logger.info("mean calibration costs: %s",
                {k: round(v, 4) for k, v in norms.items()})

    qual_cal_n = qual_cal / norms["qual"]
    cals = {}
    cals_raw = None
    for v in ("gnn", "r_eucl", "r_exact", "rext"):
        idn = id_cal[v] / norms[v]
        cals[v] = cftd_calibration(idn, qual_cal_n)
        logger.info("%-8s tau_mem=%.4f tau_qual=%.4f M=%.4f",
                    f"{v}_n", *cals[v])
    if sfx:
        cals_raw = {v: cftd_calibration(id_cal[v], qual_cal)
                    for v in ("gnn", "r_eucl", "r_exact", "rext")}
        for v in ("gnn", "r_eucl", "r_exact", "rext"):
            logger.info("%-8s tau_mem=%.4f tau_qual=%.4f M=%.4f",
                        v, *cals_raw[v])
            results["calibration"][f"cftd_{v}"] = dict(
                zip(("tau_mem", "tau_qual", "m"), cals_raw[v]))

    results.setdefault("calibration_norm", {})
    for v in cals:
        results["calibration_norm"][f"cftd_{v}_n"] = dict(
            zip(("tau_mem", "tau_qual", "m"), cals[v]))
    results["id_norm_mean_calib_cost"] = norms
    results["note_norm"] = (
        "*_n variants divide each identity cost by its mean calib->train "
        "cost so all identity channels enter the 0.5/0.5 coupling at the "
        "same average magnitude; qual = MACE/mace_scale (reference "
        "convention) throughout.")

    logger.info("rescoring %d gen sets x 3 normalised variants ...",
                len(gen_names))

    def work(name):
        try:
            costs = gen_costs(name, F_tr, mu, sd, G_tr, M_tr, mace_scale,
                              cache, R_tr, mu_r, sd_r)
            return score_one(name, costs, norms, cals, cals_raw)
        except Exception as exc:
            logger.warning("%s failed: %s", name, exc)
            return {"name": name, "scores": None}

    outs = Parallel(n_jobs=args.n_jobs, verbose=5)(
        delayed(work)(n) for n in gen_names)
    for o in outs:
        if o["scores"]:
            if sfx:
                results["gen_sets"].setdefault(o["name"], {})
            results["gen_sets"][o["name"]].update(o["scores"])

    with open(out_json, "w") as fh:
        json.dump(results, fh, indent=1)
    logger.info("updated %s", out_json)


if __name__ == "__main__":
    main()
