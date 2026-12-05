"""N1 addendum -- TNovD on the generator sets.

Scores each available gen set (calib, clean_test, train, xtalmet_*)
under all six TNovD variants -- eucl/exact on f_R x d29/gold plus
the reference GNN x d29/gold -- using the calibrations already
stored in ``data/n1_tnovd_r_mp20<sfx>.json``, and merges the results
under ``gen_sets``.

Reference is the N1 20k train set.  f_R rows come from
``n1_cache/mp20_k50_w0.5<sfx>/gen_{name}.npz`` (the same features B2
scored) and GNN features from ``data/features/{n1_gnn,b2_mp20}``
parquets; rows are aligned on the intersection of ok masks.

Usage (xtaldist_env):
  python b1_gensets_tnovd.py --scale lc --n-jobs 6
"""

from __future__ import annotations

import argparse
import json
import logging
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.spatial.distance import cdist

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

from ndutils import csun  # noqa: E402
from ndutils.ot_metrics import ot_plan, pairwise_euclidean, tnovd  # noqa: E402
from ndutils.paths import DATA_DIR  # noqa: E402
from ndutils.rfeatures import append_gauss, load_rext, reucl_z  # noqa: E402
from ndutils.structures import load_mp20  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger("b1gensets")

FEAT_DIR = DATA_DIR / "features"
REXT_DIR = DATA_DIR / "rext_cache"
N_GAUSS = 5  # 5-sigma Pettifor detector block kept raw (see b1_rescore)


def rext_mixed(A, mu, sd):
    """z-score graded dims 0:152; Gaussian block stays raw."""
    return np.hstack([(A[:, :-N_GAUSS] - mu) / sd, A[:, -N_GAUSS:]])


def gnn_col(path: Path) -> np.ndarray:
    return np.vstack(pd.read_parquet(path)["cftd_gnn"])


def linf_cost(a, b, chunk=512):
    out = np.empty((len(a), len(b)))
    for i0 in range(0, len(a), chunk):
        out[i0:i0 + chunk] = cdist(a[i0:i0 + chunk], b, "chebyshev")
    return out


def score_one(name, cache, F_tr, mu, sd, G_tr, cal,
              P_tr, A_tr, R_tr, mu_r, sd_r, w_elm, w_am, n_jobs=1):
    d = np.load(cache / f"gen_{name}.npz")
    F_all, ok_r = append_gauss(d["rows"], d["ok"], f"gen_{name}")
    R_all, ok_x = load_rext(f"gen_{name}")
    G_all = gnn_col(FEAT_DIR / "b2_mp20" / f"{name}.parquet")
    ok_g = np.isfinite(G_all).all(1)
    with open(DATA_DIR / "gen_sets" / "mp20" / f"{name}.pkl", "rb") as fh:
        structs = pickle.load(fh)["structures"]
    P_all, A_all, ok_c = csun.csun_vectors(structs, n_jobs)
    keep = ok_r & ok_g & ok_c & ok_x
    F_g, G_g = F_all[keep], G_all[keep]
    P_g, A_g = P_all[keep], A_all[keep]
    R_g = rext_mixed(R_all[keep], mu_r, sd_r)
    n = int(keep.sum())
    if n == 0:
        return {"name": name, "scores": None}
    e_raw = csun.elm_cost(P_g, P_tr)
    a_raw = csun.am_cost(A_g, A_tr)
    costs = {"eucl": pairwise_euclidean(reucl_z(F_g, mu, sd),
                                        reucl_z(F_tr, mu, sd)),
             "exact": linf_cost(F_g, F_tr),
             "gnn": pairwise_euclidean(G_g, G_tr),
             "rext": pairwise_euclidean(R_g, R_tr),
             "elmam": csun.elmam_cost(e_raw, a_raw, w_elm, w_am),
             "elm": csun.norm01(e_raw),
             "am": csun.norm01(a_raw)}
    out = {"n_ok": n}
    for geo, cost in costs.items():
        pi = ot_plan(cost)
        for calib in ("d29", "gold"):
            v = f"{geo}_{calib}"
            if v not in cal:
                continue
            tot, qu, me = tnovd(cost, pi, *cal[v])
            out[v] = {"total": tot, "qual": qu, "mem": me}
        out[f"nov_{geo}"] = float(cost.min(axis=1).mean())
    # uniqueness: mean pairwise distance within the set (same geometries)
    for geo, A in {"eucl": reucl_z(F_g, mu, sd),
                   "exact": F_g,
                   "gnn": G_g,
                   "rext": R_g}.items():
        if geo == "exact":
            c = linf_cost(A, A)
        else:
            c = pairwise_euclidean(A, A)
        iu = np.triu_indices(n, 1)
        out[f"uniq_{geo}"] = float(c[iu].mean())
    e_self = csun.elm_cost(P_g, P_g)
    a_self = csun.am_cost(A_g, A_g)
    c = csun.elmam_cost(e_self, a_self, w_elm, w_am)
    iu = np.triu_indices(n, 1)
    out["uniq_elm"] = float(csun.norm01(e_self)[iu].mean())
    out["uniq_am"] = float(csun.norm01(a_self)[iu].mean())
    out["uniq_elmam"] = float(c[iu].mean())
    return {"name": name, "scores": out}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-jobs", type=int, default=6)
    ap.add_argument("--scale", choices=["a0", "lc"], default="a0")
    ap.add_argument("--emb", choices=["mv832", "pettifor"], default="mv832",
                    help="site embedding for the chemical AMD augmentation")
    args = ap.parse_args()
    etag = "" if args.emb == "mv832" else "_pettifor"
    sfx = "" if args.scale == "a0" else "_lc"
    cache = DATA_DIR / "n1_cache" / f"mp20_k50_w0.5{etag}{sfx}"
    out_json = DATA_DIR / f"n1_tnovd_r_mp20{etag}{sfx}.json"
    with open(out_json) as fh:
        results = json.load(fh)
    cal = {k: (v["tau"], v["m"]) if isinstance(v, dict) else tuple(v)
           for k, v in results["calibration"].items()}
    logger.info("calibrations: %s",
                {k: [round(x, 4) for x in v] for k, v in cal.items()})

    d = np.load(cache / "train_20000.npz")
    F_a, ok_tr_f = append_gauss(d["rows"], d["ok"], "train_20000")
    F_tr = F_a[ok_tr_f]
    mu, sd = (F_tr[:, :-N_GAUSS].mean(0),
              F_tr[:, :-N_GAUSS].std(0) + 1e-12)
    R_all, ok_rx = load_rext("train_20000")
    R_tr_ok = R_all[ok_rx]
    mu_r, sd_r = (R_tr_ok[:, :-N_GAUSS].mean(0),
                  R_tr_ok[:, :-N_GAUSS].std(0) + 1e-12)
    R_tr = rext_mixed(R_tr_ok, mu_r, sd_r)
    G_tr = np.vstack(pd.read_parquet(
        FEAT_DIR / "n1_gnn" / "train_20000.parquet")["cftd_gnn"])
    ok = np.isfinite(G_tr).all(1)
    G_tr = G_tr[ok]
    logger.info("refs: f_R train %s, gnn train %s", F_tr.shape, G_tr.shape)

    names = sorted(p.stem[4:] for p in cache.glob("gen_*.npz"))
    names = [n for n in names if not n.startswith("corrupt_")
             and (FEAT_DIR / "b2_mp20" / f"{n}.parquet").exists()]
    logger.info("scoring %d gen sets: %s", len(names), names)

    # cSUN references + weights (weights recomputed on the clean test
    # pairwise distance stds, as Negishi et al. do on MP-20 test)
    train_s, _ = load_mp20("train", n=20000, seed=42)
    train_ok = [s for s, o in zip(train_s, ok_tr_f) if o]
    P_tr, A_tr, _ = csun.csun_vectors(train_ok, args.n_jobs)
    with open(DATA_DIR / "gen_sets" / "mp20" / "clean_test.pkl",
              "rb") as fh:
        ct_structs = pickle.load(fh)["structures"]
    P_ct, A_ct, _ = csun.csun_vectors(ct_structs, args.n_jobs)
    w_elm, w_am = csun.elmd_am_weights(P_ct, A_ct)
    results["csun_weights"] = {"w_elm": w_elm, "w_am": w_am}
    logger.info("cSUN weights: w_elm=%.3f w_am=%.3f", w_elm, w_am)

    outs = Parallel(n_jobs=args.n_jobs, verbose=5)(
        delayed(score_one)(n, cache, F_tr, mu, sd, G_tr, cal,
                           P_tr, A_tr, R_tr, mu_r, sd_r, w_elm, w_am)
        for n in names)
    for o in outs:
        if o["scores"]:
            results.setdefault("gen_sets", {})[o["name"]] = o["scores"]

    with open(out_json, "w") as fh:
        json.dump(results, fh, indent=1)
    logger.info("updated %s", out_json)


if __name__ == "__main__":
    main()
