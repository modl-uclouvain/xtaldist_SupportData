"""N2 null controls: CFTD with uninformative identity featurisers.

Tests whether the agreement between R and the GNN inside CFTD is carried
by the shared MACE quality channel.  The identity channel is replaced by
  random : i.i.d. Gaussian vectors (no structural information)
  comp   : element-fraction vector (composition only)
  amd    : plain geometric AMD, k=50, Chebyshev (no chemistry, no lattice)
and scored with the same MACE quality channel, channel normalisation and
calibration as the *_n variants of b2_rescore.py.  The GNN identity
channel is rescored on the same rows as the reference.

Usage (xtaldist_env):
  python b2_nulls.py --n-jobs 12
Output:
  data/n2_cftd_nulls.json
"""

from __future__ import annotations

import argparse
import json
import logging
import pickle
import sys
import zlib
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from scipy.spatial.distance import cdist
from scipy.stats import kendalltau

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_HERE.parent.parent / "src"))

from ndutils.ot_metrics import pairwise_euclidean  # noqa: E402
from ndutils.paths import DATA_DIR  # noqa: E402
from b2_cftd_r import cftd_calibration, cftd_score, load_feat_parquet  # noqa: E402
from xtaldist.amd import compute_amd  # noqa: E402
from xtaldist.augmented import build_augmented  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger("b2nulls")

GEN_DIR = DATA_DIR / "gen_sets" / "mp20"
FEATS_DIR = DATA_DIR / "features" / "b2_mp20"
NULL_CACHE = DATA_DIR / "n2_null_cache"
OUT = DATA_DIR / "n2_cftd_nulls.json"
PRIOR = DATA_DIR / "n2_cftd_r_mp20_lc.json"
K_AMD = 50
RANDOM_DIM = 64
VARIANTS = ("gnn", "random", "comp", "amd")
GENERATORS = ["xtalmet_adit", "xtalmet_cdvae", "xtalmet_chemeleon",
              "xtalmet_diffcsp", "xtalmet_diffcsppp", "xtalmet_mattergen"]


def _amd_one(s) -> np.ndarray:
    try:
        aug = build_augmented(s.cart_coords, np.zeros((len(s), 1)), 0.0)
        return compute_amd(s, aug, K_AMD, w_chem=0.0)
    except Exception:
        return np.full(K_AMD, np.nan)


def _comp_one(s) -> np.ndarray:
    v = np.zeros(100)
    for el, frac in s.composition.fractional_composition.items():
        v[el.Z - 1] = frac
    return v


def load_set(name: str, n_jobs: int) -> dict:
    """Identity and quality features for one set, restricted to valid rows."""
    with open(GEN_DIR / f"{name}.pkl", "rb") as fh:
        structs = pickle.load(fh)["structures"]
    cache = NULL_CACHE / f"{name}.npz"
    if cache.exists():
        d = np.load(cache)
        amd, comp = d["amd"], d["comp"]
    else:
        amd = np.array(Parallel(n_jobs=n_jobs)(delayed(_amd_one)(s) for s in structs))
        comp = np.array([_comp_one(s) for s in structs])
        np.savez_compressed(cache, amd=amd, comp=comp)
    feats = load_feat_parquet(FEATS_DIR / f"{name}.parquet")
    rows_g, rows_m, ok = [], [], np.isfinite(amd).all(1)
    for i in range(len(structs)):
        f = feats.get(f"row{i}", {})
        g, m = f.get("cftd_gnn"), f.get("mace_proj128")
        good = g is not None and m is not None and np.isfinite(g).all() and np.isfinite(m).all()
        ok[i] &= good
        rows_g.append(g if good else None)
        rows_m.append(m if good else None)
    keep = np.where(ok)[0]
    rng = np.random.default_rng(zlib.crc32(name.encode()))
    return {
        "gnn": np.stack([rows_g[i] for i in keep]),
        "mace": np.stack([rows_m[i] for i in keep]),
        "random": rng.normal(size=(len(keep), RANDOM_DIM)),
        "comp": comp[keep],
        "amd": amd[keep],
        "n": int(len(keep)),
    }


def id_costs(a: dict, b: dict) -> dict:
    return {
        "gnn": pairwise_euclidean(a["gnn"], b["gnn"]),
        "random": pairwise_euclidean(a["random"], b["random"]),
        "comp": pairwise_euclidean(a["comp"], b["comp"]),
        "amd": cdist(a["amd"], b["amd"], "chebyshev"),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-jobs", type=int, default=12)
    args = ap.parse_args()
    if OUT.exists():
        logger.warning("%s already exists; refusing to overwrite", OUT)
        sys.exit(0)
    NULL_CACHE.mkdir(exist_ok=True)

    train = load_set("train", args.n_jobs)
    calib = load_set("calib", args.n_jobs)
    mace_scale = float(np.linalg.norm(train["mace"], axis=1).mean())
    qual_cal = pairwise_euclidean(calib["mace"], train["mace"]) / mace_scale
    cal_costs = id_costs(calib, train)
    norms = {v: float(cal_costs[v].mean()) for v in VARIANTS}
    norms["qual"] = float(qual_cal.mean())
    cals = {v: cftd_calibration(cal_costs[v] / norms[v], qual_cal / norms["qual"])
            for v in VARIANTS}
    for v in VARIANTS:
        logger.info("%-7s tau_mem=%.4f tau_qual=%.4f M=%.4f", v, *cals[v])

    names = sorted(p.stem for p in FEATS_DIR.glob("*.parquet")
                   if p.stem not in ("train", "calib"))
    for n in names:  # featurise serially so each call can use all cores
        load_set(n, args.n_jobs)

    def work(name):
        g = load_set(name, 1)
        qual = pairwise_euclidean(g["mace"], train["mace"]) / mace_scale / norms["qual"]
        costs = id_costs(g, train)
        out = {"n": g["n"]}
        for v in VARIANTS:
            out[f"cftd_{v}_n"] = dict(zip(
                ("total", "qual", "mem"),
                cftd_score(costs[v] / norms[v], qual, *cals[v])))
        return name, out

    outs = dict(Parallel(n_jobs=args.n_jobs, verbose=5)(delayed(work)(n) for n in names))

    # agreement of each identity featuriser with the GNN reference
    summary = {}
    gens = [g for g in GENERATORS if g in outs]
    ref_all = np.array([outs[n]["cftd_gnn_n"]["total"] for n in names])
    ref_gen = np.array([outs[g]["cftd_gnn_n"]["total"] for g in gens])
    for v in VARIANTS[1:]:
        x_all = np.array([outs[n][f"cftd_{v}_n"]["total"] for n in names])
        x_gen = np.array([outs[g][f"cftd_{v}_n"]["total"] for g in gens])
        summary[v] = {
            "mad_all_sets": float(np.abs(x_all - ref_all).mean()),
            "mad_generators": float(np.abs(x_gen - ref_gen).mean()),
            "kendall_tau_generators": float(kendalltau(x_gen, ref_gen).statistic),
            "kendall_tau_all_sets": float(kendalltau(x_all, ref_all).statistic),
        }
    # same statistics for the stored R variants, on the sets both files share
    with open(PRIOR) as fh:
        prior = json.load(fh)["gen_sets"]
    shared = [n for n in names if n in prior and "cftd_r_exact_n" in prior[n]]
    shared_gen = [g for g in gens if g in shared]
    for v in ("r_exact", "r_eucl"):
        x_all = np.array([prior[n][f"cftd_{v}_n"]["total"] for n in shared])
        r_all = np.array([outs[n]["cftd_gnn_n"]["total"] for n in shared])
        x_gen = np.array([prior[g][f"cftd_{v}_n"]["total"] for g in shared_gen])
        r_gen = np.array([outs[g]["cftd_gnn_n"]["total"] for g in shared_gen])
        summary[v] = {
            "mad_all_sets": float(np.abs(x_all - r_all).mean()),
            "mad_generators": float(np.abs(x_gen - r_gen).mean()),
            "kendall_tau_generators": float(kendalltau(x_gen, r_gen).statistic),
            "kendall_tau_all_sets": float(kendalltau(x_all, r_all).statistic),
            "n_shared_sets": len(shared), "n_shared_generators": len(shared_gen),
        }
    gnn_repro = [abs(outs[n]["cftd_gnn_n"]["total"] - prior[n]["cftd_gnn_n"]["total"])
                 for n in shared if "cftd_gnn_n" in prior[n]]
    summary["gnn_max_abs_diff_vs_n2_file"] = float(max(gnn_repro)) if gnn_repro else None

    with open(OUT, "w") as fh:
        json.dump({"variants": VARIANTS, "k_amd": K_AMD, "random_dim": RANDOM_DIM,
                   "mace_scale": mace_scale, "norms": norms,
                   "calibration": {v: dict(zip(("tau_mem", "tau_qual", "m"), cals[v]))
                                   for v in VARIANTS},
                   "summary": summary, "gen_sets": outs}, fh, indent=1)
    logger.info("summary: %s", json.dumps(summary, indent=1))
    logger.info("Wrote %s", OUT)


if __name__ == "__main__":
    main()
