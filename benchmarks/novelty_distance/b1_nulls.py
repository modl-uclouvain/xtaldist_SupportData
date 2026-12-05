"""N1 null controls: TNovD with uninformative featurisers.

TNovD has one featuriser that carries both the quality and the
memorisation judgement.  This replaces it with the same null controls
as b2_nulls.py
  random : i.i.d. Gaussian vectors (64-d, no structural information)
  comp   : element-fraction vector (composition only), Euclidean
  amd    : plain geometric AMD, k=50, Chebyshev (no chemistry, no lattice)
and rescores the contrastive GNN on the same rows, under the quantile
("gold") calibration of b1_rescore.py / b1_gnn_tnovd.py: tau is the 20%
weighted quantile of the eval->train coupling, M = (1-p)/p with p the
coupled train-half mass below tau.

Reference 20k MP-20 train / 5k val (seed 42), as in b1.  Corrupted and
generator sets reuse data/n2_null_cache (same corruptions, same seeds)
and the B2 GNN parquets.  Level 0.00 of every corruption is the eval set.

Resumable: each scored set is written to data/n1_null_scores/<name>.json
and skipped when present; the summary JSON is rebuilt from those files.

Usage (xtaldist_env):
  python b1_nulls.py --n-jobs 12                 # full run
  python b1_nulls.py --n-jobs 4 --limit-sets 3 --out-tag _test   # smoke
Output:
  data/n1_tnovd_nulls_lc.json
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.spatial.distance import cdist
from scipy.stats import kendalltau

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_HERE.parent.parent / "src"))

from ndutils.ot_metrics import ot_plan, pairwise_euclidean, tnovd, weighted_quantile  # noqa: E402
from ndutils.paths import DATA_DIR  # noqa: E402
from ndutils.structures import load_mp20  # noqa: E402
from b2_nulls import GENERATORS, K_AMD, RANDOM_DIM, _amd_one, _comp_one  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger("b1nulls")

NULL_CACHE = DATA_DIR / "n2_null_cache"
REF_CACHE = DATA_DIR / "n1_null_cache"
GNN_REF = DATA_DIR / "features" / "n1_gnn"
GNN_B2 = DATA_DIR / "features" / "b2_mp20"
PRIOR = DATA_DIR / "n1_tnovd_r_mp20_lc.json"
VARIANTS = ("gnn", "random", "comp", "amd")
CORRUPT = ["train_leak", "gaussian_noise", "lattice_shear", "supercell",
           "sub_random", "sub_group", "sub_pettifor"]
LEVELS = [f"{x:.2f}" for x in np.linspace(0.0, 1.0, 11)]


def ref_features(split: str, n: int, n_jobs: int) -> dict:
    """AMD/comp for the b1 train/eval references (cached)."""
    REF_CACHE.mkdir(exist_ok=True)
    path = REF_CACHE / f"{split}_{n}.npz"
    if path.exists():
        d = np.load(path)
        return {"amd": d["amd"], "comp": d["comp"]}
    structs, _ = load_mp20(split, n=n, seed=42)
    amd = np.array(Parallel(n_jobs=n_jobs)(delayed(_amd_one)(s) for s in structs))
    comp = np.array([_comp_one(s) for s in structs])
    np.savez_compressed(path, amd=amd, comp=comp)
    logger.info("featurised %s_%d (%d ok)", split, n, np.isfinite(amd).all(1).sum())
    return {"amd": amd, "comp": comp}


def gnn_rows(path: Path) -> np.ndarray:
    return np.vstack(pd.read_parquet(path)["cftd_gnn"])


def assemble(name: str, amd, comp, gnn) -> dict:
    ok = np.isfinite(amd).all(1) & np.isfinite(gnn).all(1)
    rng = np.random.default_rng(zlib.crc32(name.encode()))
    return {"gnn": gnn[ok], "comp": comp[ok], "amd": amd[ok],
            "random": rng.normal(size=(int(ok.sum()), RANDOM_DIM)),
            "n": int(ok.sum())}


def set_features(name: str, ev: dict) -> dict:
    if name.endswith("_0.00"):
        return ev
    d = np.load(NULL_CACHE / f"{name}.npz")
    return assemble(name, d["amd"], d["comp"], gnn_rows(GNN_B2 / f"{name}.parquet"))


def cost(v: str, a: dict, b: dict) -> np.ndarray:
    if v == "amd":
        return cdist(a["amd"], b["amd"], "chebyshev")
    return pairwise_euclidean(a[v], b[v])


def score_set(name: str, ev: dict, tr: dict, cal: dict, outdir: Path) -> None:
    dst = outdir / f"{name}.json"
    if dst.exists():
        return
    g = set_features(name, ev)
    out = {"n": g["n"]}
    for v in VARIANTS:
        c = cost(v, g, tr)
        tot, qu, me = tnovd(c, ot_plan(c), *cal[v])
        out[v] = {"total": tot, "qual": qu, "mem": me}
        del c
    tmp = dst.with_suffix(".tmp")
    tmp.write_text(json.dumps(out))
    tmp.rename(dst)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-jobs", type=int, default=12)
    ap.add_argument("--limit-sets", type=int, default=None)
    ap.add_argument("--out-tag", default="")
    args = ap.parse_args()
    outdir = DATA_DIR / f"n1_null_scores{args.out_tag}"
    outdir.mkdir(exist_ok=True)
    out_json = DATA_DIR / f"n1_tnovd_nulls_lc{args.out_tag}.json"

    trf = ref_features("train", 20000, args.n_jobs)
    evf = ref_features("val", 5000, args.n_jobs)
    lvl0 = np.load(NULL_CACHE / "corrupt_gaussian_noise_0.00.npz")
    same = np.allclose(lvl0["comp"], evf["comp"]) and np.allclose(
        lvl0["amd"], evf["amd"], equal_nan=True)
    logger.info("eval features equal n2_null_cache level-0 set: %s", same)
    if not same:
        raise SystemExit("eval set does not match the level-0 corrupted set")
    tr = assemble("train_20000", trf["amd"], trf["comp"],
                  gnn_rows(GNN_REF / "train_20000.parquet"))
    ev = assemble("eval_5000", evf["amd"], evf["comp"],
                  gnn_rows(GNN_REF / "eval_5000.parquet"))
    logger.info("train n=%d eval n=%d", tr["n"], ev["n"])

    cal_path = outdir / "_calibration.json"
    if cal_path.exists():
        cal = {k: tuple(v) for k, v in json.loads(cal_path.read_text()).items()}
    else:
        half = tr["n"] // 2
        a = {k: (v[:half] if k != "n" else half) for k, v in tr.items()}
        b = {k: (v[half:] if k != "n" else tr["n"] - half) for k, v in tr.items()}

        def calibrate(v):
            c_ev = cost(v, ev, tr)
            tau = weighted_quantile(c_ev, ot_plan(c_ev), 0.2)
            del c_ev
            c_tt = cost(v, a, b)
            p = float(ot_plan(c_tt)[c_tt <= tau].sum())
            return v, (float(tau), (1.0 - p) / max(p, 1e-8))

        cal = dict(Parallel(n_jobs=min(4, args.n_jobs))(
            delayed(calibrate)(v) for v in VARIANTS))
        cal_path.write_text(json.dumps(cal))
    for v in VARIANTS:
        logger.info("%-7s tau=%.5f M=%.4f", v, *cal[v])

    names = [f"corrupt_{c}_{l}" for c in CORRUPT for l in LEVELS] + \
        ["clean_test"] + GENERATORS
    if args.limit_sets:
        names = names[:args.limit_sets]
    Parallel(n_jobs=args.n_jobs, verbose=5)(
        delayed(score_set)(n, ev, tr, cal, outdir) for n in names)

    sets = {n: json.loads((outdir / f"{n}.json").read_text()) for n in names}
    summary = {}
    prior = json.load(open(PRIOR))
    pg = prior["gen_sets"]
    gens = [g for g in GENERATORS if g in sets]
    if gens:
        ref = np.array([sets[g]["gnn"]["total"] for g in gens])
        for v in VARIANTS[1:]:
            x = np.array([sets[g][v]["total"] for g in gens])
            summary[v] = {"kendall_tau_generators_vs_gnn": float(kendalltau(x, ref).statistic)}
        for v in ("exact_gold", "eucl_gold", "rext_gold"):
            x = np.array([pg[g][v]["total"] for g in gens])
            summary[v] = {"kendall_tau_generators_vs_gnn": float(kendalltau(x, ref).statistic)}
        summary["gnn_gold_prior_max_abs_diff"] = float(max(
            abs(sets[g]["gnn"]["total"] - pg[g]["gnn_gold"]["total"]) for g in gens))
    with open(out_json, "w") as fh:
        json.dump({"variants": VARIANTS, "k_amd": K_AMD, "random_dim": RANDOM_DIM,
                   "calibration": {v: {"tau": cal[v][0], "m": cal[v][1]} for v in VARIANTS},
                   "n_train": tr["n"], "n_eval": ev["n"], "summary": summary,
                   "gen_sets": sets}, fh, indent=1)
    logger.info("summary: %s", json.dumps(summary))
    logger.info("Wrote %s", out_json)


if __name__ == "__main__":
    main()
