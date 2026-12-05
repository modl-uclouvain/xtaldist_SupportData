"""N2 (B2) — training-free CFTD: R replaces MACE in the quality channel.

Two variants, both with no trained features:
  cftd_r_exact_tf  id = R-exact (segwise L-inf)  qual = R-eucl_z (scaled)
  cftd_r_eucl_tf   id = R-eucl_z                 qual = R-exact (scaled)

Both channels derive from the same 107-dim z-scored R features.  No MACE
projections or GNN embeddings are loaded.

Usage (xtaldist_env):
  python b2_cftd_r_tf.py --n-train 10000 --n-calib 5000 --n-jobs 16
"""

from __future__ import annotations

import argparse
import json
import logging
import pickle
import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_HERE.parent.parent / "src"))

from ndutils.ot_metrics import ot_plan, pairwise_euclidean, weighted_quantile  # noqa: E402
from ndutils.paths import DATA_DIR, STATIC_EMB_H5  # noqa: E402
from ndutils.rfeatures import N_GAUSS, append_gauss, load_static_embeddings  # noqa: E402
from b1_tnovd_r import featurize, segwise_linf_cost  # noqa: E402
from ndutils.structures import load_mp20  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger("b2_tf")

ALPHA = 0.5
BETA = 0.6
OUT = DATA_DIR / "n2_cftd_r_tf_mp20_lc.json"


def cftd_calibration(id_cost, qual_cost, beta=BETA):
    coupling = ALPHA * id_cost + (1.0 - ALPHA) * qual_cost
    pi = ot_plan(coupling)
    tail = 0.5 * (1.0 - beta)
    tau_mem = weighted_quantile(id_cost, pi, tail)
    tau_qual = weighted_quantile(qual_cost, pi, 1.0 - tail)
    mem_mask = id_cost <= tau_mem
    qual_mask = (qual_cost > tau_qual) & (~mem_mask)
    qual_mass = float((pi * (qual_cost - tau_qual) * qual_mask).sum())
    mem_mass = float((pi * (tau_mem - id_cost) * mem_mask).sum())
    m_balance = qual_mass / max(mem_mass, 1e-12)
    return tau_mem, tau_qual, m_balance


def cftd_score(id_cost, qual_cost, tau_mem, tau_qual, m_balance):
    coupling = ALPHA * id_cost + (1.0 - ALPHA) * qual_cost
    pi = ot_plan(coupling)
    mem_mask = id_cost <= tau_mem
    qual_mask = (qual_cost > tau_qual) & (~mem_mask)
    qual = float((pi * (qual_cost - tau_qual) * qual_mask).sum())
    mem = float((pi * (tau_mem - id_cost) * mem_mask).sum()) * m_balance
    return qual + mem, qual, mem


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-train", type=int, default=10000)
    ap.add_argument("--n-calib", type=int, default=5000)
    ap.add_argument("--k-amd", type=int, default=50)
    ap.add_argument("--w-chem", type=float, default=0.5)
    ap.add_argument("--n-jobs", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if OUT.exists():
        logger.warning("%s already exists; refusing to overwrite", OUT)
        sys.exit(0)

    emb = load_static_embeddings(STATIC_EMB_H5)
    cache_dir = DATA_DIR / "n1_cache" / f"mp20_k{args.k_amd}_w{args.w_chem}_lc"

    train_s, _ = load_mp20("train", n=args.n_train, seed=args.seed)
    calib_s, _ = load_mp20("val",   n=args.n_calib, seed=args.seed)

    logger.info("Featurizing train / calib ...")
    F_tr, ok_tr = featurize(train_s, emb, args.k_amd, args.w_chem, args.n_jobs,
                            cache=cache_dir / f"train_{len(train_s)}.npz")
    F_cal, ok_cal = featurize(calib_s, emb, args.k_amd, args.w_chem, args.n_jobs,
                              cache=cache_dir / f"calib_{len(calib_s)}.npz")
    F_tr,  ok_tr  = append_gauss(F_tr,  ok_tr,  f"train_{len(train_s)}")
    F_cal, ok_cal = append_gauss(F_cal, ok_cal, "eval_5000")
    F_tr  = F_tr[ok_tr]
    F_cal = F_cal[ok_cal]

    # z-score using train (drop Gaussian block which is already normalised)
    mu = F_tr[:, :-N_GAUSS].mean(0)
    sd = F_tr[:, :-N_GAUSS].std(0) + 1e-12

    def z(F):
        F_z = F.copy()
        F_z[:, :-N_GAUSS] = (F[:, :-N_GAUSS] - mu) / sd
        return F_z

    F_tr_z  = z(F_tr)
    F_cal_z = z(F_cal)

    # calibration cost matrices (calib × train)
    id_eucl  = pairwise_euclidean(F_cal_z, F_tr_z)          # L-2
    id_exact = segwise_linf_cost(F_cal, F_tr, args.k_amd)   # L-inf blocks

    # scale each by its own mean so coupling terms are balanced
    eucl_scale  = max(float(id_eucl.mean()),  1e-9)
    exact_scale = max(float(id_exact.mean()), 1e-9)
    qual_eucl  = id_eucl  / eucl_scale   * exact_scale   # eucl on exact scale
    qual_exact = id_exact / exact_scale  * eucl_scale    # exact on eucl scale

    calibrations = {
        "cftd_r_exact_tf": cftd_calibration(id_exact, qual_eucl),
        "cftd_r_eucl_tf":  cftd_calibration(id_eucl,  qual_exact),
    }
    for k, v in calibrations.items():
        logger.info("%-18s tau_mem=%.4f tau_qual=%.4f M=%.4f", k, *v)

    results = {
        "dataset": "mp20", "alpha": ALPHA, "beta": BETA,
        "eucl_scale": eucl_scale, "exact_scale": exact_scale,
        "calibration": {k: dict(zip(("tau_mem", "tau_qual", "m"), v))
                        for k, v in calibrations.items()},
        "gen_sets": {},
    }

    # score xtalmet gen sets
    gen_structs_dir = DATA_DIR / "gen_sets" / "mp20"
    gen_pkls = sorted(gen_structs_dir.glob("xtalmet_*.pkl"))
    logger.info("Scoring %d gen sets ...", len(gen_pkls))

    for pkl_path in gen_pkls:
        name = pkl_path.stem                      # e.g. "xtalmet_adit"
        gname = f"gen_{name}"
        with open(pkl_path, "rb") as fh:
            gstructs = pickle.load(fh)["structures"]
        F_g, ok_g = featurize(gstructs, emb, args.k_amd, args.w_chem, args.n_jobs,
                              cache=cache_dir / f"{gname}.npz")
        F_g, ok_g = append_gauss(F_g, ok_g, gname)
        F_g = F_g[ok_g]
        F_g_z = z(F_g)

        ge  = pairwise_euclidean(F_g_z, F_tr_z)
        gx  = segwise_linf_cost(F_g, F_tr, args.k_amd)
        qe  = ge  / eucl_scale  * exact_scale
        qx  = gx  / exact_scale * eucl_scale

        row = {
            "cftd_r_exact_tf": cftd_score(gx, qe, *calibrations["cftd_r_exact_tf"]),
            "cftd_r_eucl_tf":  cftd_score(ge, qx, *calibrations["cftd_r_eucl_tf"]),
        }
        results["gen_sets"][name] = {
            k: {"total": v[0], "qual": v[1], "mem": v[2]}
            for k, v in row.items()}
        logger.info("%-28s " + "  ".join(f"{k}={v[0]:.4f}" for k, v in row.items()), name)

    with open(OUT, "w") as fh:
        json.dump(results, fh, indent=1)
    logger.info("Wrote %s", OUT)


if __name__ == "__main__":
    main()
