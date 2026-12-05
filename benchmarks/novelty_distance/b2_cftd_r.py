"""N2 (B2) — R as the identity featurizer F_id inside CFTD.

Faithful numpy port of CoarseFineTransportDistance with the fine/identity
part replaced:

  CFTD-GNN    reference: id = pretrained contrastive GNN features
  CFTD-R-eucl id = z-scored Euclidean distances on f_R vectors
  CFTD-R-exact id = exact R metric cost (segwise L-inf blocks)

The coarse part is always MACE-MP-0b3 projected features, scaled by the
mean train norm exactly as in the reference implementation.

Requires feature parquets from featurize_learned for train, calib and
each gen set (columns cftd_gnn + mace_proj128). Calibration runs on
train vs calib exactly like the reference (train as ref, calib as
query set).

Usage (xtaldist_env):
  python b2_cftd_r.py --dataset mp20 \
      --feats-dir data/features/b2  --gen-glob "corrupt_*.parquet"
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

from ndutils.ot_metrics import ot_plan, pairwise_euclidean, weighted_quantile  # noqa: E402
from ndutils.paths import DATA_DIR, FIG_DIR, STATIC_EMB_H5  # noqa: E402
from ndutils.rfeatures import (  # noqa: E402
    N_GAUSS, append_gauss, load_static_embeddings, reucl_z)
from ndutils.structures import load_alex_mp20, load_mp20  # noqa: E402
from b1_tnovd_r import featurize, segwise_linf_cost  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger("b2")

ALPHA = 0.5          # coupling weight (id vs qual)
BETA = 0.6           # goldilocks central mass


def cftd_calibration(id_cost, qual_cost, beta=BETA):
    """τ_mem, τ_qual, M from a ref-vs-calib cost pair (their convention)."""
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


def load_feat_parquet(path: Path) -> dict[str, np.ndarray]:
    """material_id -> {col: vector} for one featurize_learned output."""
    df = pd.read_parquet(path)
    out: dict[str, dict[str, np.ndarray]] = {}
    cols = [c for c in df.columns if c != "material_id"]
    for mid, row in zip(df["material_id"].astype(str), df.itertuples(index=False)):
        out[mid] = {c: np.asarray(getattr(row, c)) for c in cols}
    return out


def stack(feat_map: dict, ids: list[str], col: str):
    rows, keep = [], []
    for i, m in enumerate(ids):
        v = feat_map.get(m, {}).get(col)
        ok = v is not None and np.isfinite(v).all()
        rows.append(v if ok else None)
        keep.append(ok)
    ok = np.array(keep)
    mat = np.stack([r for r, k in zip(rows, keep) if k]) if ok.any() \
        else np.empty((0, 0))
    return mat, ok


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="mp20", choices=["mp20", "alex_mp20"])
    ap.add_argument("--train-split", default="train")
    ap.add_argument("--calib-split", default="val")
    ap.add_argument("--n-train", type=int, default=10000)
    ap.add_argument("--n-calib", type=int, default=5000)
    ap.add_argument("--k-amd", type=int, default=50)
    ap.add_argument("--w-chem", type=float, default=0.5)
    ap.add_argument("--n-jobs", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--feats-dir", type=Path, required=True,
                    help="dir with <name>.parquet featurize_learned outputs "
                         "for train, calib and each gen set")
    ap.add_argument("--gen-glob", default=None,
                    help="glob (in feats-dir) of gen-set parquets, e.g. "
                         "'corrupt_*.parquet' or 'xtalmet_*.parquet'")
    args = ap.parse_args()

    emb = load_static_embeddings(STATIC_EMB_H5)
    load = load_mp20 if args.dataset == "mp20" else load_alex_mp20
    train_s, _ = load(args.train_split, n=args.n_train, seed=args.seed)
    calib_s, _ = load(args.calib_split, n=args.n_calib, seed=args.seed)

    cache_dir = DATA_DIR / "n1_cache" / f"{args.dataset}_k{args.k_amd}_w{args.w_chem}"
    logger.info("Featurizing train/calib with R ...")
    F_tr, ok_tr = featurize(train_s, emb, args.k_amd, args.w_chem, args.n_jobs,
                            cache=cache_dir / f"train_{len(train_s)}.npz")
    F_cal, ok_cal = featurize(calib_s, emb, args.k_amd, args.w_chem, args.n_jobs,
                              cache=cache_dir / f"calib_{len(calib_s)}.npz")
    F_tr, ok_tr = append_gauss(F_tr, ok_tr, f"train_{len(train_s)}")
    F_cal, ok_cal = append_gauss(F_cal, ok_cal, "eval_5000")
    F_tr, F_cal = F_tr[ok_tr], F_cal[ok_cal]
    train_s = [s for s, o in zip(train_s, ok_tr) if o]
    calib_s = [s for s, o in zip(calib_s, ok_cal) if o]
    mu, sd = F_tr[:, :-N_GAUSS].mean(0), F_tr[:, :-N_GAUSS].std(0) + 1e-12

    # dump aligned pkls for the learned-featurization job (row{i} ids)
    import pickle
    gs_dir = DATA_DIR / "gen_sets" / args.dataset
    gs_dir.mkdir(parents=True, exist_ok=True)
    for name, structs in (("train", train_s), ("calib", calib_s)):
        with open(gs_dir / f"{name}.pkl", "wb") as fh:
            pickle.dump({"structures": structs,
                         "ids": [f"row{i}" for i in range(len(structs))]}, fh)

    # learned features for train + calib (parquets from the GPU job)
    tr_feats = load_feat_parquet(args.feats_dir / "train.parquet")
    cal_feats = load_feat_parquet(args.feats_dir / "calib.parquet")
    # material_id convention for featurize_learned pkl sources: row{i}
    tr_ids = [f"row{i}" for i in range(len(F_tr))]
    cal_ids = [f"row{i}" for i in range(len(F_cal))]

    G_tr, _ = stack(tr_feats, tr_ids, "cftd_gnn")
    M_tr, _ = stack(tr_feats, tr_ids, "mace_proj128")
    G_cal, _ = stack(cal_feats, cal_ids, "cftd_gnn")
    M_cal, _ = stack(cal_feats, cal_ids, "mace_proj128")
    logger.info("learned feats: GNN %s/%s  MACE %s/%s",
                G_tr.shape, G_cal.shape, M_tr.shape, M_cal.shape)
    mace_scale = float(np.linalg.norm(M_tr, axis=1).mean())

    # R-side costs for calibration
    F_tr_z, F_cal_z = reucl_z(F_tr, mu, sd), reucl_z(F_cal, mu, sd)
    id_eucl = pairwise_euclidean(F_cal_z, F_tr_z)          # (calib, train)
    id_exact = segwise_linf_cost(F_cal, F_tr, args.k_amd)  # note: (a,b) order

    # cost convention: (calib rows, train cols)
    qual_cost = pairwise_euclidean(M_cal, M_tr) / mace_scale
    gnn_cost = pairwise_euclidean(G_cal, G_tr)             # normalized already

    calibrations = {
        "cftd_gnn": cftd_calibration(gnn_cost, qual_cost),
        "cftd_r_eucl": cftd_calibration(id_eucl, qual_cost),
        "cftd_r_exact": cftd_calibration(id_exact, qual_cost),
    }
    for k_, v_ in calibrations.items():
        logger.info("%-14s tau_mem=%.4f tau_qual=%.4f M=%.4f", k_, *v_)

    results = {"dataset": args.dataset, "alpha": ALPHA, "beta": BETA,
               "mace_scale": mace_scale,
               "calibration": {k_: dict(zip(("tau_mem", "tau_qual", "m"), v_))
                               for k_, v_ in calibrations.items()},
               "gen_sets": {}}

    # ── score gen sets ───────────────────────────────────────────────────────
    # convention: featurize_learned consumed data/gen_sets/<dataset>/*.pkl
    # ({structures[,ids]}); same stem -> learned parquet + R npz cache.
    gen_structs_dir = DATA_DIR / "gen_sets" / args.dataset
    gen_paths = (sorted(args.feats_dir.glob(args.gen_glob))
                 if args.gen_glob else [])
    import pickle
    for gp in gen_paths:
        name = gp.stem
        pkl_path = gen_structs_dir / f"{name}.pkl"
        if not pkl_path.exists():
            logger.warning("no structures for %s — skipped", name)
            continue
        gfeats = load_feat_parquet(gp)
        with open(pkl_path, "rb") as fh:
            gstructs = pickle.load(fh)["structures"]

        F_g_all, ok_r = featurize(
            gstructs, emb, args.k_amd, args.w_chem, args.n_jobs,
            cache=cache_dir / f"gen_{name}.npz")
        gname = name if name.startswith("corrupt_") else f"gen_{name}"
        F_g_all, ok_r = append_gauss(F_g_all, ok_r, gname)
        gids = [f"row{i}" for i in range(len(gstructs))]
        _, ok_g = stack(gfeats, gids, "cftd_gnn")
        _, ok_m = stack(gfeats, gids, "mace_proj128")
        keep = ok_r & ok_g & ok_m
        order = np.where(keep)[0]
        G_g = np.stack([np.asarray(gfeats[gids[i]]["cftd_gnn"]) for i in order])
        M_g = np.stack([np.asarray(gfeats[gids[i]]["mace_proj128"]) for i in order])
        F_g = F_g_all[keep]
        F_g_z = reucl_z(F_g, mu, sd)

        ge = pairwise_euclidean(G_g, G_tr)
        qe = pairwise_euclidean(M_g, M_tr) / mace_scale
        ide = pairwise_euclidean(F_g_z, F_tr_z)
        idx_ = segwise_linf_cost(F_g, F_tr, args.k_amd)

        row = {
            "cftd_gnn": cftd_score(ge, qe, *calibrations["cftd_gnn"]),
            "cftd_r_eucl": cftd_score(ide, qe, *calibrations["cftd_r_eucl"]),
            "cftd_r_exact": cftd_score(idx_, qe, *calibrations["cftd_r_exact"]),
        }
        results["gen_sets"][name] = {
            k_: {"total": v[0], "qual": v[1], "mem": v[2]}
            for k_, v in row.items()}
        logger.info("%-28s " + "  ".join(
            f"{k_}={v[0]:.4f}" for k_, v in row.items()), name)

    out = DATA_DIR / f"n2_cftd_r_{args.dataset}.json"
    with open(out, "w") as fh:
        json.dump(results, fh, indent=1)
    logger.info("Wrote %s", out)


if __name__ == "__main__":
    main()
