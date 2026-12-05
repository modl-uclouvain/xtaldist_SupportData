"""N6 (B6) — Retrieval baselines vs the E7 protocol.

E7's retrieval task re-run under each featurizer:
  DB     = 100k random alex_mp_20 structures
  queries = 300 random structures perturbed at 4 levels
           (symmetric lattice strain sigma_lat, Cartesian noise sigma_pos)
  report  MRR, top-1, top-10 per level

Featurizers: z-scored f_R (Euclidean), exact R metric, plus learned
baselines joined from --db-features parquet (cftd_gnn, mace_proj128).

Usage (xtaldist_env):
  python b6_retrieval.py --n-db 100000 --n-queries 300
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

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

from ndutils.paths import DATA_DIR, FIG_DIR, STATIC_EMB_H5  # noqa: E402
from ndutils.rfeatures import (  # noqa: E402
    N_GAUSS, append_gauss, load_static_embeddings, reucl_z)
from ndutils.structures import load_alex_mp20  # noqa: E402
from b1_tnovd_r import featurize, segwise_linf_cost  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger("b6")

# E7 perturbation grid
SIGMA_LAT = [0.0, 0.005, 0.01, 0.02]
SIGMA_POS = [0.0, 0.01, 0.02, 0.05]

VARIANT_NAMES = ["full", "no_lat", "no_gauss", "no_scale", "r_crys", "amd_only"]


def variant_keep_idx(name: str, k: int, ndim: int) -> np.ndarray:
    """Return index array of dims to keep for the given R-vector variant.

    R vector layout for a given k:
      [0]        log s   (crystal scale)
      [1:k+1]    AMD_shape
      [k+1]      log a_lat (lattice scale)
      [k+2:2k+2] lat_shape
      [2k+2:]    g_Pettifor (N_GAUSS = 5 dims)
    """
    lat_start = k + 1
    gauss_start = 2 * k + 2
    if name == "full":
        return np.arange(ndim)
    elif name in ("no_lat", "r_crys"):
        # drop lattice scale + lattice shape; keep crystal scale + AMD + Pettifor
        return np.r_[0:lat_start, gauss_start:ndim]
    elif name == "no_gauss":
        return np.arange(gauss_start)  # drop Pettifor block
    elif name == "no_scale":
        return np.r_[1:lat_start, lat_start + 1:ndim]  # drop log_s and log_a_lat
    elif name == "amd_only":
        return np.arange(1, k + 1)  # keep only AMD_shape
    else:
        raise ValueError(f"Unknown variant: {name}")


def perturb(struct, sigma_lat, sigma_pos, rng):
    from pymatgen.core import Lattice, Structure
    s = struct.copy()
    if sigma_lat > 0:
        e = rng.normal(size=(3, 3))
        e = (e + e.T) / 2
        e *= sigma_lat / (np.linalg.norm(e) + 1e-12)
        s.lattice = Lattice(np.asarray(s.lattice.matrix) @ (np.eye(3) + e))
    if sigma_pos > 0:
        c = np.asarray(s.cart_coords) + rng.normal(0, sigma_pos, (len(s), 3))
        s = Structure(s.lattice, [str(sp) for sp in s.species], c,
                      coords_are_cartesian=True)
    return s


def retrieval_metrics(db_feats, q_feats):
    """Euclidean-NN ranks of each query inside the DB (plus self-lookup
    guarded by identical-index check done by caller)."""
    d2 = ((db_feats * db_feats).sum(1)[None, :]
          + (q_feats * q_feats).sum(1)[:, None]
          - 2.0 * (q_feats @ db_feats.T))
    order = np.argsort(d2, axis=1)
    ranks = np.empty(len(q_feats), int)
    for i in range(len(q_feats)):
        # rank of the true match = index i inside db (queries come from db)
        ranks[i] = int(np.where(order[i] == i)[0][0]) + 1
    top1 = float((ranks == 1).mean())
    top10 = float((ranks <= 10).mean())
    mrr = float(np.mean(1.0 / ranks))
    return {"mrr": mrr, "top1": top1, "top10": top10,
            "median_rank": float(np.median(ranks))}


def learned_retrieval_ranks(db_mat, q_feats, q_idx, ok_q):
    """Ranks of each perturbed query's true source row inside the DB.

    db_mat : (n_db, d) learned features in filtered-db positional order
    q_feats: (n_queries, d) features of the perturbed query structures
    q_idx  : db index of each query's source structure
    ok_q   : full-length mask restricting scored queries to those whose
             R featurization succeeded (same denominator as the R rows)
    """
    ok_l = np.isfinite(db_mat).all(1)
    db_ref = db_mat[ok_l].astype(np.float64)
    ref_pos = np.where(ok_l)[0]
    pos_in_ref = {int(p): r for r, p in enumerate(ref_pos)}
    Q = q_feats.astype(np.float64)
    ok_q_l = np.isfinite(Q).all(1) & ok_q
    Qf = Q[ok_q_l]
    if len(Qf) == 0:
        return None
    src_idx = q_idx[np.where(ok_q_l)[0]]
    keep = np.array([int(s) in pos_in_ref for s in src_idx])
    Qf, src_idx = Qf[keep], src_idx[keep]
    ranks = np.empty(len(Qf), int)
    for r in range(len(Qf)):
        d2 = ((db_ref * db_ref).sum(1)
              + (Qf[r] * Qf[r]).sum() - 2.0 * (db_ref @ Qf[r]))
        order = np.argsort(d2)
        hit = np.where(order == pos_in_ref[int(src_idx[r])])[0]
        ranks[r] = int(hit[0]) + 1 if len(hit) else len(db_ref)
    return {"mrr": float(np.mean(1 / ranks)),
            "top1": float((ranks == 1).mean()),
            "top10": float((ranks <= 10).mean()),
            "n_queries": int(len(ranks))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-db", type=int, default=100000)
    ap.add_argument("--n-queries", type=int, default=300)
    ap.add_argument("--k-amd", type=int, default=50)
    ap.add_argument("--w-chem", type=float, default=0.5)
    ap.add_argument("--n-jobs", type=int, default=32)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--db-features", type=Path, default=None,
                    help="learned feats parquet aligned with the db pkl")
    ap.add_argument("--query-feats-dir", type=Path, default=None,
                    help="dir with per-level learned query parquets "
                         "{sigma_lat}_{sigma_pos}.parquet from "
                         "featurize_learned on the dumped query pkls; "
                         "learned scoring is skipped for missing levels")
    ap.add_argument("--scale", choices=["a0", "lc"], default="a0")
    ap.add_argument("--variant", default="full",
                    help="comma-separated list of R-vector variants to run; "
                         "choices: " + ",".join(VARIANT_NAMES))
    args = ap.parse_args()
    sfx = "" if args.scale == "a0" else "_lc"
    variants = [v.strip() for v in args.variant.split(",")]
    for v in variants:
        if v not in VARIANT_NAMES:
            raise SystemExit(f"Unknown variant '{v}'; choices: {VARIANT_NAMES}")
    is_ablation = set(variants) != {"full"}

    emb = load_static_embeddings(STATIC_EMB_H5)
    # deterministic DB sample (same n+seed as any learned-features run)
    db_s, _ = load_alex_mp20("train", n=args.n_db, seed=args.seed)
    cache_dir = DATA_DIR / f"n6_cache{sfx}"
    cache_dir.mkdir(exist_ok=True)

    logger.info("Featurizing DB (%d) ...", len(db_s))
    F_db, ok_db = featurize(db_s, emb, args.k_amd, args.w_chem, args.n_jobs,
                            scale=args.scale,
                            cache=cache_dir / f"db_{args.n_db}_r.npz")
    F_db, ok_db = append_gauss(F_db, ok_db, "n6_db")
    db_s = [s for s, o in zip(db_s, ok_db) if o]
    F_db = F_db[ok_db]

    # pkl for the learned-featurization job — after filtering, so rows
    # stay positional with F_db
    pkl_db = cache_dir / f"db_{len(db_s)}.pkl"
    if not pkl_db.exists():
        with open(pkl_db, "wb") as fh:
            pickle.dump({"structures": db_s,
                         "ids": [f"db_{i}" for i in range(len(db_s))]}, fh)
    mu, sd = F_db[:, :-N_GAUSS].mean(0), F_db[:, :-N_GAUSS].std(0) + 1e-12
    F_db_z = reucl_z(F_db, mu, sd)
    n = len(F_db)
    ndim = F_db.shape[1]
    logger.info("DB features %s, variants: %s", F_db.shape, variants)

    # Pre-compute per-variant DB slices and z-score stats
    variant_data = {}
    for vname in variants:
        keep = variant_keep_idx(vname, args.k_amd, ndim)
        F_db_vs = F_db[:, keep]
        mu_v = F_db_vs.mean(0)
        sd_v = F_db_vs.std(0) + 1e-12
        zm = np.zeros(ndim)
        zm[keep] = 1.0
        variant_data[vname] = {
            "keep": keep, "mu": mu_v, "sd": sd_v,
            "F_db_vs": F_db_vs,
            "F_db_m": F_db * zm[None, :],  # zero-masked for exact_R
            "zm": zm,
        }

    rng = np.random.default_rng(args.seed + 5)
    q_idx = rng.choice(n, args.n_queries, replace=False)
    query_src = [db_s[i] for i in q_idx]

    # learned features (aligned to the *filtered* db order)
    learned = {}
    if args.db_features and Path(args.db_features).exists():
        df = pd.read_parquet(args.db_features)
        # map material_id 'db_i' -> row in the filtered db order
        pos = {}
        for i, mid in enumerate(df["material_id"].astype(str)):
            if mid.startswith("db_"):
                pos[int(mid.split("_", 1)[1])] = i
        for col in df.columns:
            if col == "material_id":
                continue
            mat = np.full((n, len(df[col].iloc[0])), np.nan)
            for j, src in pos.items():
                if j < n:
                    mat[j] = np.asarray(df[col].iloc[src])
            if np.isfinite(mat).all(1).sum() > n // 2:
                learned[col] = mat
        logger.info("learned feature sets: %s", list(learned))

    meta = {"n_db": n, "n_queries": args.n_queries,
            "k_amd": args.k_amd, "w_chem": args.w_chem, "scale": args.scale,
            "grid": {"sigma_lat": SIGMA_LAT, "sigma_pos": SIGMA_POS},
            "variants": variants}
    # results["variants"][vname]["levels"] or results["levels"] for single full
    var_levels = {vname: [] for vname in variants}

    for sl, sp in zip(SIGMA_LAT, SIGMA_POS):
        qstructs = [perturb(s, sl, sp, rng) for s in query_src]
        qpkl = cache_dir / f"queries_{sl}_{sp}.pkl"
        if not qpkl.exists():
            with open(qpkl, "wb") as fh:
                pickle.dump({"structures": qstructs,
                             "ids": [f"q{i}" for i in range(len(qstructs))],
                             "db_idx": q_idx.tolist()}, fh)
        F_q, ok_q = featurize(qstructs, emb, args.k_amd, args.w_chem,
                              args.n_jobs, scale=args.scale,
                              cache=cache_dir / f"q_{sl}_{sp}_{args.n_queries}.npz")
        F_q, ok_q = append_gauss(F_q, ok_q, f"n6_queries_{sl}_{sp}_{args.n_queries}")
        F_q_full = F_q[ok_q]
        qi = np.where(ok_q)[0]

        for vname in variants:
            vd = variant_data[vname]
            row = {"sigma_lat": sl, "sigma_pos": sp, "n_ok": int(ok_q.sum())}

            # eucl: slice dims, z-score from scratch
            F_db_vs = vd["F_db_vs"]
            F_q_vs = F_q_full[:, vd["keep"]]
            F_db_z_v = (F_db_vs - vd["mu"]) / vd["sd"]
            F_q_z_v = (F_q_vs - vd["mu"]) / vd["sd"]
            d2 = ((F_db_z_v * F_db_z_v).sum(1)[None, :]
                  + (F_q_z_v * F_q_z_v).sum(1)[:, None]
                  - 2.0 * (F_q_z_v @ F_db_z_v.T))
            order_z = np.argsort(d2, axis=1)
            ranks = np.array([int(np.where(order_z[r] == q_idx[qi[r]])[0][0]) + 1
                              for r in range(len(qi))])
            row["eucl_fR"] = {"mrr": float(np.mean(1 / ranks)),
                              "top1": float((ranks == 1).mean()),
                              "top10": float((ranks <= 10).mean())}

            # exact R: zero out dropped dims, segwise_linf_cost as usual
            F_db_m = vd["F_db_m"]
            F_q_m = F_q_full * vd["zm"][None, :]
            ranks_x = []
            for r in range(len(qi)):
                cq = segwise_linf_cost(F_q_m[[r]], F_db_m, args.k_amd)[0]
                ranks_x.append(
                    int(np.where(np.argsort(cq) == q_idx[qi[r]])[0][0]) + 1)
            ranks_x = np.array(ranks_x)
            row["exact_R"] = {"mrr": float(np.mean(1 / ranks_x)),
                              "top1": float((ranks_x == 1).mean()),
                              "top10": float((ranks_x <= 10).mean())}

            # learned baselines (only for the full variant)
            if vname == "full" and args.query_feats_dir:
                qp = args.query_feats_dir / f"{sl}_{sp}.parquet"
                if qp.exists():
                    qdf = pd.read_parquet(qp)
                    for lname, mat in learned.items():
                        if lname not in qdf.columns:
                            continue
                        Q = np.stack([np.asarray(v) for v in qdf[lname].values])
                        rescore = learned_retrieval_ranks(mat, Q, q_idx, ok_q)
                        if rescore is not None:
                            row[lname] = rescore
                else:
                    logger.warning("no learned query feats for %s_%s — skipped",
                                   sl, sp)

            var_levels[vname].append(row)
            logger.info("lat=%.3f pos=%.3f [%s] eucl_fR:top1=%.3f exact_R:top1=%.3f",
                        sl, sp, vname,
                        row["eucl_fR"]["top1"], row["exact_R"]["top1"])

    # Build output structure
    if is_ablation:
        results = dict(meta)
        results["variant_results"] = {v: {"levels": var_levels[v]} for v in variants}
        out = DATA_DIR / f"n6_retrieval_ablation{sfx}.json"
    else:
        results = dict(meta)
        results["levels"] = var_levels["full"]
        out = DATA_DIR / f"n6_retrieval{sfx}.json"
    with open(out, "w") as fh:
        json.dump(results, fh, indent=1)
    logger.info("Wrote %s", out)

    if not is_ablation:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        keys = [k for k in results["levels"][0]
                if isinstance(results["levels"][0][k], dict)]
        lab = {"eucl_fR": "$R_{\\mathrm{eucl}}$", "exact_R": "$R$"}
        fig, ax = plt.subplots(figsize=(6.5, 4))
        xs = [r["sigma_pos"] for r in results["levels"]]
        for k in keys:
            ax.plot(xs, [r[k]["top10"] for r in results["levels"]], "o-",
                    label=lab.get(k, k))
            ax.plot(xs, [r[k]["mrr"] for r in results["levels"]], "s--", alpha=0.6)
        ax.set_xlabel("positional noise $\\sigma_{pos}$ (Å)")
        ax.set_ylabel("score")
        ax.set_ylim(0, 1.05)
        ax.legend(fontsize=8)
        ax.set_title(f"Perturbed-query retrieval vs 100k DB (n={n})")
        fig.tight_layout()
        for ext in ("pdf", "png"):
            fig.savefig(FIG_DIR / f"novelty_n6_retrieval{sfx}.{ext}", dpi=200)


if __name__ == "__main__":
    main()
