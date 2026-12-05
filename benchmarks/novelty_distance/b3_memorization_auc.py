"""N3 (B3) — Instance-level memorization detection (ROC-AUC).

For each featurizer, the 1-NN distance to the training set separates
*novel* structures (held-out test split) from *equivalent* ones
(rigid isometries of training members). AUC = probability a random
equivalent sits closer than a random novel one.

Featurizers: z-scored Euclidean f_R (variant A), exact R metric
(variant B). Learned baselines (cftd-GNN, MACE) join via
--learned-features (parquet from featurize_learned on the dumped pkls).

Usage (xtaldist_env):
  python b3_memorization_auc.py --dataset mp20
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

from ndutils import corruptions as corr  # noqa: E402
from ndutils.ot_metrics import pairwise_euclidean  # noqa: E402
from ndutils.paths import DATA_DIR, FIG_DIR, STATIC_EMB_H5  # noqa: E402
from ndutils.rfeatures import (  # noqa: E402
    N_GAUSS, append_gauss, load_static_embeddings, reucl_z)
from ndutils.stats import memorization_auc, nn_distance  # noqa: E402
from ndutils.structures import load_alex_mp20, load_mp20  # noqa: E402
from b1_tnovd_r import featurize, segwise_linf_cost  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger("b3")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="mp20", choices=["mp20", "alex_mp20"])
    ap.add_argument("--n-train", type=int, default=20000)
    ap.add_argument("--n-novel", type=int, default=5000)
    ap.add_argument("--n-equiv", type=int, default=3000)
    ap.add_argument("--k-amd", type=int, default=50)
    ap.add_argument("--w-chem", type=float, default=0.5)
    ap.add_argument("--n-jobs", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--learned-features", type=Path, nargs="*", default=None,
                    help="feature parquets from featurize_learned with "
                         "material_id in {train,novel,equiv}_i")
    ap.add_argument("--supercell-equiv", action="store_true",
                    help="make equivalent set supercells instead of isometries")
    args = ap.parse_args()

    emb = load_static_embeddings(STATIC_EMB_H5)
    rng = np.random.default_rng(args.seed)

    load = load_mp20 if args.dataset == "mp20" else load_alex_mp20
    train_s, _ = load("train", n=args.n_train, seed=args.seed)
    novel_s, _ = load("test", n=args.n_novel, seed=args.seed)
    equiv_src = [train_s[i] for i in rng.choice(len(train_s), args.n_equiv)]
    equiv_s = ([corr.make_supercell(s, rng) for s in equiv_src]
               if args.supercell_equiv
               else [corr.isometry(s, rng) for s in equiv_src])

    cache_dir = DATA_DIR / "n1_cache" / f"{args.dataset}_k{args.k_amd}_w{args.w_chem}"
    n3_dir = DATA_DIR / "n3_cache"
    n3_dir.mkdir(exist_ok=True)

    logger.info("Featurizing train/novel/equiv ...")
    F_tr, ok_tr = featurize(train_s, emb, args.k_amd, args.w_chem, args.n_jobs,
                            cache=cache_dir / f"train_{len(train_s)}.npz")
    F_nv, ok_nv = featurize(novel_s, emb, args.k_amd, args.w_chem, args.n_jobs,
                            cache=n3_dir / f"{args.dataset}_novel_{len(novel_s)}.npz")
    F_eq, ok_eq = featurize(equiv_s, emb, args.k_amd, args.w_chem, args.n_jobs,
                            cache=n3_dir / f"{args.dataset}_equiv_"
                                          f"{len(equiv_s)}"
                                          f"{'_sc' if args.supercell_equiv else ''}.npz")
    F_tr, ok_tr = append_gauss(F_tr, ok_tr, f"train_{len(train_s)}")
    F_nv, ok_nv = append_gauss(F_nv, ok_nv, f"{args.dataset}_test_5000")
    F_eq, ok_eq = append_gauss(
        F_eq, ok_eq, "equiv_sc" if args.supercell_equiv else "equiv_iso")
    train_s = [s for s, ok in zip(train_s, ok_tr) if ok]
    novel_s = [s for s, ok in zip(novel_s, ok_nv) if ok]
    equiv_s = [s for s, ok in zip(equiv_s, ok_eq) if ok]
    F_tr, F_nv, F_eq = F_tr[ok_tr], F_nv[ok_nv], F_eq[ok_eq]

    # dump per-role pkls for GPU baseline featurization
    for role, structs in (("train", train_s), ("novel", novel_s),
                          ("equiv", equiv_s)):
        with open(n3_dir / f"{args.dataset}_{role}.pkl", "wb") as fh:
            pickle.dump({"structures": structs,
                         "ids": [f"{role}_{i}" for i in range(len(structs))]},
                        fh)

    mu, sd = F_tr[:, :-N_GAUSS].mean(0), F_tr[:, :-N_GAUSS].std(0) + 1e-12
    F_tr_z, F_nv_z, F_eq_z = (reucl_z(F_tr, mu, sd), reucl_z(F_nv, mu, sd),
                            reucl_z(F_eq, mu, sd))

    results = {"dataset": args.dataset, "n_train": len(F_tr),
               "n_novel": len(F_nv), "n_equiv": len(F_eq),
               "k_amd": args.k_amd, "w_chem": args.w_chem,
               "supercell_equiv": args.supercell_equiv, "metrics": {}}

    # variant A: euclidean f_R
    d_nv = nn_distance(F_nv_z, F_tr_z)
    d_eq = nn_distance(F_eq_z, F_tr_z)
    results["metrics"]["eucl_fR"] = memorization_auc(d_nv, d_eq)
    results["metrics"]["eucl_fR"]["d_novel"] = d_nv.tolist()
    results["metrics"]["eucl_fR"]["d_equiv"] = d_eq.tolist()

    # variant B: exact R (segwise L-inf)
    d_nv_x = segwise_linf_cost(F_nv, F_tr, args.k_amd).min(1)
    d_eq_x = segwise_linf_cost(F_eq, F_tr, args.k_amd).min(1)
    results["metrics"]["exact_R"] = memorization_auc(d_nv_x, d_eq_x)
    results["metrics"]["exact_R"]["d_novel"] = d_nv_x.tolist()
    results["metrics"]["exact_R"]["d_equiv"] = d_eq_x.tolist()

    # learned baselines: three positional parquets (train, novel, equiv)
    # produced by featurize_learned on the dumped pkls, in that order
    if args.learned_features:
        dfs = [pd.read_parquet(fp) for fp in args.learned_features]
        feat_cols = [c for c in dfs[0].columns if c != "material_id"]
        for col in feat_cols:
            try:
                tr = np.stack(dfs[0][col].values)
                nv = np.stack(dfs[1][col].values)
                eq = np.stack(dfs[2][col].values)
            except Exception:
                continue
            keep_tr = np.isfinite(tr).all(1)
            keep_nv = np.isfinite(nv).all(1)
            keep_eq = np.isfinite(eq).all(1)
            tr, nv, eq = tr[keep_tr], nv[keep_nv], eq[keep_eq]
            if min(len(tr), len(nv), len(eq)) == 0:
                continue
            dn = nn_distance(nv, tr)
            de = nn_distance(eq, tr)
            results["metrics"][f"learned:{col}"] = memorization_auc(dn, de)
            results["metrics"][f"learned:{col}"]["d_novel"] = dn.tolist()
            results["metrics"][f"learned:{col}"]["d_equiv"] = de.tolist()

    for name, m in results["metrics"].items():
        logger.info("%-14s AUC=%.4f  (novel med=%.4f, equiv med=%.4f)",
                    name, m["auc"], m["median_novel"], m["median_equiv"])

    out = DATA_DIR / f"n3_memorization_auc_{args.dataset}"
    if args.supercell_equiv:
        out = out.with_name(out.name + "_supercell")
    with open(out.with_suffix(".json"), "w") as fh:
        json.dump(results, fh, indent=1)

    # ROC-style bar figure of AUCs
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = list(results["metrics"])
    aucs = [results["metrics"][n]["auc"] for n in names]
    fig, ax = plt.subplots(figsize=(5.5, 3.5))
    ax.bar(range(len(names)), aucs, color=["#2b6cb0", "#68d391"] + ["#a0a0a0"] * (len(names) - 2))
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=30, ha="right", fontsize=9)
    ax.set_ylabel("ROC-AUC (1-NN distance)")
    ax.set_ylim(0, 1.05)
    ax.axhline(0.5, ls="--", c="0.5", lw=0.8)
    ax.set_title("Memorization detection" + (" (supercell equiv.)" if args.supercell_equiv else ""))
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"novelty_n3_auc_{args.dataset}"
                    f"{'_sc' if args.supercell_equiv else ''}.{ext}", dpi=200)


if __name__ == "__main__":
    main()
