"""N1 (B1) — R inside the Transport Novelty Distance.

Replicates the TNovD corruption battery with R descriptors as the
featurizer and, as a second variant, the exact R metric as OT ground
cost. Two featurizer-free contributions:

  variant A (f_R)     — coupling cost = Euclidean distance on
                        standardized f_R vectors (2k+2).
  variant B (exact-R) — coupling cost = componentwise L-inf distance on
                        the R tuple (log-scale blocks). No learned
                        features at all.

Corruptions (TNovD Fig. 5 protocol) on the eval split:
  train_leak, gaussian_noise, lattice_shear,
  substitutions {random, group, pettifor}, supercell.

Usage (xtaldist_env):
  python b1_tnovd_r.py --dataset mp20 --n-train 20000 --n-eval 5000
Outputs: data/n1_tnovd_r_<dataset>.json + figures/novelty_n1_tnovd_r.*.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from pymatgen.core import Element

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

from ndutils import corruptions as corr  # noqa: E402
from ndutils.ot_metrics import (  # noqa: E402
    calibrate_tau, ot_plan, pairwise_euclidean, tnovd, weighted_quantile,
)
from ndutils.paths import DATA_DIR, FIG_DIR, STATIC_EMB_H5  # noqa: E402
from ndutils.rfeatures import (  # noqa: E402
    N_GAUSS, append_gauss, f_r_vector, load_static_embeddings,
    r_descriptor, reucl_z)
from ndutils.structures import load_alex_mp20, load_mp20  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger("b1")

# corruption levels (fraction of replaced/noised/sheared data points)
LEVELS = np.linspace(0.0, 1.0, 11)


def featurize(structs, emb, k, w_chem, n_jobs, cache: Path | None = None,
              scale: str = "a0"):
    """f_R rows (list of vectors or None). Cached as .npz when ``cache``
    is given — featurization is the dominant cost of this benchmark."""
    if cache is not None and cache.exists():
        return np.load(cache)["rows"], np.load(cache)["ok"]
    from joblib import Parallel, delayed

    def _one(s):
        try:
            return f_r_vector(
                r_descriptor(s, emb, k=k, w_chem=w_chem, scale=scale))
        except Exception:
            return None

    reps = Parallel(n_jobs=n_jobs)(delayed(_one)(s) for s in structs)
    ok = np.array([r is not None for r in reps])
    dim = 2 * k + 2 + N_GAUSS
    rows = np.full((len(reps), dim), np.nan)
    for i, r in enumerate(reps):
        if r is not None:
            rows[i] = r
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, rows=rows, ok=ok)
    return rows, ok


def segwise_linf_cost(fa: np.ndarray, fb: np.ndarray, k: int) -> np.ndarray:
    """R metric cost: max over the five R blocks of blockwise L-inf.

    f_R = [log s | shape(k) | log a_lat | lat_shape(k) | g(5)]; the
    trailing dims are covered by the final column slice.
    Computed in column-chunks to bound memory.
    """
    n, m = len(fa), len(fb)
    out = np.empty((n, m))
    chunk = max(1, int(2.5e7 // (n * (k + 1))) or 1)  # ~200 MB blocks
    for j0 in range(0, m, chunk):
        jb = fb[j0:j0 + chunk]
        block = np.abs(fa[:, [0]] - jb[None, :, 0])
        blk = np.abs(fa[:, None, 1:k + 1] - jb[None, :, 1:k + 1]).max(2)
        np.maximum(block, blk, out=block)
        blk = np.abs(fa[:, [k + 1]] - jb[None, :, k + 1])
        np.maximum(block, blk, out=block)
        blk = np.abs(fa[:, None, k + 2:] - jb[None, :, k + 2:]).max(2)
        np.maximum(block, blk, out=block)
        out[:, j0:j0 + chunk] = block
    return out


def corrupt_set(base, train_pool, name, level, rng, pettifor_scale, allowed,
                sub_vocab=None):
    if name == "train_leak":
        return corr.train_leak(base, train_pool, level, rng)
    if name == "gaussian_noise":
        return [corr.gaussian_noise(s, 0.2 * level, rng) for s in base]
    if name == "lattice_shear":
        return [corr.lattice_shear(s, 0.1 * level, rng) for s in base]
    if name == "supercell":
        return [corr.make_supercell(s, rng) if rng.random() < level else s
                for s in base]
    if name.startswith("sub_"):
        mode = name.split("_", 1)[1]
        # pettifor: dataset-present elements (CFTD semantics); random/group:
        # the embedding vocabulary so featurisation cannot silently drop rows
        vocab = allowed if mode == "pettifor" else sub_vocab
        return [corr.substitute(s, prob=level, rng=rng, mode=mode,
                                pettifor_scale=pettifor_scale,
                                allowed=vocab) for s in base]
    raise ValueError(name)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="mp20",
                    choices=["mp20", "alex_mp20"])
    ap.add_argument("--train-split", default="train")
    ap.add_argument("--eval-split", default="val")
    ap.add_argument("--n-train", type=int, default=20000)
    ap.add_argument("--n-eval", type=int, default=5000)
    ap.add_argument("--k-amd", type=int, default=50)
    ap.add_argument("--w-chem", type=float, default=0.5)
    ap.add_argument("--n-jobs", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dump-corrupted", action="store_true",
                    help="also dump corrupted structures to pkl for GPU baselines")
    args = ap.parse_args()

    emb = load_static_embeddings(STATIC_EMB_H5)
    pettifor_scale = corr.load_pettifor_scale()

    # ── 1. Load + featurize train/eval ───────────────────────────────────────
    if args.dataset == "mp20":
        train_s, _ = load_mp20(args.train_split, n=args.n_train, seed=args.seed)
        eval_s, eval_lab = load_mp20(args.eval_split, n=args.n_eval, seed=args.seed)
    else:
        train_s, _ = load_alex_mp20(args.train_split, n=args.n_train, seed=args.seed)
        eval_s, eval_lab = load_alex_mp20(args.eval_split, n=args.n_eval, seed=args.seed)

    # CFTD restricts Pettifor substitutions to elements present in the dataset
    allowed = ({site.specie.symbol for s in eval_s[:2000] for site in s}
               & set(pettifor_scale.keys()))
    # random/group substitutions draw from the featurisable vocabulary so
    # featurisation failures cannot silently shrink the scored set
    sub_vocab = {sym for sym in emb
                 if Element(sym).Z <= 92}
    cache_dir = DATA_DIR / "n1_cache" / f"{args.dataset}_k{args.k_amd}_w{args.w_chem}"
    logger.info("Featurizing %d train + %d eval (f_R) ...", len(train_s), len(eval_s))
    F_tr_all, ok_tr = featurize(train_s, emb, args.k_amd, args.w_chem,
                              args.n_jobs, cache=cache_dir / f"train_{len(train_s)}.npz")
    F_ev_all, ok_ev = featurize(eval_s, emb, args.k_amd, args.w_chem,
                                args.n_jobs, cache=cache_dir / f"eval_{len(eval_s)}.npz")
    F_tr_all, ok_tr = append_gauss(F_tr_all, ok_tr, f"train_{len(train_s)}")
    F_ev_all, ok_ev = append_gauss(F_ev_all, ok_ev, f"eval_{len(eval_s)}")

    train_s = [s for s, ok in zip(train_s, ok_tr) if ok]
    eval_s = [s for s, ok in zip(eval_s, ok_ev) if ok]
    F_train = F_tr_all[ok_tr]
    F_eval = F_ev_all[ok_ev]
    logger.info("Features: train %s eval %s", F_train.shape, F_eval.shape)

    # standardize f_R on train statistics (Euclidean variant);
    # Gaussian dims stay raw (detector block, ~0 on real crystals)
    mu, sd = (F_train[:, :-N_GAUSS].mean(0),
              F_train[:, :-N_GAUSS].std(0) + 1e-12)
    F_tr_z = reucl_z(F_train, mu, sd)
    F_ev_z = reucl_z(F_eval, mu, sd)

    # ── 2. Calibrations ──────────────────────────────────────────────────────
    # d29 : reference d2/9 memorization rule + split-half equilibrium M.
    # gold: CFTD-style weighted-quantile tau on the coupled eval->train cost
    #       (robust: never degenerates to tau=0, M stays O(1)).
    logger.info("Calibrating tau / M ...")
    half = len(F_train) // 2
    cost_ev_eucl = pairwise_euclidean(F_ev_z, F_tr_z)    # (eval, train)
    cost_tt_eucl = pairwise_euclidean(F_tr_z[:half], F_tr_z[half:])
    cost_ev_x = segwise_linf_cost(F_eval, F_train, args.k_amd)
    cost_tt_x = segwise_linf_cost(F_train[:half], F_train[half:], args.k_amd)

    tau_e_d29 = calibrate_tau(F_ev_z, F_tr_z)
    pi_tt = ot_plan(cost_tt_eucl)
    m_e_d29 = float(pi_tt[cost_tt_eucl > tau_e_d29].sum()
                    / max(pi_tt[cost_tt_eucl <= tau_e_d29].sum(), 1e-8))
    tau_x_d29 = calibrate_tau(None, None, cost_matrix=cost_ev_x)
    pi_tx = ot_plan(cost_tt_x)
    m_x_d29 = float(pi_tx[cost_tt_x > tau_x_d29].sum()
                    / max(pi_tx[cost_tt_x <= tau_x_d29].sum(), 1e-8))

    tau_e_gold = weighted_quantile(cost_ev_eucl, ot_plan(cost_ev_eucl), 0.2)
    tau_x_gold = weighted_quantile(cost_ev_x, ot_plan(cost_ev_x), 0.2)
    p_ce = float(pi_tt[cost_tt_eucl <= tau_e_gold].sum())
    m_e_gold = (1.0 - p_ce) / max(p_ce, 1e-8)
    p_cx = float(pi_tx[cost_tt_x <= tau_x_gold].sum())
    m_x_gold = (1.0 - p_cx) / max(p_cx, 1e-8)
    logger.info("eucl : tau_d29=%.5f M_d29=%.2f | tau_gold=%.5f M_gold=%.2f",
                tau_e_d29, m_e_d29, tau_e_gold, m_e_gold)
    logger.info("exact: tau_d29=%.5f M_d29=%.2f | tau_gold=%.5f M_gold=%.2f",
                tau_x_d29, m_x_d29, tau_x_gold, m_x_gold)

    calib = {"eucl_d29": (tau_e_d29, m_e_d29),
             "eucl_gold": (tau_e_gold, m_e_gold),
             "exact_d29": (tau_x_d29, m_x_d29),
             "exact_gold": (tau_x_gold, m_x_gold)}

    # ── 3. Corruption battery ────────────────────────────────────────────────
    corrupt_names = ["train_leak", "gaussian_noise", "lattice_shear",
                     "supercell", "sub_random", "sub_group", "sub_pettifor"]
    results = {"dataset": args.dataset, "n_train": len(F_train),
               "n_eval": len(F_eval), "k_amd": args.k_amd,
               "w_chem": args.w_chem,
               "calibration": {k_: {"tau": v[0], "m": v[1]}
                               for k_, v in calib.items()},
               "curves": {}}

    dump_dir = DATA_DIR / "corrupted" / args.dataset
    if args.dump_corrupted:
        dump_dir.mkdir(parents=True, exist_ok=True)
        import pickle
        with open(dump_dir / "train_pool.pkl", "wb") as fh:
            pickle.dump({"structures": train_s}, fh)

    for cname in corrupt_names:
        curve = {"level": [],
                 **{f"tnovd_{v}": [] for v in calib},
                 **{f"qual_{v}": [] for v in calib},
                 **{f"mem_{v}": [] for v in calib}}
        import zlib
        for lev in LEVELS:
            # deterministic per-(corruption, level) seed: cached sets and
            # fresh runs produce identical corruptions
            seed_c = args.seed + 1000 * zlib.crc32(cname.encode()) + int(lev * 100)
            rng_c = np.random.default_rng(seed_c)
            cstructs = corrupt_set(eval_s, train_s, cname, float(lev), rng_c,
                                   pettifor_scale, allowed, sub_vocab)
            if args.dump_corrupted:
                import pickle
                with open(dump_dir / f"{cname}_{lev:.2f}.pkl", "wb") as fh:
                    pickle.dump({"structures": cstructs}, fh)

            F_c_all, ok_c = featurize(
                cstructs, emb, args.k_amd, args.w_chem, args.n_jobs,
                cache=cache_dir / f"{cname}_{lev:.2f}.npz")
            F_c_all, ok_c = append_gauss(
                F_c_all, ok_c, f"corrupt_{cname}_{lev:.2f}")
            F_c = F_c_all[ok_c]
            F_c_z = reucl_z(F_c, mu, sd)

            ce = pairwise_euclidean(F_tr_z, F_c_z)      # (train, corrupt)
            cx = segwise_linf_cost(F_c, F_train, args.k_amd)
            pi_e, pi_x = ot_plan(ce), ot_plan(cx)
            scores = {
                "eucl_d29": tnovd(ce, pi_e, *calib["eucl_d29"]),
                "eucl_gold": tnovd(ce, pi_e, *calib["eucl_gold"]),
                "exact_d29": tnovd(cx, pi_x, *calib["exact_d29"]),
                "exact_gold": tnovd(cx, pi_x, *calib["exact_gold"]),
            }
            curve["level"].append(float(lev))
            for v, (tot, qu, me) in scores.items():
                curve[f"tnovd_{v}"].append(tot)
                curve[f"qual_{v}"].append(qu)
                curve[f"mem_{v}"].append(me)
            logger.info("%-14s lev=%.2f  " + "  ".join(
                f"{v}={s[0]:.4f}" for v, s in scores.items()), cname, lev)
        results["curves"][cname] = curve

    out = DATA_DIR / f"n1_tnovd_r_{args.dataset}.json"
    with open(out, "w") as fh:
        json.dump(results, fh, indent=1)
    logger.info("Wrote %s", out)

    # ── 4. Figure ────────────────────────────────────────────────────────────
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 4, figsize=(16, 7), sharex=True)
    titles = {"train_leak": "train leak", "gaussian_noise": "Gaussian noise",
              "lattice_shear": "lattice shear", "supercell": "supercell",
              "sub_random": "random subs.", "sub_group": "in-group subs.",
              "sub_pettifor": "Pettifor subs."}
    style = {"eucl_d29": ("o-", "Euclid $f_R$ (d2/9)", "#2b6cb0"),
             "eucl_gold": ("o-", "Euclid $f_R$ (gold.)", "#63b3ed"),
             "exact_d29": ("s--", "exact $R$ (d2/9)", "#b7791f"),
             "exact_gold": ("s--", "exact $R$ (gold.)", "#ecc94b")}
    for ax, cname in zip(axes.ravel(), corrupt_names):
        c = results["curves"][cname]
        for v, (ls, lab, col) in style.items():
            ax.plot(c["level"], c[f"tnovd_{v}"], ls, label=lab, ms=3, color=col)
        ax.set_title(titles[cname], fontsize=10)
        ax.set_xlabel("corruption level")
        ax.grid(alpha=0.3)
    axes[0, 0].set_ylabel("TNovD")
    axes[1, 0].set_ylabel("TNovD")
    axes[0, -1].axis("off")
    axes[0, 0].legend(fontsize=8)
    axes[1, -1].axis("off")
    fig.suptitle(f"TNovD with R descriptors ({args.dataset})")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"novelty_n1_tnovd_r_{args.dataset}.{ext}", dpi=200)


if __name__ == "__main__":
    main()
