"""N1 rescore — fixes the poisoned-cache run of b1_tnovd_r.py.

The original run cached corrupted-set features as
``{cname}_{lev:.2f}.npz`` without n_eval in the name. A 30-structure
test run wrote those caches first, so every corruption except
train_leak<=0.20 was scored on 30 structures (and train_leak's own
curve is stitched from 4991-row and 30-row caches).

This rescore reuses the ``gen_corrupt_{cname}_{lev}.npz`` caches, which
we verified row-wise to be corruptions of the *unfiltered* 5000-val
set under the same deterministic seed scheme (5000/5000 regenerated
structures match) — the same corrupted sets B2 scored. The two
train_leak levels missing a 5000-row cache (0.10, 0.20) are featurized
here on the same unfiltered base + train pool. Level 0.00 uses the
eval features directly for every corruption, giving a single shared
baseline.

Protocol (identical scoring to b1):
  cost   = Euclidean on z-scored f_R (eucl) or L-inf on raw f_R (exact)
  TNovD  = sum pi * [ReLU(d - tau) + M*ReLU(tau - d)]
  tau/M  = d2/9 rule + split-half equilibrium, or CFTD-style weighted
           quantile ("gold") — same four variants as b1.

Usage (xtaldist_env):
  python b1_rescore.py --n-jobs 16
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import zlib
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from scipy.spatial.distance import cdist

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

from ndutils import corruptions as corr  # noqa: E402
from ndutils.ot_metrics import (  # noqa: E402
    calibrate_tau, ot_plan, pairwise_euclidean, tnovd, weighted_quantile,
)
from ndutils.paths import DATA_DIR, FIG_DIR, STATIC_EMB_H5  # noqa: E402
from ndutils.rfeatures import (  # noqa: E402
    _pettifor, append_gauss, f_r_vector, load_rext,
    load_static_embeddings, r_descriptor, reucl_z,
)
from ndutils.structures import load_mp20  # noqa: E402
from b1_tnovd_r import LEVELS  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger("b1rescore")

K_AMD = 50
VARIANTS = ("eucl_d29", "eucl_gold", "exact_d29", "exact_gold",
            "rext_d29", "rext_gold")
REXT_CACHE = DATA_DIR / "rext_cache"
N_GAUSS = 5  # 5-sigma Pettifor detector block: ~0 on non-degenerate
             # crystals, so it stays raw — scaling it amplifies the
             # residual by ~1e6 and dominates the cost.  Faithful
             # convention: R vectors are [f_R(102) | g(5)] = 107-d,
             # Rext vectors are [157 blocks] with dims 152:157 swapped
             # to the same a0-scaled g via load_rext.


def rext_mixed(A, mu, sd):
    """z-score the graded dims; Gaussian block stays raw."""
    return np.hstack([(A[:, :-N_GAUSS] - mu) / sd, A[:, -N_GAUSS:]])


def load_cache(name: str, gname: str):
    d = np.load(CACHE / name)
    return append_gauss(d["rows"], d["ok"], gname)


def _feat_one(s, scale):
    """Per-worker lazy embedding load (loky workers re-import the module)."""
    global _EMB
    if _EMB is None:
        _EMB = (_pettifor() if _EMB_KIND == "pettifor"
                else load_static_embeddings(STATIC_EMB_H5))
    try:
        return f_r_vector(r_descriptor(s, _EMB, k=K_AMD, w_chem=0.5,
                                       scale=scale))
    except Exception:
        return None


_EMB = None
_EMB_KIND = "mv832"


def linf_cost(a: np.ndarray, b: np.ndarray, chunk: int = 512) -> np.ndarray:
    """Componentwise L-inf (Chebyshev) cost — identical to
    b1.segwise_linf_cost (max over blocks = max over all dims)."""
    out = np.empty((len(a), len(b)))
    for i0 in range(0, len(a), chunk):
        out[i0:i0 + chunk] = cdist(a[i0:i0 + chunk], b, "chebyshev")
    return out


def featurize_missing_train_leak(n_jobs: int, scale: str):
    """5000-row f_R caches for train_leak 0.10/0.20 on the unfiltered
    eval set + unfiltered train pool (same scheme as gen_corrupt_*)."""
    NEWCACHE.mkdir(exist_ok=True)
    missing = [l for l in (0.10, 0.20)
               if not (NEWCACHE / f"train_leak_{l:.2f}.npz").exists()]
    if not missing:
        return
    eval_s, _ = load_mp20("val", n=5000, seed=42)
    train_s, _ = load_mp20("train", n=20000, seed=42)
    for lev in missing:
        rng_c = np.random.default_rng(
            42 + 1000 * zlib.crc32(b"train_leak") + int(lev * 100))
        cstructs = corr.train_leak(eval_s, train_s, lev, rng_c)
        reps = Parallel(n_jobs=n_jobs)(
            delayed(_feat_one)(s, scale) for s in cstructs)
        ok = np.array([r is not None for r in reps])
        rows = np.full((len(reps), 2 * K_AMD + 2 + N_GAUSS), np.nan)
        for i, r in enumerate(reps):
            if r is not None:
                rows[i] = r
        dst = NEWCACHE / f"train_leak_{lev:.2f}.npz"
        np.savez_compressed(dst, rows=rows, ok=ok)
        logger.info("featurized train_leak %.2f -> %s (ok %d/%d)",
                    lev, dst, ok.sum(), len(ok))


def score_level(cname: str, lev: float, F_eval, F_train, mu, sd, cal,
                cache, newcache, R_eval, R_train, mu_r, sd_r):
    """One (corruption, level) -> {variant: (total, qual, mem)}."""
    if lev == 0.0:
        F_c = F_eval
        R_c = R_eval
    elif cname == "train_leak" and lev in (0.10, 0.20):
        d = np.load(newcache / f"train_leak_{lev:.2f}.npz")
        F_a, ok_f = append_gauss(d["rows"], d["ok"],
                                 f"rescore_train_leak_{lev:.2f}")
        F_c = F_a[ok_f]
        ra, ok_r = load_rext(f"rescore_train_leak_{lev:.2f}")
        R_c = ra[ok_r]
    else:
        d = np.load(cache / f"gen_corrupt_{cname}_{lev:.2f}.npz")
        F_a, ok_f = append_gauss(d["rows"], d["ok"],
                                 f"corrupt_{cname}_{lev:.2f}")
        F_c = F_a[ok_f]
        ra, ok_r = load_rext(f"corrupt_{cname}_{lev:.2f}")
        R_c = ra[ok_r]
    F_c_z = reucl_z(F_c, mu, sd)
    F_tr_z = reucl_z(F_train, mu, sd)
    ce = pairwise_euclidean(F_c_z, F_tr_z)
    cx = linf_cost(F_c, F_train)
    cr = pairwise_euclidean(rext_mixed(R_c, mu_r, sd_r),
                            rext_mixed(R_train, mu_r, sd_r))
    pi_e, pi_x, pi_r = ot_plan(ce), ot_plan(cx), ot_plan(cr)
    out = {"level": float(lev), "n_c": int(len(F_c))}
    for v, (tot, qu, me) in {
        "eucl_d29": tnovd(ce, pi_e, *cal["eucl_d29"]),
        "eucl_gold": tnovd(ce, pi_e, *cal["eucl_gold"]),
        "exact_d29": tnovd(cx, pi_x, *cal["exact_d29"]),
        "exact_gold": tnovd(cx, pi_x, *cal["exact_gold"]),
        "rext_d29": tnovd(cr, pi_r, *cal["rext_d29"]),
        "rext_gold": tnovd(cr, pi_r, *cal["rext_gold"]),
    }.items():
        out[f"tnovd_{v}"], out[f"qual_{v}"], out[f"mem_{v}"] = tot, qu, me
    return out


def main() -> None:
    global CACHE, NEWCACHE, _EMB_KIND
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-jobs", type=int, default=8)
    ap.add_argument("--scale", choices=["a0", "lc"], default="a0")
    ap.add_argument("--emb", choices=["mv832", "pettifor"], default="mv832",
                    help="site embedding for the chemical AMD augmentation")
    args = ap.parse_args()
    _EMB_KIND = args.emb
    etag = "" if args.emb == "mv832" else "_pettifor"
    sfx = "" if args.scale == "a0" else "_lc"
    CACHE = DATA_DIR / "n1_cache" / f"mp20_k50_w0.5{etag}{sfx}"
    NEWCACHE = DATA_DIR / f"n1_rescore_cache{etag}{sfx}"

    F_tr_all, ok_tr = load_cache("train_20000.npz", "train_20000")
    F_ev_all, ok_ev = load_cache("eval_5000.npz", "eval_5000")
    F_train, F_eval = F_tr_all[ok_tr], F_ev_all[ok_ev]
    mu, sd = (F_train[:, :-N_GAUSS].mean(0),
              F_train[:, :-N_GAUSS].std(0) + 1e-12)
    F_tr_z, F_ev_z = reucl_z(F_train, mu, sd), reucl_z(F_eval, mu, sd)
    ra, ok_ra = load_rext("train_20000")
    R_train = ra[ok_ra]
    ra, ok_ra = load_rext("eval_5000")
    R_eval = ra[ok_ra]
    mu_r, sd_r = (R_train[:, :-N_GAUSS].mean(0),
                  R_train[:, :-N_GAUSS].std(0) + 1e-12)
    R_tr_z, R_ev_z = (rext_mixed(R_train, mu_r, sd_r),
                      rext_mixed(R_eval, mu_r, sd_r))
    logger.info("train %s eval %s rext %s/%s", F_train.shape,
                F_eval.shape, R_train.shape, R_eval.shape)

    featurize_missing_train_leak(args.n_jobs, args.scale)

    # ── calibrations (same as b1) ─────────────────────────────────────
    logger.info("Calibration costs ...")
    half = len(F_train) // 2
    cost_ev_eucl = pairwise_euclidean(F_ev_z, F_tr_z)
    cost_tt_eucl = pairwise_euclidean(F_tr_z[:half], F_tr_z[half:])
    cost_ev_x = linf_cost(F_eval, F_train)
    cost_tt_x = linf_cost(F_train[:half], F_train[half:])

    logger.info("Calibration OT plans ...")
    tau_e_d29 = calibrate_tau(F_ev_z, F_tr_z)
    pi_tt = ot_plan(cost_tt_eucl)
    m_e_d29 = float(pi_tt[cost_tt_eucl > tau_e_d29].sum()
                    / max(pi_tt[cost_tt_eucl <= tau_e_d29].sum(), 1e-8))
    tau_x_d29 = calibrate_tau(None, None, cost_matrix=cost_ev_x)
    pi_tx = ot_plan(cost_tt_x)
    m_x_d29 = float(pi_tx[cost_tt_x > tau_x_d29].sum()
                    / max(pi_tx[cost_tt_x <= tau_x_d29].sum(), 1e-8))
    pi_ev_e = ot_plan(cost_ev_eucl)
    pi_ev_x = ot_plan(cost_ev_x)
    tau_e_gold = weighted_quantile(cost_ev_eucl, pi_ev_e, 0.2)
    tau_x_gold = weighted_quantile(cost_ev_x, pi_ev_x, 0.2)
    p_ce = float(pi_tt[cost_tt_eucl <= tau_e_gold].sum())
    m_e_gold = (1.0 - p_ce) / max(p_ce, 1e-8)
    p_cx = float(pi_tx[cost_tt_x <= tau_x_gold].sum())
    m_x_gold = (1.0 - p_cx) / max(p_cx, 1e-8)

    # Rext calibration — same two rules on the z-scored Rext costs
    cost_ev_r = pairwise_euclidean(R_ev_z, R_tr_z)
    cost_tt_r = pairwise_euclidean(R_tr_z[:len(R_train) // 2],
                                   R_tr_z[len(R_train) // 2:])
    tau_r_d29 = calibrate_tau(R_ev_z, R_tr_z)
    pi_tr = ot_plan(cost_tt_r)
    m_r_d29 = float(pi_tr[cost_tt_r > tau_r_d29].sum()
                    / max(pi_tr[cost_tt_r <= tau_r_d29].sum(), 1e-8))
    pi_ev_r = ot_plan(cost_ev_r)
    tau_r_gold = weighted_quantile(cost_ev_r, pi_ev_r, 0.2)
    p_cr = float(pi_tr[cost_tt_r <= tau_r_gold].sum())
    m_r_gold = (1.0 - p_cr) / max(p_cr, 1e-8)

    cal = {"eucl_d29": (tau_e_d29, m_e_d29),
           "eucl_gold": (tau_e_gold, m_e_gold),
           "exact_d29": (tau_x_d29, m_x_d29),
           "exact_gold": (tau_x_gold, m_x_gold),
           "rext_d29": (tau_r_d29, m_r_d29),
           "rext_gold": (tau_r_gold, m_r_gold)}
    for k_, v_ in cal.items():
        logger.info("%-11s tau=%.5f M=%.3f", k_, *v_)

    corrupt_names = ["train_leak", "gaussian_noise", "lattice_shear",
                     "supercell", "sub_random", "sub_group", "sub_pettifor"]
    tasks = [(c, float(l)) for c in corrupt_names for l in LEVELS]
    logger.info("Scoring %d (corruption, level) pairs ...", len(tasks))
    outs = Parallel(n_jobs=args.n_jobs, verbose=5)(
        delayed(score_level)(c, l, F_eval, F_train, mu, sd, cal,
                             CACHE, NEWCACHE, R_eval, R_train,
                             mu_r, sd_r)
        for c, l in tasks)

    out = DATA_DIR / f"n1_tnovd_r_mp20{etag}{sfx}.json"
    if out.exists():
        with open(out) as fh:
            results = json.load(fh)
    else:
        results = {}
    # Preserve non-R columns (e.g. gnn) already in the loaded JSON
    old_curves = results.get("curves", {})
    results.update({"dataset": "mp20", "scale": args.scale,
                    "emb": args.emb,
                    "n_train": len(F_train),
                    "n_eval": len(F_eval), "k_amd": K_AMD, "w_chem": 0.5,
                    "note": ("rescored on gen_corrupt_* caches (corruptions of "
                             "the unfiltered 5000-val set, same sets as B2); "
                             "level 0.00 shares the eval baseline for all "
                             "corruptions; substitution vocabularies restricted "
                             "to the static-embedding vocabulary; faithful "
                             "five-block R: R vectors are [f_R(102) | g(5)] "
                             "with the a0-scaled Pettifor Gaussian kept raw; "
                             "rext variants score Euclidean on dims 0:152 "
                             "z-scored by train + the same a0 Gaussian block "
                             "unscaled (near-null on non-degenerate crystals; "
                             "scaling it amplifies residue ~1e6x)"),
                    # keep non-R calibrations (e.g. gnn_* from b1_gnn_tnovd.py)
                    "calibration": {
                        **{k_: v for k_, v in results.get("calibration", {}).items()
                           if k_ not in cal},
                        **{k_: {"tau": v[0], "m": v[1]} for k_, v in cal.items()}},
                    "curves": {}})
    for cname in corrupt_names:
        old = old_curves.get(cname, {})
        new = results["curves"].setdefault(
            cname, {"level": [], "n_c": [],
                    **{f"tnovd_{v}": [] for v in VARIANTS},
                    **{f"qual_{v}": [] for v in VARIANTS},
                    **{f"mem_{v}": [] for v in VARIANTS}})
        for k_, v_ in old.items():
            if k_ not in new:
                new[k_] = v_
    for (cname, lev), row in zip(tasks, outs):
        c = results["curves"].setdefault(
            cname, {"level": [], "n_c": [],
                    **{f"tnovd_{v}": [] for v in VARIANTS},
                    **{f"qual_{v}": [] for v in VARIANTS},
                    **{f"mem_{v}": [] for v in VARIANTS}})
        c["level"].append(lev)
        c["n_c"].append(row["n_c"])
        for v in VARIANTS:
            for part in ("tnovd", "qual", "mem"):
                c[f"{part}_{v}"].append(row[f"{part}_{v}"])

    with open(out, "w") as fh:
        json.dump(results, fh, indent=1)
    logger.info("Wrote %s", out)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 4, figsize=(16, 7), sharex=True)
    titles = {"train_leak": "train leak", "gaussian_noise": "Gaussian noise",
              "lattice_shear": "lattice shear", "supercell": "supercell",
              "sub_random": "random subs.", "sub_group": "in-group subs.",
              "sub_pettifor": "Pettifor subs."}
    style = {"eucl_d29": ("o-", "$R_{\\mathrm{eucl}}$ (d2/9)", "#2b6cb0"),
             "eucl_gold": ("o-", "$R_{\\mathrm{eucl}}$ (gold.)", "#63b3ed"),
             "exact_d29": ("s--", "$R$ (d2/9)", "#b7791f"),
             "exact_gold": ("s--", "$R$ (gold.)", "#ecc94b")}
    for ax, cname in zip(axes.ravel(), corrupt_names):
        c = results["curves"][cname]
        for v, (ls, lab, col) in style.items():
            if f"tnovd_{v}" in c:
                ax.plot(c["level"], c[f"tnovd_{v}"], ls, label=lab, ms=3, color=col)
        ax.set_title(titles[cname], fontsize=10)
        ax.set_xlabel("corruption level")
        ax.grid(alpha=0.3)
    for ax in axes.ravel()[len(corrupt_names):]:
        ax.axis("off")
    axes[0, 0].set_ylabel("TNovD")
    axes[1, 0].set_ylabel("TNovD")
    axes[0, 0].legend(fontsize=8)
    fig.suptitle(f"TNovD with R descriptors (mp20, scale={args.scale})")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"novelty_n1_tnovd_r_mp20{etag}{sfx}.{ext}",
                    dpi=200)
    logger.info("Figure updated")


if __name__ == "__main__":
    main()
