"""N7 (B7) — Mode-collapse / distribution-shift detection.

Two distributional probes, each swept over severity:

  collapse   — fraction p of the "generated" set is replaced by
               isometry-augmented copies of a small mode set (m
               distinct structures). p -> 1 is full mode collapse onto
               m modes.
  shift      — generated set drawn entirely from a narrow subpopulation
               (single chemical system) while the reference covers the
               full dataset. p controls the narrowness (system size
               rank).

Scores: plain OT mean transport cost (W1) and TNovD total, on
z-scored f_R features and on the exact R ground cost. Optional learned
baseline via --learned-train/--learned-eval parquets.

Usage (xtaldist_env):
  python b7_mode_collapse.py --dataset mp20
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

from ndutils import corruptions as corr  # noqa: E402
from ndutils.ot_metrics import (  # noqa: E402
    calibrate_m, calibrate_tau, ot_plan, pairwise_euclidean, tnovd,
)
from ndutils.paths import DATA_DIR, FIG_DIR, STATIC_EMB_H5  # noqa: E402
from ndutils.rfeatures import (  # noqa: E402
    N_GAUSS, append_gauss, load_static_embeddings, reucl_z)
from ndutils.structures import load_alex_mp20, load_mp20  # noqa: E402
from b1_tnovd_r import featurize, segwise_linf_cost  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger("b7")

LEVELS = np.linspace(0.0, 1.0, 11)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="mp20", choices=["mp20", "alex_mp20"])
    ap.add_argument("--n-train", type=int, default=20000)
    ap.add_argument("--n-eval", type=int, default=5000)
    ap.add_argument("--n-modes", type=int, default=50)
    ap.add_argument("--k-amd", type=int, default=50)
    ap.add_argument("--w-chem", type=float, default=0.5)
    ap.add_argument("--n-jobs", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--only-shift", action="store_true",
                    help="skip the collapse sweep, reuse stored curve")
    ap.add_argument("--scale", choices=["a0", "lc"], default="a0")
    args = ap.parse_args()
    sfx = "" if args.scale == "a0" else "_lc"

    emb = load_static_embeddings(STATIC_EMB_H5)
    load = load_mp20 if args.dataset == "mp20" else load_alex_mp20
    train_s, train_lab = load("train", n=args.n_train, seed=args.seed)
    eval_s, eval_lab = load("test", n=args.n_eval, seed=args.seed)

    cache_dir = DATA_DIR / "n1_cache" / \
        f"{args.dataset}_k{args.k_amd}_w{args.w_chem}{sfx}"
    n7_dir = DATA_DIR / f"n7_cache{sfx}"
    n7_dir.mkdir(exist_ok=True)

    logger.info("Featurizing %d train + %d eval ...", len(train_s), len(eval_s))
    F_tr, ok_tr = featurize(train_s, emb, args.k_amd, args.w_chem, args.n_jobs,
                            scale=args.scale,
                            cache=cache_dir / f"train_{len(train_s)}.npz")
    F_ev, ok_ev = featurize(eval_s, emb, args.k_amd, args.w_chem, args.n_jobs,
                            scale=args.scale,
                            cache=n7_dir / f"{args.dataset}_eval_{len(eval_s)}.npz")
    F_tr, ok_tr = append_gauss(F_tr, ok_tr, f"train_{len(train_s)}")
    F_ev, ok_ev = append_gauss(F_ev, ok_ev, f"{args.dataset}_test_5000")
    train_s = [s for s, o in zip(train_s, ok_tr) if o]
    eval_s = [s for s, o in zip(eval_s, ok_ev) if o]
    eval_lab = eval_lab[np.asarray(ok_ev)] if hasattr(eval_lab, "__getitem__") else eval_lab
    F_tr, F_ev = F_tr[ok_tr], F_ev[ok_ev]

    mu, sd = F_tr[:, :-N_GAUSS].mean(0), F_tr[:, :-N_GAUSS].std(0) + 1e-12
    F_tr_z, F_ev_z = reucl_z(F_tr, mu, sd), reucl_z(F_ev, mu, sd)

    tau_e = calibrate_tau(F_ev_z, F_tr_z)
    h = len(F_tr_z) // 2
    m_e = calibrate_m(F_tr_z[:h], F_tr_z[h:], tau_e)
    cost_rr = segwise_linf_cost(F_ev, F_tr, args.k_amd)
    ds = np.partition(cost_rr, 2, axis=1)[:, :2]
    yt = (ds[:, 0] ** 2 <= ds[:, 1] ** 2 / 9.0).astype(float)
    tau_x = min(((np.mean(np.abs((ds[:, 0] <= t) - yt)), t)
                 for t in np.linspace(0, ds[:, 0].max(), 500)))[1]
    h2 = len(F_tr) // 2
    ct = segwise_linf_cost(F_tr[:h2], F_tr[h2:], args.k_amd)
    pt = ot_plan(ct)
    m_x = float(pt[ct > tau_x].sum() / max(pt[ct <= tau_x].sum(), 1e-8))
    logger.info("tau_e=%.4f M_e=%.3f | tau_x=%.4f M_x=%.3f", tau_e, m_e, tau_x, m_x)

    results = {"dataset": args.dataset, "n_modes": args.n_modes,
               "calibration": {"tau_eucl": tau_e, "m_eucl": m_e,
                               "tau_exact": tau_x, "m_exact": m_x},
               "curves": {}}
    out = DATA_DIR / f"n7_mode_collapse_{args.dataset}{sfx}.json"
    if args.only_shift and out.exists():
        prev = json.load(open(out))
        results["curves"]["collapse"] = prev["curves"]["collapse"]

    # ── collapse sweep ───────────────────────────────────────────────────────
    rng0 = np.random.default_rng(args.seed + 777)
    mode_src = [train_s[i] for i in rng0.choice(len(train_s), args.n_modes)]
    curve = {"level": [], "w1_eucl": [], "w1_exact": [],
             "tnovd_eucl": [], "tnovd_exact": []}
    for lev in ([] if args.only_shift else LEVELS):
        rng_c = np.random.default_rng(args.seed + 31_000 + int(lev * 100))
        n_coll = int(round(lev * len(eval_s)))
        gen = list(eval_s)
        if n_coll:
            idx = rng_c.choice(len(gen), n_coll, replace=False)
            src = rng_c.choice(len(mode_src), n_coll, replace=True)
            for i, j in zip(idx, src):
                gen[i] = corr.isometry(mode_src[j], rng_c)
        F_c_all, ok_c = featurize(gen, emb, args.k_amd, args.w_chem, args.n_jobs,
                                  scale=args.scale,
                                  cache=n7_dir / f"collapse_{lev:.2f}.npz")
        F_c_all, ok_c = append_gauss(F_c_all, ok_c, f"collapse_{lev:.2f}")
        F_c, F_c_z = F_c_all[ok_c], reucl_z(F_c_all[ok_c], mu, sd)

        ce = pairwise_euclidean(F_tr_z, F_c_z)
        pe = ot_plan(ce)
        te, _, _ = tnovd(ce, pe, tau_e, m_e)
        cx = segwise_linf_cost(F_c, F_tr, args.k_amd)
        px = ot_plan(cx)
        tx, _, _ = tnovd(cx, px, tau_x, m_x)
        curve["level"].append(float(lev))
        curve["w1_eucl"].append(float((pe * ce).sum()))
        curve["w1_exact"].append(float((px * cx).sum()))
        curve["tnovd_eucl"].append(te)
        curve["tnovd_exact"].append(tx)
        logger.info("collapse %.2f  W1_e=%.4f W1_x=%.4f  TNovD_e=%.4f TNovD_x=%.4f",
                    lev, curve["w1_eucl"][-1], curve["w1_exact"][-1], te, tx)
    if not args.only_shift:
        results["curves"]["collapse"] = curve

    # ── shift sweep: restrict gen to chemically defined subpopulations ───────
    # MP-20 chemical systems are too sparse for per-system splits at 5k;
    # use chemically meaningful restrictions instead.
    nel = np.array([len(s.composition.elements) for s in eval_s])
    has_O = np.array([any(str(e) == "O" for e in s.composition.elements)
                      for s in eval_s])
    INTERMETALLIC_ANIONS = {"N", "O", "S", "Se", "Te", "F", "Cl", "Br",
                            "I", "H", "P", "B", "C", "Si", "Ge", "As"}
    intermet = np.array([not any(str(e) in INTERMETALLIC_ANIONS
                                 for e in s.composition.elements)
                         for s in eval_s])
    subsets = {"binaries": nel == 2, "ternaries": nel == 3,
               "quaternaries+": nel >= 4, "oxides": has_O,
               "intermetallics": intermet}
    curve = {"rank": [], "w1_eucl": [], "w1_exact": [],
             "tnovd_eucl": [], "tnovd_exact": [], "system": [], "n": []}
    for rank, (sys_name, sel) in enumerate(subsets.items()):
        sel = np.asarray(sel)
        F_c, F_c_z = F_ev[sel], F_ev_z[sel]
        if len(F_c) < 20:
            continue
        ce = pairwise_euclidean(F_tr_z, F_c_z)
        pe = ot_plan(ce)
        te, _, _ = tnovd(ce, pe, tau_e, m_e)
        cx = segwise_linf_cost(F_c, F_tr, args.k_amd)
        px = ot_plan(cx)
        tx, _, _ = tnovd(cx, px, tau_x, m_x)
        curve["rank"].append(rank)
        curve["system"].append(str(sys_name))
        curve["n"].append(int(sel.sum()))
        curve["w1_eucl"].append(float((pe * ce).sum()))
        curve["w1_exact"].append(float((px * cx).sum()))
        curve["tnovd_eucl"].append(te)
        curve["tnovd_exact"].append(tx)
        logger.info("shift rank=%d %-18s n=%d  W1_e=%.4f W1_x=%.4f",
                    rank, sys_name, sel.sum(), curve["w1_eucl"][-1],
                    curve["w1_exact"][-1])
    # baseline: full eval set (rank=-1)
    ce = pairwise_euclidean(F_tr_z, F_ev_z); pe = ot_plan(ce)
    te, _, _ = tnovd(ce, pe, tau_e, m_e)
    cx = segwise_linf_cost(F_ev, F_tr, args.k_amd); px = ot_plan(cx)
    tx, _, _ = tnovd(cx, px, tau_x, m_x)
    curve["rank"].insert(0, -1); curve["system"].insert(0, "all")
    curve["n"].insert(0, int(len(F_ev)))
    curve["w1_eucl"].insert(0, float((pe * ce).sum()))
    curve["w1_exact"].insert(0, float((px * cx).sum()))
    curve["tnovd_eucl"].insert(0, te); curve["tnovd_exact"].insert(0, tx)
    results["curves"]["shift"] = curve

    # figure: shift panel uses category labels

    results["scale"] = args.scale
    out = DATA_DIR / f"n7_mode_collapse_{args.dataset}{sfx}.json"
    with open(out, "w") as fh:
        json.dump(results, fh, indent=1)
    logger.info("Wrote %s", out)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.5, 3.8))
    c = results["curves"]["collapse"]
    a1.plot(c["level"], np.asarray(c["w1_eucl"]) / c["w1_eucl"][0], "o-", ms=3, label="$W_1$ $R_{\\mathrm{eucl}}$")
    a1.plot(c["level"], np.asarray(c["w1_exact"]) / c["w1_exact"][0], "s--", ms=3, label="$W_1$ $R$")
    a1.set_xlabel(f"collapsed fraction (modes={args.n_modes})")
    a1.set_ylabel("relative transport cost")
    a1.set_title("Mode collapse")
    a1.legend(fontsize=8); a1.grid(alpha=0.3)
    s = results["curves"]["shift"]
    a2.bar(range(len(s["rank"])), s["w1_exact"], color="#b7791f")
    a2.set_xticks(range(len(s["rank"])))
    a2.set_xticklabels([f"{r}:{n}" for r, n in zip(s["rank"], s["system"])],
                      rotation=40, ha="right", fontsize=7)
    a2.set_ylabel("$W_1$ ($R$)")
    a2.set_title("Distribution shift to single systems")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"novelty_n7_collapse_{args.dataset}{sfx}.{ext}", dpi=200)


if __name__ == "__main__":
    main()
