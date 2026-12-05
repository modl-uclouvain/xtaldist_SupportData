"""N3 train-leak block ablation: TNovD per R-vector variant, L-inf and Euclidean forms.

Stages (resumable; each writes its own JSON):
  calibrate          tau, M per (variant, form) from MP-20 eval-vs-train and a train half split
  level --level-index i   train-leak set at LEVELS[i]: TNovD per (variant, form) and instance
                     recall (fraction of inserted train structures whose nearest-train distance
                     is <= tau)
  summarize          Spearman of TNovD vs leak level per (variant, form) -> n3_leak_ablation_lc.json

Each level uses its own RNG (seed + 1000 * level index), so levels are independent array tasks.

Usage (xtaldist_env):
  python b3_leak_ablation.py --stage calibrate --n-jobs 16
  python b3_leak_ablation.py --stage level --level-index $SLURM_ARRAY_TASK_ID --n-jobs 8
  python b3_leak_ablation.py --stage summarize
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_HERE.parent.parent / "src"))

from ndutils.ot_metrics import ot_plan, tnovd, weighted_quantile  # noqa: E402
from ndutils.paths import DATA_DIR, STATIC_EMB_H5  # noqa: E402
from ndutils.rfeatures import append_gauss, load_static_embeddings  # noqa: E402
from ndutils.structures import load_mp20  # noqa: E402
from ndutils import corruptions as corr  # noqa: E402
from b6_retrieval import VARIANT_NAMES, variant_keep_idx  # noqa: E402
from b1_tnovd_r import featurize, segwise_linf_cost  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger("b3leak")

LEVELS = [round(x, 2) for x in np.linspace(0.0, 1.0, 11)]
FORMS = ("linf", "eucl")
FEAT_CACHE = DATA_DIR / "n3_leak_ablation_cache"


def r_features(structs, name, emb, args):
    rows, ok = featurize(structs, emb, args.k_amd, args.w_chem, args.n_jobs,
                         cache=FEAT_CACHE / f"{name}.npz", scale=args.scale)
    rows, ok = append_gauss(rows, ok, f"n3_{name}")
    return rows, ok


def cost(form, A, B, keep, zm, mu, sd, k):
    if form == "linf":
        return segwise_linf_cost(A * zm, B * zm, k)
    a, b = (A[:, keep] - mu) / sd, (B[:, keep] - mu) / sd
    out = np.empty((len(a), len(b)))
    chunk = max(1, 10_000_000 // (len(b) + 1))
    bb = (b * b).sum(1)[None, :]
    for i in range(0, len(a), chunk):
        q = a[i:i + chunk]
        out[i:i + chunk] = np.sqrt(np.maximum((q * q).sum(1)[:, None] + bb - 2.0 * q @ b.T, 0))
    return out


def load_reference(emb, args, sfx):
    tr_s, _ = load_mp20("train", n=args.n_train, seed=args.seed)
    ev_s, _ = load_mp20("val", n=args.n_eval, seed=args.seed)
    F_tr, ok_tr = r_features(tr_s, f"train_{args.n_train}{sfx}", emb, args)
    F_ev, ok_ev = r_features(ev_s, f"eval_{args.n_eval}{sfx}", emb, args)
    return ([s for s, o in zip(tr_s, ok_tr) if o], F_tr[ok_tr],
            [s for s, o in zip(ev_s, ok_ev) if o], F_ev[ok_ev])


def variant_meta(F_tr, k):
    ndim = F_tr.shape[1]
    out = {}
    for v in VARIANT_NAMES:
        keep = variant_keep_idx(v, k, ndim)
        zm = np.zeros(ndim)
        zm[keep] = 1.0
        out[v] = dict(keep=keep, zm=zm, mu=F_tr[:, keep].mean(0), sd=F_tr[:, keep].std(0) + 1e-12)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["calibrate", "level", "summarize"], required=True)
    ap.add_argument("--level-index", type=int, default=None)
    ap.add_argument("--scale", choices=["a0", "lc"], default="lc")
    ap.add_argument("--k-amd", type=int, default=50)
    ap.add_argument("--w-chem", type=float, default=0.5)
    ap.add_argument("--n-jobs", type=int, default=8)
    ap.add_argument("--n-train", type=int, default=20000)
    ap.add_argument("--n-eval", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    sfx = "_lc" if args.scale == "lc" else ""
    tag = f"{args.n_train}_{args.n_eval}{sfx}"
    FEAT_CACHE.mkdir(exist_ok=True)
    score_dir = DATA_DIR / f"n3_leak_ablation_scores_{tag}"
    score_dir.mkdir(exist_ok=True)
    cal_path = score_dir / "_calibration.json"

    if args.stage == "summarize":
        cal = json.loads(cal_path.read_text())
        levels = {}
        for i, lv in enumerate(LEVELS):
            p = score_dir / f"level_{lv:.2f}.json"
            if p.exists():
                levels[f"{lv:.2f}"] = json.loads(p.read_text())
        assert levels, "no level files"
        summary = {}
        for v in VARIANT_NAMES:
            for form in FORMS:
                xs = [float(lv) for lv in levels]
                ys = [levels[lv][v][form]["total"] for lv in levels]
                rho, p = spearmanr(xs, ys)
                summary[f"{v}/{form}"] = {
                    "spearman_rho": float(rho), "pval": float(p),
                    "total": ys,
                    "instance_recall": [levels[lv][v][form]["instance_recall"] for lv in levels]}
        default_size = (args.n_train, args.n_eval) == (20000, 5000)
        out = DATA_DIR / (f"n3_leak_ablation{sfx}.json" if default_size else f"n3_leak_ablation_{tag}.json")
        out.write_text(json.dumps({
            "n_train": args.n_train, "n_eval": args.n_eval, "k_amd": args.k_amd, "scale": args.scale,
            "levels": list(levels), "variants": VARIANT_NAMES, "forms": FORMS,
            "calibration": cal, "summary": summary, "per_level": levels}, indent=1))
        for key, s in summary.items():
            logger.info("%-16s rho=%.3f recall@1.0=%s", key, s["spearman_rho"], s["instance_recall"][-1])
        logger.info("Wrote %s", out)
        return

    emb = load_static_embeddings(STATIC_EMB_H5)
    tr_s, F_tr, ev_s, F_ev = load_reference(emb, args, sfx)
    logger.info("train %d, eval %d", len(F_tr), len(F_ev))
    vm = variant_meta(F_tr, args.k_amd)

    if args.stage == "calibrate":
        cal = json.loads(cal_path.read_text()) if cal_path.exists() else {}
        half = len(F_tr) // 2
        for v in VARIANT_NAMES:
            for form in FORMS:
                key = f"{v}/{form}"
                if key in cal:
                    continue
                m = vm[v]
                c_ev = cost(form, F_ev, F_tr, m["keep"], m["zm"], m["mu"], m["sd"], args.k_amd)
                tau = float(weighted_quantile(c_ev, ot_plan(c_ev), 0.2))
                del c_ev
                c_tt = cost(form, F_tr[:half], F_tr[half:], m["keep"], m["zm"], m["mu"], m["sd"], args.k_amd)
                p = float(ot_plan(c_tt)[c_tt <= tau].sum())
                cal[key] = {"tau": tau, "M": (1.0 - p) / max(p, 1e-8)}
                cal_path.write_text(json.dumps(cal, indent=1))
                logger.info("%-16s tau=%.5f M=%.4f", key, tau, cal[key]["M"])
        return

    lv = LEVELS[args.level_index]
    dst = score_dir / f"level_{lv:.2f}.json"
    if dst.exists():
        logger.info("%s exists; skipping", dst)
        return
    cal = json.loads(cal_path.read_text())
    rng = np.random.default_rng(args.seed + 1000 * args.level_index)
    corrupted = corr.train_leak(list(ev_s), tr_s, lv, rng)
    leaked = np.array([c is not e for c, e in zip(corrupted, ev_s)])
    F_gen, ok_gen = r_features(corrupted, f"leakv2_{lv:.2f}_{tag}", emb, args)
    leaked_rows = leaked[ok_gen]
    F_gen = F_gen[ok_gen]
    logger.info("level %.2f: %d inserted, %d featurised (%d inserted)",
                lv, leaked.sum(), len(F_gen), leaked_rows.sum())
    res = {"level": lv, "n_gen": int(len(F_gen)), "n_inserted": int(leaked_rows.sum())}
    for v in VARIANT_NAMES:
        m = vm[v]
        res[v] = {}
        for form in FORMS:
            tau, M = cal[f"{v}/{form}"]["tau"], cal[f"{v}/{form}"]["M"]
            c = cost(form, F_gen, F_tr, m["keep"], m["zm"], m["mu"], m["sd"], args.k_amd)
            tot, qu, me = tnovd(c, ot_plan(c), tau, M)
            nn = c[leaked_rows].min(1) if leaked_rows.any() else np.array([])
            res[v][form] = {"total": float(tot), "qual": float(qu), "mem": float(me),
                            "instance_recall": float((nn <= tau).mean()) if len(nn) else None}
            del c
            logger.info("%-9s %-4s TNovD=%.4f recall=%s", v, form, tot, res[v][form]["instance_recall"])
    dst.write_text(json.dumps(res, indent=1))
    logger.info("Wrote %s", dst)


if __name__ == "__main__":
    main()
