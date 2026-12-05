"""E14 — per-structure retrieval gaps for novelty scoring.

For every MP-20 eval structure q (the same 5,000-row eval set used by
N1--N8), computes the retrieval gap against the 20,000-structure MP-20
train reference under two geometries:

  g_R(q)     = min_i ||f_R(q) - f_R(s_i)||_inf      (k=50, w=0.5, Lc;
               Gaussian block appended from the sidecar cache)
  g_elmam(q) = min_i [w_elm*d_elm(q,s_i) + w_am*d_am(q,s_i)]  (cSUN)

plus the two cSUN components (g_elm, g_am) for disagreement
attribution, and the index/material_id of the nearest reference
structure.

Spearman and Pearson correlations between g_R and g_elmam quantify the
instance-level agreement promised in the manuscript (set-level
agreement was already shown in the N1 addendum).  The largest rank
disagreements are reported with both component gaps so each can be
read as a geometric or a compositional disagreement.

Outputs
-------
  data/e14_cache/csun_train_20000.npz   cached cSUN vectors (P, A, ok)
  data/e14_cache/csun_eval_5000.npz     cached cSUN vectors (P, A, ok)
  data/e14_cache/e14_gaps_lc.csv        per-query gap table
  data/e14_cache/e14_summary_lc.json    correlations + disagreements

Usage (xtaldist_env):
    python b9_e14_novelty_gaps.py --n-jobs 16
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

from ndutils import csun  # noqa: E402
from ndutils.paths import DATA_DIR  # noqa: E402
from ndutils.rfeatures import append_gauss  # noqa: E402
from ndutils.structures import load_mp20  # noqa: E402
from scipy.spatial.distance import cdist  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger("b9e14")

OUT_DIR = DATA_DIR / "e14_cache"
SEED = 42


def linf_cost(a, b, chunk=512):
    out = np.empty((len(a), len(b)))
    for i0 in range(0, len(a), chunk):
        out[i0:i0 + chunk] = cdist(a[i0:i0 + chunk], b, "chebyshev")
    return out


def csun_cached(structures, name: str, n_jobs: int):
    """cSUN (P, A, ok) vectors, cached to OUT_DIR by ``name``."""
    f = OUT_DIR / f"csun_{name}.npz"
    if f.exists():
        d = np.load(f)
        return d["P"], d["A"], d["ok"]
    P, A, ok = csun.csun_vectors(structures, n_jobs)
    np.savez_compressed(f, P=P, A=A, ok=ok)
    return P, A, ok


def per_query_gaps(cost: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return cost.min(axis=1), cost.argmin(axis=1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", choices=["a0", "lc"], default="lc")
    ap.add_argument("--n-jobs", type=int, default=16)
    args = ap.parse_args()
    sfx = "" if args.scale == "a0" else "_lc"
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    cache = DATA_DIR / "n1_cache" / f"mp20_k50_w0.5{sfx}"

    # ---- reference -------------------------------------------------
    d = np.load(cache / "train_20000.npz")
    F_tr_a, ok_tr = append_gauss(d["rows"], d["ok"], "train_20000")
    train_s, train_lab = load_mp20("train", n=20000, seed=SEED)
    P_tr_all, A_tr_all, ok_c_tr = csun_cached(train_s, "train_20000",
                                            args.n_jobs)
    keep_tr = ok_tr & ok_c_tr
    F_tr, P_tr, A_tr = (F_tr_a[keep_tr], P_tr_all[keep_tr],
                        A_tr_all[keep_tr])
    tr_ids = train_lab["material_id"].to_numpy()[keep_tr]
    logger.info("reference: %d structures", len(F_tr))

    # ---- eval ------------------------------------------------------
    d = np.load(cache / "eval_5000.npz")
    F_ev_all, ok_ev0 = append_gauss(d["rows"], d["ok"], "eval_5000")
    eval_s, eval_lab = load_mp20("val", n=5000, seed=SEED)
    P_ev_all, A_ev_all, ok_c_ev = csun_cached(eval_s, "eval_5000",
                                            args.n_jobs)
    keep = ok_ev0 & ok_c_ev
    F_ev, P_ev, A_ev = F_ev_all[keep], P_ev_all[keep], A_ev_all[keep]
    lab = eval_lab[keep].reset_index(drop=True)
    logger.info("eval: %d kept of %d", len(F_ev), len(eval_s))

    # ---- costs -----------------------------------------------------
    w = json.load(open(DATA_DIR / f"n1_tnovd_r_mp20{sfx}.json"))[
        "csun_weights"]
    w_elm, w_am = w["w_elm"], w["w_am"]
    logger.info("cSUN weights w_elm=%.3f w_am=%.3f", w_elm, w_am)

    logger.info("cost: exact (f_R L-inf)")
    c_exact = linf_cost(F_ev, F_tr)
    logger.info("cost: elm + am (cSUN)")
    e_raw = csun.elm_cost(P_ev, P_tr)
    a_raw = csun.am_cost(A_ev, A_tr)
    c_elm = csun.norm01(e_raw)
    c_am = csun.norm01(a_raw)
    c_elmam = csun.elmam_cost(e_raw, a_raw, w_elm, w_am)

    g_R, nn_R = per_query_gaps(c_exact)
    g_elmam, nn_c = per_query_gaps(c_elmam)
    g_elm, _ = per_query_gaps(c_elm)
    g_am, _ = per_query_gaps(c_am)

    tab = pd.DataFrame({
        "material_id": lab["material_id"],
        "pretty_formula": lab["pretty_formula"],
        "spacegroup": lab["spacegroup.number"],
        "g_R": g_R, "g_elmam": g_elmam,
        "g_elm": g_elm, "g_am": g_am,
        "nn_idx_R": nn_R,
        "nn_idx_csun": nn_c,
        "nn_id_R": tr_ids[nn_R],
        "nn_id_csun": tr_ids[nn_c],
    })
    tab.to_csv(OUT_DIR / f"e14_gaps{sfx}.csv", index=False)

    rho = spearmanr(g_R, g_elmam)
    pr = pearsonr(g_R, g_elmam)

    # Rank disagreements: |rank_R - rank_csun| descending
    rk_R = pd.Series(g_R).rank().to_numpy()
    rk_C = pd.Series(g_elmam).rank().to_numpy()
    tab["rank_R"], tab["rank_csun"] = rk_R, rk_C
    tab["rank_gap"] = np.abs(rk_R - rk_C)
    disagr = (tab.sort_values("rank_gap", ascending=False)
              .head(20)[["material_id", "pretty_formula", "spacegroup",
                         "g_R", "g_elmam", "g_elm", "g_am",
                         "rank_R", "rank_csun", "nn_id_R",
                         "nn_id_csun"]])

    summary = {
        "n": int(len(tab)),
        "scale": args.scale,
        "csun_weights": {"w_elm": w_elm, "w_am": w_am},
        "spearman": {"rho": float(rho.statistic),
                     "pvalue": float(rho.pvalue)},
        "pearson": {"r": float(pr.statistic),
                    "pvalue": float(pr.pvalue)},
        "g_R": {"median": float(np.median(g_R)),
                "p95": float(np.quantile(g_R, 0.95)),
                "max": float(g_R.max())},
        "g_elmam": {"median": float(np.median(g_elmam)),
                    "p95": float(np.quantile(g_elmam, 0.95)),
                    "max": float(g_elmam.max())},
        "top_rank_disagreements": disagr.to_dict("records"),
    }
    with open(OUT_DIR / f"e14_summary{sfx}.json", "w") as fh:
        json.dump(summary, fh, indent=2)
    logger.info("Spearman rho=%.3f (n=%d)  Pearson r=%.3f",
                rho.statistic, len(tab), pr.statistic)
    logger.info("wrote %s", OUT_DIR)


if __name__ == "__main__":
    main()
