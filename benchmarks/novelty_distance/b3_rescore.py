"""N3 rescore — consistent denominators + float64 distances.

Two issues in the stored learned metrics:
  1. learned AUCs used all 3000 unfiltered equiv queries while the R
     metrics used the 2996 ok subset. The extra 4 rows (sources
     [324, 688, 870, 2358]) are equiv copies of train structures that
     failed R featurization and are absent from every reference set —
     they legitimately look "novel" and penalise the learned AUCs.
  2. nn_distance ran in float32: for near-identical rows the
     ||a||²+||b||²-2a·b form catastrophically cancels at ~7e-4.

Here: same 2996 aligned equiv queries for every featurizer, NN
distances in float64 (scipy cdist). R-side entries are copied
unchanged (already on the aligned subset). Adds q95/max equiv stats.

Usage (xtaldist_env):
  python b3_rescore.py
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

from ndutils.paths import DATA_DIR  # noqa: E402
from ndutils.rfeatures import N_GAUSS, append_gauss, reucl_z  # noqa: E402
from ndutils.stats import memorization_auc  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger("b3rescore")

FEATS = DATA_DIR / "features" / "b3_mp20"


def nn64(query: np.ndarray, ref: np.ndarray) -> np.ndarray:
    return cdist(query.astype(np.float64), ref.astype(np.float64)).min(1)


def nn_metric(d_nv, d_eq):
    m = memorization_auc(d_nv, d_eq)
    m["q95_equiv"] = float(np.quantile(d_eq, 0.95))
    m["max_equiv"] = float(d_eq.max())
    m["n_equiv"] = int(len(d_eq))
    m["d_novel"] = d_nv.tolist()
    m["d_equiv"] = d_eq.tolist()
    return m


def r_side(n3_dir, eq_name, sfx):
    """eucl_fR / exact_R metrics for the caches at this scale."""
    cache = DATA_DIR / "n1_cache" / f"mp20_k50_w0.5{sfx}"
    d = np.load(cache / "train_20000.npz")
    F_a, ok = append_gauss(d["rows"], d["ok"], "train_20000")
    F_tr = F_a[ok]
    d = np.load(n3_dir / "mp20_novel_5000.npz")
    F_a, ok = append_gauss(d["rows"], d["ok"], "mp20_test_5000")
    F_nv = F_a[ok]
    gname = "equiv_sc" if eq_name.endswith("_sc.npz") else "equiv_iso"
    d = np.load(n3_dir / eq_name)
    F_a, ok = append_gauss(d["rows"], d["ok"], gname)
    F_eq = F_a[ok]
    mu, sd = F_tr[:, :-N_GAUSS].mean(0), \
        F_tr[:, :-N_GAUSS].std(0) + 1e-12
    F_tr_z, F_nv_z, F_eq_z = reucl_z(F_tr, mu, sd), \
        reucl_z(F_nv, mu, sd), reucl_z(F_eq, mu, sd)
    out = {}
    out["eucl_fR"] = nn_metric(nn64(F_nv_z, F_tr_z), nn64(F_eq_z, F_tr_z))
    out["exact_R"] = nn_metric(
        cdist(F_nv, F_tr, "chebyshev").min(1),
        cdist(F_eq, F_tr, "chebyshev").min(1))
    return out, len(F_tr), len(F_nv), len(F_eq)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", choices=["a0", "lc"], default="a0")
    args = ap.parse_args()
    sfx = "" if args.scale == "a0" else "_lc"
    n3_dir = DATA_DIR / f"n3_cache{sfx}"

    d = np.load(n3_dir / "mp20_equiv_3000.npz")
    _, ok_eq = append_gauss(d["rows"], d["ok"], "equiv_iso")
    pos = np.where(ok_eq)[0]
    logger.info("aligned equiv subset: %d/%d", len(pos), len(ok_eq))

    tr_df = pd.read_parquet(FEATS / "mp20_train.parquet")
    nv_df = pd.read_parquet(FEATS / "mp20_novel.parquet")
    cols = [c for c in tr_df.columns if c != "material_id"]

    tr = {c: np.stack([np.asarray(v, np.float64) for v in tr_df[c].values])
          for c in cols}
    nv = {c: np.stack([np.asarray(v, np.float64) for v in nv_df[c].values])
          for c in cols}

    for tag, eq_parquet, eq_npz, json_name in [
        ("iso", "equiv_iso.parquet", "mp20_equiv_3000.npz",
         "n3_memorization_auc_mp20.json"),
        ("sc", "equiv_sc.parquet", "mp20_equiv_3000_sc.npz",
         "n3_memorization_auc_mp20_supercell.json"),
    ]:
        eq_df = pd.read_parquet(FEATS / eq_parquet)
        assert len(eq_df) == len(ok_eq)
        metrics, n_tr, n_nv, n_eq = r_side(n3_dir, eq_npz, sfx)
        if sfx:
            results = {"dataset": "mp20", "scale": "lc",
                       "n_train": n_tr, "n_novel": n_nv, "n_equiv": n_eq,
                       "k_amd": 50, "w_chem": 0.5,
                       "supercell_equiv": tag == "sc",
                       "metrics": metrics}
        else:
            with open(DATA_DIR / json_name) as fh:
                results = json.load(fh)
            results["metrics"].update(metrics)
            results.update(n_train=n_tr, n_novel=n_nv, n_equiv=n_eq)

        for c in cols:
            eq = np.stack([np.asarray(v, np.float64)
                           for v in eq_df[c].values])[pos]
            d_nv = nn64(nv[c], tr[c])
            d_eq = nn64(eq, tr[c])
            m = memorization_auc(d_nv, d_eq)
            m["q95_equiv"] = float(np.quantile(d_eq, 0.95))
            m["max_equiv"] = float(d_eq.max())
            m["n_equiv"] = int(len(d_eq))
            m["d_novel"] = d_nv.tolist()
            m["d_equiv"] = d_eq.tolist()
            results["metrics"][f"learned:{c}"] = m
            logger.info("%s %-14s AUC=%.6f med_eq=%.2e q95=%.2e max=%.3f",
                        tag, c, m["auc"], m["median_equiv"],
                        m["q95_equiv"], m["max_equiv"])

        # same extra stats for the R-side entries
        for name in ("eucl_fR", "exact_R"):
            de = np.asarray(results["metrics"][name]["d_equiv"])
            results["metrics"][name]["q95_equiv"] = float(np.quantile(de, 0.95))
            results["metrics"][name]["max_equiv"] = float(de.max())
            results["metrics"][name]["n_equiv"] = int(len(de))
        results["note"] = (
            "learned metrics rescored in float64 on the 2996 aligned "
            "equiv subset (sources 324,688,870,2358 dropped — their "
            "parents failed featurization and are absent from all "
            "reference sets)")
        if sfx:
            results["note"] = (
                "all metrics computed on scale='lc' f_R caches; learned "
                "metrics are scale-independent and identical to the a0 "
                "rescore")
        out_name = json_name.replace(".json", f"{sfx}.json")
        with open(DATA_DIR / out_name, "w") as fh:
            json.dump(results, fh, indent=1)
        logger.info("updated %s", out_name)


if __name__ == "__main__":
    main()
