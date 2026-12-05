"""N5 addendum — held-out stability weights (E4).

The stability-weighted R variants in b5_blocks (R_w, R_stab) were tuned
on the same 997 polymorph pairs they are scored on.  Here the block
weights are refit by grouped 5-fold cross-validation over chemical
systems (all pairs sharing a composition stay in one fold), and the
held-out Spearman rank correlation vs |dE_hull| is reported next to
|d log s| alone and the unweighted full R.  If the held-out correlation
overlaps the scale term's, the gain is attribution, not fit.

Weight families (same max-of-blocks form as b5_blocks):
  R_w(w1,w2,w3)  max(d_log_s, w1*d_crys, w2*d_log_lat, w3*d_lat, d_gauss)
  R_stab(w)      max(d_log_s, d_crys_eq, w*d_r_lattice, d_gauss)

Reads the per-block pair distances already stored in
``data/n5_polymorph_stability{,_lc}.json`` — no featurization.

Usage (xtaldist_env):
  python b5_cv_weights.py            # both scales that have a json
"""

from __future__ import annotations

import argparse
import itertools
import json
import logging
import sys
from pathlib import Path

import numpy as np
from pymatgen.core import Composition
from scipy.stats import spearmanr
from sklearn.model_selection import GroupKFold

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

from ndutils.paths import DATA_DIR  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger("b5cv")

GRID = np.array([1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3, 1.0])


def r_w(d, w):
    return np.maximum.reduce(
        [d["d_log_s"], w[0] * d["d_crys"], w[1] * d["d_log_lat"],
         w[2] * d["d_lat"], d["d_gauss"]])


def r_stab(d, w):
    lat = np.maximum(d["d_log_lat"], d["d_lat"])
    return np.maximum.reduce(
        [d["d_log_s"], d["d_crys_eq"], w * lat, d["d_gauss"]])


def fit_eval(d, dE, tr, te, predict, grid):
    """argmax-Spearman weights on the train fold; held-out rho."""
    best, best_r = None, -np.inf
    for w in grid:
        r = spearmanr(predict(d, w)[tr], dE[tr]).statistic
        if np.isfinite(r) and r > best_r:
            best, best_r = w, r
    rho_tr = spearmanr(predict(d, best)[tr], dE[tr]).statistic
    rho_te = spearmanr(predict(d, best)[te], dE[te]).statistic
    return best, float(rho_tr), float(rho_te)


def run_scale(json_path: Path) -> dict:
    src = json.load(open(json_path))
    P = src["pairs"]
    dE = np.abs(np.asarray(P["dE"], float))
    d = {b: np.asarray(P[b], float)
         for b in ("d_log_s", "d_crys", "d_crys_eq", "d_log_lat",
                   "d_lat", "d_gauss")}
    systems = np.array([Composition(f).chemical_system
                        for f in P["formula"]])
    logger.info("%s: %d pairs, %d chemical systems",
                json_path.name, len(dE), len(set(systems)))

    out = {"source": json_path.name, "n_pairs": int(len(dE)),
           "n_groups": int(len(set(systems))), "grid": GRID.tolist(),
           "point_estimates": {}, "models": {}}
    for name, arr in (("d_log_s", d["d_log_s"]),
                      ("d_r_full", np.asarray(P["d_r_full"], float))):
        out["point_estimates"][name] = float(spearmanr(arr, dE).statistic)

    gkf = GroupKFold(n_splits=5)
    # fixed (unfitted) scores on the same test folds, for paired comparison
    fixed = ("d_log_s", "d_crys_eq", "d_r_full", "d_r_weighted",
             "d_r_shell_eq", "d_r_dual")
    out["fold_baselines"] = {
        name: [float(spearmanr(np.asarray(P[name], float)[te],
                               dE[te]).statistic)
               for _, te in gkf.split(dE, groups=systems)]
        for name in fixed}
    specs = {
        "r_w": (r_w, np.array(list(itertools.product(GRID, repeat=3)))),
        "r_stab": (r_stab, GRID[:, None]),
    }
    for name, (predict, grid) in specs.items():
        folds = []
        for tr, te in gkf.split(dE, groups=systems):
            w, r_tr, r_te = fit_eval(d, dE, tr, te, predict, grid)
            folds.append({"weights": np.asarray(w).tolist(),
                          "rho_train": r_tr, "rho_test": r_te})
        held = np.array([f["rho_test"] for f in folds])
        # full-data refit for reference
        w_full, r_full, _ = fit_eval(d, dE, np.arange(len(dE)),
                                     np.arange(len(dE)), predict, grid)
        out["models"][name] = {
            "folds": folds,
            "held_out_rho_mean": float(held.mean()),
            "held_out_rho_sd": float(held.std()),
            "refit_weights_full": np.asarray(w_full).tolist(),
            "full_data_rho": float(r_full)}
        logger.info("%s held-out rho = %.4f +/- %.4f  (refit %s)",
                    name, held.mean(), held.std(), np.asarray(w_full))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    args = ap.parse_args()
    for json_path in sorted(DATA_DIR.glob("n5_polymorph_stability*.json")):
        if "cv" in json_path.name:
            continue
        sfx = "" if json_path.stem.endswith("stability") else "_lc"
        res = run_scale(json_path)
        res["scale"] = "a0" if not sfx else "lc"
        out = DATA_DIR / f"n5_stability_cv{sfx}.json"
        with open(out, "w") as fh:
            json.dump(res, fh, indent=1)
        logger.info("wrote %s", out)


if __name__ == "__main__":
    main()
