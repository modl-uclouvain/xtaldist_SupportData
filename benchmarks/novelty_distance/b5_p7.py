"""P7 (COMPUTE_PLAN_20261121.md): two polymorph-stability claims without stored data.

1. Held-out Spearman for R_stab^dual (F8). The dual distance is
     sqrt(dlog_lc^2 + dlog_a0^2 + (c * rms shape_lc)^2 + ||dg||_2^2)
   with c = 0.25 in the paper. Per-pair components are recomputed for the 997 T5.3 pairs
   (t5_3_pair_structures.pkl, same descriptors as b5_blocks.py: k=50, lambda=0.5,
   MatterVial-832), c is refit on each training fold of the same grouped 5-fold split as
   b5_cv_weights.py (groups = chemical system), and the held-out rho is reported; the fixed
   c = 0.25 is reported on the same folds.
2. Memorisation AUC (equivalence vs novel sets, n3 caches, lc scale) for R_w (F7), R_stab (F6)
   and R_stab^dual (F8). b5_blocks.py computed R_w and R_stab but only logged them.
   R_stab^dual needs both the lc and the a0 descriptors of every structure; the n3 caches
   hold lc (n3_cache_lc) and a0 (n3_cache) rows for the same structure lists.

Run (novelty_env):  python b5_p7.py --n-jobs 32  ->  data/n5_p7.json
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from pymatgen.core import Composition
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr
from sklearn.model_selection import GroupKFold

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

from b5_blocks import STRUCT_PKL, _rep_both  # noqa: E402
from ndutils.paths import DATA_DIR  # noqa: E402
from ndutils.rfeatures import N_GAUSS, append_gauss  # noqa: E402
from ndutils.stats import memorization_auc  # noqa: E402

K = 50
C_GRID = np.array([0.0, 0.05, 0.1, 0.15, 0.25, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0])
W_W = np.concatenate([[1.0], np.full(K, 0.25), [0.02], np.full(K, 0.01), np.ones(N_GAUSS)])
W_STAB = np.concatenate([[1.0], np.arange(1, K + 1, dtype=float) ** (-1 / 3), [0.01],
                         np.full(K, 0.01), np.ones(N_GAUSS)])


def dual_cv(n_jobs):
    payload = pickle.load(open(STRUCT_PKL, "rb"))
    reps = Parallel(n_jobs=n_jobs)(delayed(_rep_both)(s) for s in payload["structures"])
    rep = {m: r for m, r in zip(payload["ids"], reps) if r is not None}
    P = json.load(open(DATA_DIR / "n5_polymorph_stability_lc.json"))["pairs"]
    comp, dE, groups, d_stored = [], [], [], []
    for i, (a, b) in enumerate(zip(P["mat_id_A"], P["mat_id_B"])):
        if a not in rep or b not in rep:
            continue
        ra, rb = rep[a], rep[b]
        comp.append([abs(np.log(ra["lc"]["a0"]) - np.log(rb["lc"]["a0"])),
                     abs(np.log(ra["a0"]["a0"]) - np.log(rb["a0"]["a0"])),
                     float(np.linalg.norm(ra["lc"]["crystal_shape"] - rb["lc"]["crystal_shape"]))
                     / np.sqrt(K),
                     float(np.linalg.norm(ra["lc"]["gaussian"] - rb["lc"]["gaussian"]))])
        dE.append(abs(P["dE"][i]))
        groups.append(Composition(P["formula"][i]).chemical_system)
        d_stored.append(P["d_r_dual"][i])
    comp, dE, groups = np.asarray(comp), np.asarray(dE), np.asarray(groups)

    def dual(c):
        return np.sqrt(comp[:, 0] ** 2 + comp[:, 1] ** 2 + (c * comp[:, 2]) ** 2 + comp[:, 3] ** 2)

    check = float(np.max(np.abs(dual(0.25) - np.asarray(d_stored))))
    folds = []
    for tr, te in GroupKFold(n_splits=5).split(dE, groups=groups):
        rs = [spearmanr(dual(c)[tr], dE[tr]).statistic for c in C_GRID]
        c = float(C_GRID[int(np.nanargmax(rs))])
        folds.append({"c": c, "rho_train": float(np.nanmax(rs)),
                      "rho_test": float(spearmanr(dual(c)[te], dE[te]).statistic),
                      "rho_test_c025": float(spearmanr(dual(0.25)[te], dE[te]).statistic)})
    held = np.array([f["rho_test"] for f in folds])
    fixed = np.array([f["rho_test_c025"] for f in folds])
    return {"n_pairs": int(len(dE)), "n_groups": int(len(set(groups))),
            "max_abs_diff_vs_stored_d_r_dual": check, "c_grid": C_GRID.tolist(),
            "in_sample_rho_c025": float(spearmanr(dual(0.25), dE).statistic),
            "folds": folds, "held_out_rho_mean": float(held.mean()),
            "held_out_rho_sd": float(held.std(ddof=1)),
            "fixed_c025_rho_mean": float(fixed.mean()), "fixed_c025_rho_sd": float(fixed.std(ddof=1))}


def mem_auc():
    out = {}
    lc = DATA_DIR / "n1_cache" / "mp20_k50_w0.5_lc"
    a0 = DATA_DIR / "n1_cache" / "mp20_k50_w0.5"
    sets = {"train": ("train_20000.npz", "train_20000"),
            "novel": ("mp20_novel_5000.npz", "mp20_test_5000"),
            "iso": ("mp20_equiv_3000.npz", "equiv_iso"),
            "sc": ("mp20_equiv_3000_sc.npz", "equiv_sc")}

    def load(scale_dir, n3_dir, key):
        fn, gname = sets[key]
        path = scale_dir / fn if key == "train" else n3_dir / fn
        d = np.load(path)
        return append_gauss(d["rows"], d["ok"], gname)

    F = {key: {"lc": load(lc, DATA_DIR / "n3_cache_lc", key),
               "a0": load(a0, DATA_DIR / "n3_cache", key)} for key in sets}
    for key in sets:  # dual needs both scales on the same rows
        ok = F[key]["lc"][1] & F[key]["a0"][1]
        F[key] = {s: F[key][s][0][ok] for s in ("lc", "a0")}

    def dual_vec(Xlc, Xa0):
        # Euclidean form: [log lc, log a0, 0.25 * shape_lc / sqrt(K), g]
        return np.hstack([Xlc[:, :1], Xa0[:, :1], 0.25 * Xlc[:, 1:K + 1] / np.sqrt(K), Xlc[:, -N_GAUSS:]])

    tr = F["train"]
    for tag in ("iso", "sc"):
        eq, nv = F[tag], F["novel"]
        res = {}
        for name, fn, metric in (
                ("R_w", lambda X: X["lc"] * W_W, "chebyshev"),
                ("R_stab", lambda X: X["lc"] * W_STAB, "chebyshev"),
                ("R_stab_dual", lambda X: dual_vec(X["lc"], X["a0"]), "euclidean")):
            dnv = cdist(fn(nv), fn(tr), metric).min(1)
            deq = cdist(fn(eq), fn(tr), metric).min(1)
            m = memorization_auc(dnv, deq)
            res[name] = {"auc": float(m["auc"]), "median_equiv": float(m["median_equiv"]),
                         "q95_equiv": float(np.quantile(deq, 0.95)),
                         "median_novel": float(m["median_novel"]),
                         "n_equiv": int(len(deq)), "n_novel": int(len(dnv))}
        out[tag] = res
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-jobs", type=int, default=32)
    args = ap.parse_args()
    fp = DATA_DIR / "n5_p7.json"
    if fp.exists():
        raise FileExistsError(fp)
    out = {"dual_cv": dual_cv(args.n_jobs), "memorization_auc_lc": mem_auc()}
    fp.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
