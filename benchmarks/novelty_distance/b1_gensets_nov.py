"""N1 addendum -- cSUN-style instance-level novelty + uniqueness battery.

Computes, for every corruption level, the N7 mode-collapse sweep, and
the N7 chemical-subpopulation shift:

  novelty   N = mean distance to the nearest of the 20k MP-20 train
            structures   (cSUN instance-level novelty)
  uniqueness U = mean pairwise distance within the set  (cSUN)

under five geometries:
  eucl   — Euclidean on z-scored f_R
  exact  — componentwise L-inf on raw f_R
  gnn    — Euclidean on the reference contrastive-GNN embedding
  rext   — Euclidean on Rext with dims 0:152 train-z-scored and the
           5-dim Gaussian block unscaled (rext_featurize.py caches)
  elmam  — the cSUN combined distance 0.78*d_elm + 0.22*d_am, with
           d_elm the Pettifor-scale ElMD (cumsum city-block, verified
           against ElMD.elmd) and d_am the L-inf distance of
           pure-geometry AMD(100), each normalised d'/(1+d').
           Weights are recomputed on the clean eval pairwise stds
           (Negishi et al. report ~0.78/0.22 on MP-20 test).

Every geometry is scored on the same rows — the intersection of the
f_R ``ok`` mask, the finite-GNN mask and the cSUN mask — so columns are
directly comparable (this closes the survivorship gap where GNN
previously scored all 5000 rows while R scored ~2700 on substituted
sets).

Features: gen_corrupt_* caches + gen_sets pkls (corrupt sets and the
regenerated train_leak 0.10/0.20 sets), n7_cache*_lc collapse npz +
collapse_*_structs.pkl + features/n7_collapse parquets for the GNN
collapse column, b2_mp20 GNN parquets.

Results merge into data/n1_tnovd_r_mp20<sfx>.json under
"nov_curves", "nov_collapse", "nov_shift" and "csun_weights".

Usage (xtaldist_env):
  python b1_gensets_nov.py --scale lc --n-jobs 16
"""

from __future__ import annotations

import argparse
import json
import logging
import pickle
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.spatial.distance import cdist

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

from ndutils import corruptions as corr  # noqa: E402
from ndutils import csun  # noqa: E402
from ndutils.ot_metrics import pairwise_euclidean  # noqa: E402
from ndutils.paths import DATA_DIR  # noqa: E402
from ndutils.rfeatures import append_gauss, load_rext, reucl_z  # noqa: E402
from ndutils.structures import load_mp20  # noqa: E402
from b1_tnovd_r import LEVELS  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger("b1nov")

CORRUPT = ["train_leak", "gaussian_noise", "lattice_shear", "supercell",
           "sub_random", "sub_group", "sub_pettifor"]
FEAT_DIR = DATA_DIR / "features"
GEN_DIR = DATA_DIR / "gen_sets" / "mp20"
REXT_DIR = DATA_DIR / "rext_cache"
N_GAUSS = 5  # 5-sigma Pettifor detector block kept raw (see b1_rescore)


def rext_mixed(A, mu, sd):
    """z-score graded dims 0:152; Gaussian block stays raw."""
    return np.hstack([(A[:, :-N_GAUSS] - mu) / sd, A[:, -N_GAUSS:]])
SEED = 42


def gnn_col(path: Path) -> np.ndarray:
    return np.vstack(pd.read_parquet(path)["cftd_gnn"])


def linf_cost(a, b, chunk=512):
    out = np.empty((len(a), len(b)))
    for i0 in range(0, len(a), chunk):
        out[i0:i0 + chunk] = cdist(a[i0:i0 + chunk], b, "chebyshev")
    return out


def uniq_eucl(A):
    return csun.uniqueness(pairwise_euclidean(A, A))


def score_set(F_c, G_c, P_c, A_c, R_c, F_tr, mu, sd, G_tr, P_tr, A_tr,
              R_tr, w_elm, w_am):
    """Novelty + uniqueness of one set under all five geometries."""
    F_c_z = reucl_z(F_c, mu, sd)
    e_raw = csun.elm_cost(P_c, P_tr)
    a_raw = csun.am_cost(A_c, A_tr)
    cost_map = {
        "eucl": pairwise_euclidean(F_c_z, reucl_z(F_tr, mu, sd)),
        "exact": linf_cost(F_c, F_tr),
        "elmam": csun.elmam_cost(e_raw, a_raw, w_elm, w_am),
        "elm": csun.norm01(e_raw),
        "am": csun.norm01(a_raw),
    }
    if G_c is not None:
        cost_map["gnn"] = pairwise_euclidean(G_c, G_tr)
    if R_c is not None:
        cost_map["rext"] = pairwise_euclidean(R_c, R_tr)
    out = {f"nov_{k}": csun.novelty(c) for k, c in cost_map.items()}
    out["n"] = int(len(F_c))
    self_maps = {
        "eucl": pairwise_euclidean(F_c_z, F_c_z),
        "exact": linf_cost(F_c, F_c),
        "elmam": csun.elmam_cost(
            csun.elm_cost(P_c, P_c), csun.am_cost(A_c, A_c), w_elm, w_am),
    }
    if G_c is not None:
        self_maps["gnn"] = pairwise_euclidean(G_c, G_c)
    if R_c is not None:
        self_maps["rext"] = pairwise_euclidean(R_c, R_c)
    out.update({f"uniq_{k}": csun.uniqueness(c)
                for k, c in self_maps.items()})
    return out


def rext_rows(name: str):
    """Rext rows (a0 Gaussian) + joint ok mask for a cached set name."""
    return load_rext(name)


def corrupt_structs(cname, lev, eval_s, train_s):
    """Structures for one (corruption, level) on the unfiltered eval
    base — gen_sets pkls where they exist, deterministic regeneration
    for the two train_leak levels B2 never dumped."""
    p = GEN_DIR / f"corrupt_{cname}_{lev:.2f}.pkl"
    if p.exists():
        with open(p, "rb") as fh:
            return pickle.load(fh)["structures"]
    assert cname == "train_leak"
    rng = np.random.default_rng(
        SEED + 1000 * zlib.crc32(b"train_leak") + int(lev * 100))
    return corr.train_leak(eval_s, train_s, lev, rng)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-jobs", type=int, default=16)
    ap.add_argument("--scale", choices=["a0", "lc"], default="a0")
    args = ap.parse_args()
    sfx = "" if args.scale == "a0" else "_lc"
    cache = DATA_DIR / "n1_cache" / f"mp20_k50_w0.5{sfx}"
    newcache = DATA_DIR / f"n1_rescore_cache{sfx}"
    n7_dir = DATA_DIR / f"n7_cache{sfx}"
    n7_struct_dir = DATA_DIR / "n7_cache_lc"  # scale-independent pkls
    out_json = DATA_DIR / f"n1_tnovd_r_mp20{sfx}.json"
    with open(out_json) as fh:
        results = json.load(fh)

    # ── reference sets ───────────────────────────────────────────────
    d = np.load(cache / "train_20000.npz")
    F_tr_a, ok_tr = append_gauss(d["rows"], d["ok"], "train_20000")
    F_tr = F_tr_a[ok_tr]
    mu, sd = (F_tr[:, :-N_GAUSS].mean(0),
              F_tr[:, :-N_GAUSS].std(0) + 1e-12)
    d = np.load(cache / "eval_5000.npz")
    F_ev_all, ok_ev0 = append_gauss(d["rows"], d["ok"], "eval_5000")
    G_tr_all = gnn_col(FEAT_DIR / "n1_gnn" / "train_20000.parquet")
    G_tr = G_tr_all[np.isfinite(G_tr_all).all(1)]
    G_ev_all = gnn_col(FEAT_DIR / "n1_gnn" / "eval_5000.parquet")

    R_tr_all, ok_rext_tr = rext_rows("train_20000")
    R_ev_all, ok_rext_ev = rext_rows("eval_5000")
    R_tr_ok = R_tr_all[ok_rext_tr]
    mu_r, sd_r = (R_tr_ok[:, :-N_GAUSS].mean(0),
                  R_tr_ok[:, :-N_GAUSS].std(0) + 1e-12)
    R_tr = rext_mixed(R_tr_ok, mu_r, sd_r)

    train_s, _ = load_mp20("train", n=20000, seed=SEED)
    eval_s, _ = load_mp20("val", n=5000, seed=SEED)
    P_tr_all, A_tr_all, ok_c_tr = csun.csun_vectors(train_s, args.n_jobs)
    keep_tr = ok_tr & ok_c_tr & np.isfinite(G_tr_all).all(1)
    P_tr, A_tr = P_tr_all[keep_tr], A_tr_all[keep_tr]

    # cSUN weights from eval-set pairwise-distance stds (Negishi:
    # w from sigma of pairwise d_elm / d_am on MP-20 test)
    ev_structs_ok = [s for s, o in zip(eval_s, ok_ev0) if o]
    P_ev0, A_ev0, _ = csun.csun_vectors(ev_structs_ok, args.n_jobs)
    w_elm, w_am = csun.elmd_am_weights(P_ev0, A_ev0)
    results["csun_weights"] = {"w_elm": w_elm, "w_am": w_am}
    logger.info("cSUN weights on clean eval: w_elm=%.3f w_am=%.3f",
                w_elm, w_am)
    # cSUN refs = same kept train rows
    logger.info("refs: f_R %s gnn %s petti %s amd %s",
                F_tr.shape, G_tr.shape, P_tr.shape, A_tr.shape)

    # ── corruption sweeps ────────────────────────────────────────────
    def one_corrupt(cname, lev):
        if lev == 0.0:
            F_all, ok_r, G_all = F_ev_all, ok_ev0, G_ev_all
            R_all, ok_x = R_ev_all, ok_rext_ev
            structs = eval_s
        else:
            if cname == "train_leak" and lev in (0.10, 0.20):
                d = np.load(newcache / f"train_leak_{lev:.2f}.npz")
                gname = f"rescore_train_leak_{lev:.2f}"
            else:
                d = np.load(cache / f"gen_corrupt_{cname}_{lev:.2f}.npz")
                gname = f"corrupt_{cname}_{lev:.2f}"
            F_all, ok_r = append_gauss(d["rows"], d["ok"], gname)
            R_all, ok_x = rext_rows(gname)
            G_all = gnn_col(FEAT_DIR / "b2_mp20"
                            / f"corrupt_{cname}_{lev:.2f}.parquet")
            structs = corrupt_structs(cname, lev, eval_s, train_s)
        P, A, ok_c = csun.csun_vectors(structs, args.n_jobs)
        keep = ok_r & np.isfinite(G_all).all(1) & ok_c & ok_x
        R_c = rext_mixed(R_all[keep], mu_r, sd_r)
        return score_set(F_all[keep], G_all[keep], P[keep], A[keep], R_c,
                         F_tr, mu, sd, G_tr, P_tr, A_tr, R_tr,
                         w_elm, w_am)

    outs = {}
    for cname in CORRUPT:
        for lev in LEVELS:
            outs[f"corrupt_{cname}_{lev:.2f}"] = one_corrupt(cname, lev)
            logger.info("%s %.2f n=%d", cname, lev,
                        outs[f"corrupt_{cname}_{lev:.2f}"]["n"])
    results["nov_curves"] = outs

    # ── N7 mode-collapse sweep ───────────────────────────────────────
    nov_collapse = {}
    for npz in sorted(n7_dir.glob("collapse_*.npz")):
        lev = npz.stem.rsplit("_", 1)[1]
        d = np.load(npz)
        F_all, ok_r = append_gauss(d["rows"], d["ok"], f"collapse_{lev}")
        R_all, ok_x = rext_rows(f"collapse_{lev}")
        with open(n7_struct_dir / f"collapse_{lev}_structs.pkl",
                  "rb") as fh:
            structs = pickle.load(fh)["structures"]
        pq = FEAT_DIR / "n7_collapse" / f"collapse_{lev}.parquet"
        G_all = gnn_col(pq) if pq.exists() else None
        P, A, ok_c = csun.csun_vectors(structs, args.n_jobs)
        keep = ok_r & ok_c & ok_x
        G_c = None
        if G_all is not None:
            keep = keep & np.isfinite(G_all).all(1)
            G_c = G_all[keep]
        R_c = rext_mixed(R_all[keep], mu_r, sd_r)
        nov_collapse[lev] = score_set(F_all[keep], G_c, P[keep],
                                      A[keep], R_c, F_tr, mu, sd, G_tr,
                                      P_tr, A_tr, R_tr, w_elm, w_am)
        logger.info("collapse %s n=%d", lev, nov_collapse[lev]["n"])
    results["nov_collapse"] = nov_collapse

    # ── N7 chemical-subpopulation shift (subsets of the eval set) ────
    nel = np.array([len(s.composition.elements) for s in eval_s])
    has_O = np.array([any(str(e) == "O" for e in s.composition.elements)
                      for s in eval_s])
    ANIONS = {"N", "O", "S", "Se", "Te", "F", "Cl", "Br",
              "I", "H", "P", "B", "C", "Si", "Ge", "As"}
    intermet = np.array([not any(str(e) in ANIONS
                                 for e in s.composition.elements)
                         for s in eval_s])
    subsets = {"binaries": nel == 2, "ternaries": nel == 3,
               "quaternaries+": nel >= 4, "oxides": has_O,
               "intermetallics": intermet}
    P_ev_all, A_ev_all, ok_c_ev = csun.csun_vectors(eval_s, args.n_jobs)
    nov_shift = {}
    for name, sel in subsets.items():
        keep = (np.asarray(sel) & ok_ev0 & ok_c_ev & ok_rext_ev
                & np.isfinite(G_ev_all).all(1))
        R_c = rext_mixed(R_ev_all[keep], mu_r, sd_r)
        nov_shift[name] = score_set(
            F_ev_all[keep], G_ev_all[keep], P_ev_all[keep],
            A_ev_all[keep], R_c, F_tr, mu, sd, G_tr, P_tr, A_tr, R_tr,
            w_elm, w_am)
        logger.info("shift %-14s n=%d", name, nov_shift[name]["n"])
    results["nov_shift"] = nov_shift

    with open(out_json, "w") as fh:
        json.dump(results, fh, indent=1)
    logger.info("updated %s", out_json)


if __name__ == "__main__":
    main()
