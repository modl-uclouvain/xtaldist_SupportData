"""E3 — Block ablation on retrieval (N6) and memorization (N3).

Scores the lc f_R caches under column subsets of the 107-d R vector
``[log s | shape(50) | log a_lat | lat_shape(50) | g(5)]``:

  full           all five blocks (the standard R metrics)
  rcrys          R_crys: crystal blocks only (log s, shape, g) — the
                 lattice-free distance for noisy-supercell inputs
  no_<block>     leave-one-out for each of the five blocks

plus the two identity baselines required by the plan:
  amd_plain      Euclidean on the w_chem=0 crystal tuple
                 (log a0 + AMD shape; pure geometry, no chemistry)
  r_geo          full w_chem=0 R tuple (eucl + exact)
  coulomb        z-scored Euclidean on the Coulomb eigenspectrum

Featurization: w0 f_R rows come from ``lc_refeaturize.py --w-chem 0.0``
(dirs ``n1_cache/mp20_k50_w0.0_lc``, ``n3_cache_w0.0_lc``,
``n6_cache_w0.0_lc``).  ``--featurize`` writes only the Coulomb
eigenspectrum caches into ``data/coul_cache_lc/``.

Outputs (new files; nothing existing is touched):
  data/n3_block_ablation_lc.json
  data/n6_block_ablation_lc.json

Usage (xtaldist_env):
  python e3_block_ablation.py --featurize --n-jobs 30
  python e3_block_ablation.py --score
"""

from __future__ import annotations

import argparse
import json
import logging
import pickle
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

from ndutils import corruptions as corr  # noqa: E402
from ndutils.paths import DATA_DIR  # noqa: E402
from ndutils.rfeatures import (  # noqa: E402
    N_GAUSS, append_gauss, reucl_z)
from ndutils.stats import memorization_auc  # noqa: E402
from ndutils.structures import load_alex_mp20, load_mp20  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger("e3")

K_AMD = 50
SEED = 42
SIGMA_LEVELS = [(0.0, 0.0), (0.005, 0.01), (0.01, 0.02), (0.02, 0.05)]

CACHE1 = DATA_DIR / "n1_cache" / "mp20_k50_w0.5_lc"
CACHE1_W0 = DATA_DIR / "n1_cache" / "mp20_k50_w0.0_lc"
N3_DIR = DATA_DIR / "n3_cache_lc"
N3_W0 = DATA_DIR / "n3_cache_w0.0_lc"
N6_DIR = DATA_DIR / "n6_cache_lc"
N6_W0 = DATA_DIR / "n6_cache_w0.0_lc"
COUL_DIR = DATA_DIR / "coul_cache_lc"

# f_R layout: [log s (1) | shape (k) | log a_lat (1) | lat_shape (k) | g (5)]
_k = K_AMD
BLOCKS = {
    "logs": [0],
    "crys": list(range(1, _k + 1)),
    "loglat": [_k + 1],
    "latshape": list(range(_k + 2, 2 * _k + 2)),
    "gauss": list(range(2 * _k + 2, 2 * _k + 2 + N_GAUSS)),
}
_ALL = list(range(2 * _k + 2 + N_GAUSS))
VARIANTS = {
    "full": _ALL,
    "rcrys": BLOCKS["logs"] + BLOCKS["crys"] + BLOCKS["gauss"],
    **{f"no_{b}": [d for d in _ALL if d not in dims]
       for b, dims in BLOCKS.items()},
}


# ── shared scoring helpers ────────────────────────────────────────────────

def _z(rows: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    return reucl_z(rows, mu, sd)


def _ranks(cost: np.ndarray, src: np.ndarray) -> np.ndarray:
    """Rank (1-based) of the true db index ``src[i]`` within row i of cost."""
    order = np.argsort(cost, axis=1)
    pos = np.empty(len(src), int)
    for r in range(len(src)):
        hits = np.where(order[r] == src[r])[0]
        pos[r] = int(hits[0]) + 1 if len(hits) else cost.shape[1]
    return pos


def _euc_cost(Q: np.ndarray, D: np.ndarray) -> np.ndarray:
    return ((Q * Q).sum(1)[:, None] + (D * D).sum(1)[None, :]
            - 2.0 * (Q @ D.T))


def _linf_cost(Q: np.ndarray, D: np.ndarray, chunk: int = 256) -> np.ndarray:
    out = np.empty((len(Q), len(D)))
    for i0 in range(0, len(Q), chunk):
        out[i0:i0 + chunk] = cdist(Q[i0:i0 + chunk], D, "chebyshev")
    return out


def _nn(d: np.ndarray) -> np.ndarray:
    return d.min(1)


def _retrieval(F_db, F_q, q_src, variants=None):
    """eucl + exact retrieval ranks for every block variant."""
    variants = variants or VARIANTS
    mu = F_db[:, :-N_GAUSS].mean(0)
    sd = F_db[:, :-N_GAUSS].std(0) + 1e-12
    F_db_z, F_q_z = _z(F_db, mu, sd), _z(F_q, mu, sd)
    out = {}
    for name, dims in variants.items():
        d2 = _euc_cost(F_q_z[:, dims], F_db_z[:, dims])
        rx = _ranks(d2, q_src)
        cx = _linf_cost(F_q[:, dims], F_db[:, dims])
        rr = _ranks(cx, q_src)
        for tag, r in (("eucl", rx), ("exact", rr)):
            out[f"{tag}_R_{name}"] = {
                "mrr": float(np.mean(1 / r)),
                "top1": float((r == 1).mean()),
                "top10": float((r <= 10).mean())}
    return out


def _baseline_retrieval(db_feats, ok_base, q_feats, q_src, name,
                        dims=None, zscore=True):
    """Euclidean-NN retrieval for a non-R featurizer on the same sets.

    ``db_feats``/``ok_base`` are in filtered-db positional order;
    ``q_feats``/``q_src`` are aligned positional subsets.
    """
    dims = np.arange(db_feats.shape[1]) if dims is None else np.asarray(dims)
    joint = ok_base & np.isfinite(db_feats[:, dims]).all(1)
    D = db_feats[:, dims][joint]
    pos_of = {int(p): i for i, p in enumerate(np.where(joint)[0])}
    keep = np.array([int(s) in pos_of for s in q_src])
    keep &= np.isfinite(q_feats[:, dims]).all(1)
    if not keep.any():
        return {name: None}
    Q = q_feats[:, dims][keep]
    if zscore:
        mu, sd = D.mean(0), D.std(0) + 1e-12
        D, Q = (D - mu) / sd, (Q - mu) / sd
    src = np.array([pos_of[int(s)] for s in q_src[keep]])
    r = _ranks(_euc_cost(Q, D), src)
    return {name: {"mrr": float(np.mean(1 / r)),
                   "top1": float((r == 1).mean()),
                   "top10": float((r <= 10).mean()),
                   "n_queries": int(len(r)),
                   "n_db": int(joint.sum())}}


def _memorization_metrics(F_tr, F_q, F_ref, variants=None):
    """eucl + exact memorization AUC under each block variant."""
    variants = variants or VARIANTS
    mu = F_tr[:, :-N_GAUSS].mean(0)
    sd = F_tr[:, :-N_GAUSS].std(0) + 1e-12
    tr_z, q_z, r_z = _z(F_tr, mu, sd), _z(F_q, mu, sd), _z(F_ref, mu, sd)
    out = {}
    for name, dims in variants.items():
        dn_e = _nn(_euc_cost(q_z[:, dims], tr_z[:, dims]))
        de_e = _nn(_euc_cost(r_z[:, dims], tr_z[:, dims]))
        dn_x = _nn(_linf_cost(F_q[:, dims], F_tr[:, dims]))
        de_x = _nn(_linf_cost(F_ref[:, dims], F_tr[:, dims]))
        for tag, dn, de in (("eucl", dn_e, de_e), ("exact", dn_x, de_x)):
            m = memorization_auc(dn, de)
            m["d_novel"] = dn.tolist()
            m["d_equiv"] = de.tolist()
            out[f"{tag}_R_{name}"] = m
    return out


def _baseline_memorization(tr, tr_mask, qry, eq, name, zscore=True):
    """``tr_mask`` selects ref rows (joint featurizer+R validity);
    ``qry``/``eq`` are pre-masked positional subsets."""
    T = tr[tr_mask & np.isfinite(tr).all(1)]
    joint_q = np.isfinite(qry).all(1)
    joint_e = np.isfinite(eq).all(1)
    if not joint_q.any() or not joint_e.any() or not len(T):
        return {name: None}
    Q, E = qry[joint_q], eq[joint_e]
    if zscore:
        mu, sd = T.mean(0), T.std(0) + 1e-12
        T, Q, E = (T - mu) / sd, (Q - mu) / sd, (E - mu) / sd
    dn, de = _nn(_euc_cost(Q, T)), _nn(_euc_cost(E, T))
    m = memorization_auc(dn, de)
    m["d_novel"] = dn.tolist()
    m["d_equiv"] = de.tolist()
    return {name: m}


def _load_npz(path: Path):
    d = np.load(path)
    return d["rows"], d["ok"]


# ── N3 side ───────────────────────────────────────────────────────────────

def score_n3() -> dict:
    d = np.load(CACHE1 / "train_20000.npz")
    F_tr_all, ok_tr = append_gauss(d["rows"], d["ok"], "train_20000")
    d = np.load(N3_DIR / "mp20_novel_5000.npz")
    F_nv_all, ok_nv = append_gauss(d["rows"], d["ok"], "mp20_test_5000")
    res = {}
    for tag, npz, gname in (
            ("iso", "mp20_equiv_3000.npz", "equiv_iso"),
            ("sc", "mp20_equiv_3000_sc.npz", "equiv_sc")):
        d = np.load(N3_DIR / npz)
        F_eq_all, ok_eq = append_gauss(d["rows"], d["ok"], gname)
        F_tr, F_nv = F_tr_all[ok_tr], F_nv_all[ok_nv]
        F_eq = F_eq_all[ok_eq]
        logger.info("n3/%s: tr %d nv %d eq %d", tag, len(F_tr),
                    len(F_nv), len(F_eq))
        metrics = _memorization_metrics(F_tr, F_nv, F_eq)

        # w0 baselines on the same structure sets (rows are positionally
        # aligned with the w=0.5 caches — joint masks keep denominators
        # identical across metrics)
        tr0, ok_tr0 = _load_npz(CACHE1_W0 / "train_20000.npz")
        nv0, ok_nv0 = _load_npz(N3_W0 / "mp20_novel_5000.npz")
        eq0, ok_eq0 = _load_npz(N3_W0 / npz)
        F0_tr, F0_nv, F0_eq = (tr0[ok_tr & ok_tr0],
                              nv0[ok_nv & ok_nv0],
                              eq0[ok_eq & ok_eq0])
        metrics.update(_memorization_metrics(
            F0_tr, F0_nv, F0_eq, variants={"r_geo": _ALL}))
        # amd_plain: z-scored Euclidean on the w0 crystal tuple
        # (log a0 + AMD shape — plain AMD, no chemistry)
        dims = BLOCKS["logs"] + BLOCKS["crys"]
        mu0 = F0_tr[:, :-N_GAUSS].mean(0)
        sd0 = F0_tr[:, :-N_GAUSS].std(0) + 1e-12
        t0z, q0z, e0z = (_z(F0_tr, mu0, sd0), _z(F0_nv, mu0, sd0),
                        _z(F0_eq, mu0, sd0))
        dn = _nn(_euc_cost(q0z[:, dims], t0z[:, dims]))
        de = _nn(_euc_cost(e0z[:, dims], t0z[:, dims]))
        m = memorization_auc(dn, de)
        m["d_novel"] = dn.tolist()
        m["d_equiv"] = de.tolist()
        metrics["amd_plain"] = m

        # Coulomb eigenspectrum (own caches, joint masks with R-ok)
        tc, okc_t = _load_npz(COUL_DIR / "train_20000.npz")
        nc, okc_n = _load_npz(COUL_DIR / "mp20_novel_5000.npz")
        ec, okc_e = _load_npz(
            COUL_DIR / ("mp20_equiv_3000_sc.npz" if tag == "sc"
                        else "mp20_equiv_3000.npz"))
        metrics.update(_baseline_memorization(
            tc, okc_t & ok_tr, nc[okc_n & ok_nv],
            ec[okc_e & ok_eq], "coulomb"))
        res[tag] = metrics
    return res


# ── N6 side ───────────────────────────────────────────────────────────────

def score_n6() -> dict:
    d = np.load(N6_DIR / "db_100000_r.npz")
    F_db_all, ok_db = append_gauss(d["rows"], d["ok"], "n6_db")
    F_db = F_db_all[ok_db]
    db0, ok_db0 = _load_npz(N6_W0 / "db_100000_r.npz")
    F_db0 = db0[ok_db]                       # filtered-db positional order
    ok_db0_f = ok_db0[ok_db]                 # w0 validity, filtered order
    dc, okc_db = _load_npz(COUL_DIR / "n6_db_100000.npz")
    F_dbc = dc[ok_db]
    okc_db_f = okc_db[ok_db]
    logger.info("n6 db: %d rows", len(F_db))

    results = {"n_db": int(len(F_db)), "scale": "lc",
               "grid": {"sigma_lat_sigma_pos": SIGMA_LEVELS},
               "variants": {v: dims for v, dims in VARIANTS.items()},
               "levels": []}
    for sl, sp in SIGMA_LEVELS:
        with open(N6_DIR / f"queries_{sl}_{sp}.pkl", "rb") as fh:
            q_src = np.asarray(pickle.load(fh)["db_idx"])
        d = np.load(N6_DIR / f"q_{sl}_{sp}.npz")
        F_q_all, ok_q = append_gauss(d["rows"], d["ok"],
                                     f"n6_queries_{sl}_{sp}")
        F_q = F_q_all[ok_q]
        src = q_src[np.where(ok_q)[0]]
        row = {"sigma_lat": sl, "sigma_pos": sp, "n_ok": int(ok_q.sum())}
        row.update(_retrieval(F_db, F_q, src))

        q0, ok_q0 = _load_npz(N6_W0 / f"q_{sl}_{sp}.npz")
        Q0 = q0[ok_q]                    # positional subset aligned with src
        row.update(_baseline_retrieval(
            F_db0, ok_db0_f, Q0, src, "r_geo", dims=_ALL))
        amd_dims = BLOCKS["logs"] + BLOCKS["crys"]
        row.update(_baseline_retrieval(
            F_db0, ok_db0_f, Q0, src, "amd_plain", dims=amd_dims))
        qc, okc_q = _load_npz(COUL_DIR / f"q_{sl}_{sp}.npz")
        row.update(_baseline_retrieval(
            F_dbc, okc_db_f, qc[ok_q], src, "coulomb"))
        results["levels"].append(row)
        logger.info("lat=%.3f pos=%.3f done", sl, sp)
    return results


# ── Coulomb featurization ─────────────────────────────────────────────────

def featurize_coulomb(n_jobs: int) -> None:
    from joblib import Parallel, delayed
    from xtaldist.baselines.coulomb import (
        _compute_n_atoms_max, compute_coulomb_eigen_features)

    COUL_DIR.mkdir(parents=True, exist_ok=True)

    sets = {}
    sets["train_20000"], _ = load_mp20("train", n=20000, seed=SEED)
    sets["mp20_novel_5000"], _ = load_mp20("test", n=5000, seed=SEED)
    train_s = sets["train_20000"]
    rng = np.random.default_rng(SEED)
    equiv_src = [train_s[i] for i in rng.choice(len(train_s), 3000)]
    sets["mp20_equiv_3000"] = [corr.isometry(s, rng) for s in equiv_src]
    rng = np.random.default_rng(SEED)
    equiv_src = [train_s[i] for i in rng.choice(len(train_s), 3000)]
    sets["mp20_equiv_3000_sc"] = [corr.make_supercell(s, rng)
                                 for s in equiv_src]
    sets["n6_db_100000"], _ = load_alex_mp20("train", n=100000, seed=SEED)
    for sl, sp in SIGMA_LEVELS:
        with open(N6_DIR / f"queries_{sl}_{sp}.pkl", "rb") as fh:
            sets[f"q_{sl}_{sp}"] = pickle.load(fh)["structures"]

    n_max = _compute_n_atoms_max(sets["n6_db_100000"])
    logger.info("coulomb n_atoms_max=%d over %d sets", n_max, len(sets))

    chunk = max(1, int(np.ceil(2000 / max(1, n_jobs))))
    for name, structs in sets.items():
        dst = COUL_DIR / f"{name}.npz"
        if dst.exists():
            logger.info("%s cached", name)
            continue
        parts = Parallel(n_jobs=n_jobs)(
            delayed(compute_coulomb_eigen_features)(
                structs[i:i + chunk], n_atoms_max=n_max)
            for i in range(0, len(structs), chunk))
        rows = np.vstack(parts)
        ok = np.isfinite(rows).all(1) & (np.abs(rows).sum(1) > 0)
        np.savez_compressed(dst, rows=rows, ok=ok,
                            n_atoms_max=np.array([n_max]))
        logger.info("%s done (ok %d/%d)", name, ok.sum(), len(ok))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--featurize", action="store_true",
                    help="write the Coulomb eigenspectrum caches")
    ap.add_argument("--score", action="store_true",
                    help="score variants + baselines, write json")
    ap.add_argument("--n-jobs", type=int, default=30)
    args = ap.parse_args()
    if args.featurize:
        featurize_coulomb(args.n_jobs)
    if args.score:
        out3 = DATA_DIR / "n3_block_ablation_lc.json"
        with open(out3, "w") as fh:
            json.dump({"scale": "lc",
                       "variants": {v: dims for v, dims in VARIANTS.items()},
                       "sets": score_n3()}, fh, indent=1)
        logger.info("wrote %s", out3)
        out6 = DATA_DIR / "n6_block_ablation_lc.json"
        with open(out6, "w") as fh:
            json.dump(score_n6(), fh, indent=1)
        logger.info("wrote %s", out6)


if __name__ == "__main__":
    main()
