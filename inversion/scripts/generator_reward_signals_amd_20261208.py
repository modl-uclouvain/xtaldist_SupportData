"""Novelty signals of R against the AMD on the decoded flow samples (2026-12-08; reward-signal comparison with the
distance behind the novelty reward of Chemeleon2).

Outcome: novel after decoding (StructureMatcher against the Alex-MP-20 and MP-20 training splits, o_novel of
generator_reward_signals_20261205.py), on the decoded rows with a novelty label (as there).
  before decoding  d_nn      nearest training vector of the same N, standardised R_ext (as reported, AUC 0.77)
                   d_nn_amd  the same with the geometric AMD block of R_ext alone (lc_geo x shape, k = 50),
                             Chebyshev distance, nearest training row of the same N
  after decoding   R_formula   R (k = 50, lambda = 0.5, MatterVial-832, lc scale; b13_pilot.featurize) of the decoded
                               structure, Chebyshev distance to the nearest training structure with the same reduced
                               formula (+inf if none), as in the copy-detection benchmark b21_copy_exhaustive.py
                   AMD_formula the same with the AMD (average-minimum-distance 1.6.1, k = 100, Chebyshev); this is the
                               distance of the Chemeleon2 novelty reward
                   formula_only 1 if no training structure has the reduced formula (baseline of both)
Training reference: union of the Alex-MP-20 and MP-20 training splits (the novelty label's reference).
Both detectors of a pair are scored on the same rows (finite for both). ROC AUC with 2,000 bootstrap resamples (seed 0);
paired comparison: bootstrap of the AUC difference on shared resamples, 95 % interval and two-sided p-value.
Sets: our Alex-MP-20 flow (flow_t0.4 + _s1, search) and our MP-20 flow at T = 0.6 (MP-20 decoder A, search).
Usage (novelty_env, CPU): XTALDIST_INV=<run dir> python scripts/generator_reward_signals_amd_20261208.py \
          results/20261201/generator_reward_signals_amd.json [--n-jobs 32] [--limit N]
"""
import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from pymatgen.core import Composition, Structure
from sklearn.metrics import roc_auc_score

REPO = Path(__file__).resolve().parents[2]
INV = Path(os.environ["XTALDIST_INV"])
sys.path.insert(0, str(REPO / "benchmarks" / "novelty_distance"))
from b13_pilot import featurize  # noqa: E402  (R: k = 50, lambda = 0.5, MatterVial-832, lc scale)
from ndutils.rfeatures import load_static_embeddings  # noqa: E402

K_AMD = 100
CACHE_SFX = "_full_mattervial_pca_d40_k50_klat50_compmattervial_nmf_cache.h5"
SETS = {
    "alex": dict(sets=("flow_t0.4", "flow_t0.4_s1"), analysis="l3_analysis_final_search.csv",
                 ours=lambda s: INV / "latent/l3/gen/ours" / f"{s}_search.csv",
                 results=lambda s: INV / f"latent/results_{s}_final_search",
                 train_cache=INV / f"common/cache/train{CACHE_SFX}"),
    "mp20_t0.6": dict(sets=("flow_mp20_t0.6", "flow_mp20_t0.6_s1"), analysis="l3_analysis_final_A_search.csv",
                      ours=lambda s: INV / "latent/l3/gen_mp20/ours" / f"{s}_A_search.csv",
                      results=lambda s: INV / f"latent/results_{s}_final_A_search",
                      train_cache=INV / f"cache/mp20_train{CACHE_SFX}"),
}
rng = np.random.default_rng(0)


def auc_ci(y, score):
    if y.all() or not y.any():
        return None
    pt = roc_auc_score(y, score)
    bs = []
    for _ in range(2000):
        i = rng.integers(0, len(y), len(y))
        if y[i].all() or not y[i].any():
            continue
        bs.append(roc_auc_score(y[i], score[i]))
    return {"auc": float(pt), "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], "n": int(len(y)),
            "n_novel": int(y.sum())}


def paired(y, s1, s2, n=2000):
    """Paired bootstrap of AUC(s1) - AUC(s2): both scored on the same resampled rows (seed of the module RNG).
    Returns the observed difference, its 95 % interval and the two-sided bootstrap p-value."""
    d0 = roc_auc_score(y, s1) - roc_auc_score(y, s2)
    ds = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].all() or not y[i].any():
            continue
        ds.append(roc_auc_score(y[i], s1[i]) - roc_auc_score(y[i], s2[i]))
    ds = np.asarray(ds)
    p = 2 * min((ds <= 0).mean(), (ds >= 0).mean())
    return {"diff": float(d0), "ci95": [float(np.percentile(ds, 2.5)), float(np.percentile(ds, 97.5))],
            "p_two_sided": float(max(p, 1 / len(ds))), "n_boot": int(len(ds)), "n": int(len(y))}


def frame(cfg):
    parts = []
    for s in cfg["sets"]:
        a = pd.read_csv(INV / "latent/l3" / s / cfg["analysis"]).merge(pd.read_csv(cfg["ours"](s)), on="row",
                                                                      how="left", validate="1:1")
        a["set"] = s
        parts.append(a)
    a = pd.concat(parts, ignore_index=True)
    b = lambda c: a[c].fillna(False).astype(bool).to_numpy()
    a["o_novel"] = b("decoded") & b("novel") & b("novel_mp20")
    a["rd"] = b("decoded") & a["novel_mp20"].notna().to_numpy()
    return a


def amd_block(r):
    return r[:, :1] * r[:, 1:51]  # lc_geo x geometric shape (k = 50)


def d_nn_amd(a, cfg):
    """Chebyshev distance of each sampled vector's geometric AMD block to the nearest training row of the same N."""
    with h5py.File(cfg["train_cache"], "r") as f:
        tr, tn = amd_block(f["r_vector"][:].astype(np.float64)), f["count"][:]
    out = np.full(len(a), np.nan)
    for s in cfg["sets"]:
        with h5py.File(INV / "latent/l3" / s / "l3_cache.h5", "r") as f:
            q = amd_block(f["r_vector"][:].astype(np.float64))
        sel = np.flatnonzero(a["set"].to_numpy() == s)
        rows = a["row"].to_numpy()[sel]
        for n in np.unique(a["N"].to_numpy()[sel]):
            m = a["N"].to_numpy()[sel] == n
            ref = tr[tn == n]
            for k in np.flatnonzero(m):
                out[sel[k]] = np.abs(ref - q[rows[k]]).max(1).min()
    return out


def reference():
    """Training structures of Alex-MP-20 and MP-20, grouped by reduced formula."""
    refs = []
    for p in (INV / "data/alex_mp_20/train.parquet", INV / "data/mp20/mp20_train.parquet"):
        refs.append(pd.read_parquet(p, columns=["material_id", "atomic_numbers", "cell", "positions"]))
    ref = pd.concat(refs, ignore_index=True).drop_duplicates("material_id").reset_index(drop=True)
    form = Parallel(n_jobs=-1, batch_size=2000)(delayed(lambda z: Composition(
        dict(zip(*np.unique(np.asarray(z), return_counts=True)))).reduced_formula)(z) for z in ref["atomic_numbers"])
    by = defaultdict(list)
    for i, f in enumerate(form):
        by[f].append(i)
    return ref, by


def to_struct(x):
    return Structure(np.array([list(v) for v in x["cell"]]), np.asarray(x["atomic_numbers"]),
                     np.array([list(v) for v in x["positions"]]), coords_are_cartesian=True)


def amd_vec(s):
    try:
        import amd
        return np.asarray(amd.AMD(amd.periodicset_from_pymatgen_structure(s), K_AMD), float)
    except Exception:
        return np.full(K_AMD, np.nan)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--n-jobs", type=int, default=32)
    ap.add_argument("--limit", type=int, default=None, help="first N decoded rows per set (tests)")
    a_ = ap.parse_args()
    if a_.out.exists():
        raise FileExistsError(a_.out)
    emb = load_static_embeddings()
    ref, by = reference()
    res = {"reference": "Alex-MP-20 train + MP-20 train", "n_reference": len(ref)}
    for kind, cfg in SETS.items():
        a = frame(cfg)
        a["d_nn_amd"] = d_nn_amd(a, cfg)
        rd = a["rd"].to_numpy().copy()
        if a_.limit:
            rd &= a.groupby("set").cumcount().to_numpy() < a_.limit
        y = a["o_novel"].to_numpy()
        r = {"n_rows": int(rd.sum()), "before_decoding": {}}
        for sig in ("d_nn", "d_nn_amd"):
            r["before_decoding"][sig] = auc_ci(y[rd], a[sig].to_numpy(float)[rd])
        r["before_decoding"]["paired_d_nn_minus_d_nn_amd"] = paired(
            y[rd], a["d_nn"].to_numpy(float)[rd], a["d_nn_amd"].to_numpy(float)[rd])
        # after decoding: decoded structures, same-formula distances in R and in the AMD
        idx = np.flatnonzero(rd)
        qs = []
        for i in idx:
            cif = next(iter(cfg["results"](a.at[i, "set"]).glob(f"*/cifs/row{a.at[i, 'row']}_best.cif")), None)
            try:
                qs.append(Structure.from_file(str(cif)) if cif else None)
            except Exception:
                qs.append(None)
        forms = [q.composition.reduced_formula if q is not None else None for q in qs]
        need = sorted({j for f in forms if f for j in by.get(f, [])})
        rs = [to_struct(ref.iloc[j]) for j in need]
        Fr = featurize(rs, emb, a_.n_jobs) if rs else np.zeros((0, 107))
        Ar = np.vstack(Parallel(n_jobs=a_.n_jobs)(delayed(amd_vec)(s) for s in rs)) if rs else np.zeros((0, K_AMD))
        pos = {j: k for k, j in enumerate(need)}
        ok_q = [q is not None for q in qs]
        Fq = featurize([q for q in qs if q is not None], emb, a_.n_jobs)
        Aq = np.vstack(Parallel(n_jobs=a_.n_jobs)(delayed(amd_vec)(q) for q in qs if q is not None))
        dR, dA, none = np.full(len(idx), np.nan), np.full(len(idx), np.nan), np.zeros(len(idx), bool)
        k = 0
        for t, q in enumerate(qs):
            if q is None:
                continue
            cand = [pos[j] for j in by.get(forms[t], [])]
            if not cand:
                dR[t], dA[t], none[t] = np.inf, np.inf, True
            else:
                fr, ar = Fr[cand], Ar[cand]
                okr, oka = np.isfinite(fr).all(1), np.isfinite(ar).all(1)
                if np.isfinite(Fq[k]).all() and okr.any():
                    dR[t] = np.abs(fr[okr] - Fq[k]).max(1).min()
                if np.isfinite(Aq[k]).all() and oka.any():
                    dA[t] = np.abs(ar[oka] - Aq[k]).max(1).min()
            k += 1
        yy = y[idx]
        both = np.isfinite(dR) | np.isinf(dR)
        both &= (np.isfinite(dA) | np.isinf(dA)) & ~np.isnan(dR) & ~np.isnan(dA)
        big = 10.0
        r["after_decoding"] = {
            "n_rows_common": int(both.sum()), "n_no_same_formula": int(none[both].sum()),
            "R_formula": auc_ci(yy[both], np.minimum(dR[both], big)),
            "AMD_formula": auc_ci(yy[both], np.minimum(dA[both], big)),
            "formula_only": auc_ci(yy[both], none[both].astype(float)),
            "paired_R_minus_AMD": paired(yy[both], np.minimum(dR[both], big), np.minimum(dA[both], big)),
            "unreadable_or_failed": {"no_structure": int((~np.array(ok_q)).sum()),
                                     "R_failed": int(np.isnan(dR).sum()), "AMD_failed": int(np.isnan(dA).sum())}}
        res[kind] = r
        f = lambda d: "-" if d is None else f"{d['auc']:.3f} [{d['ci95'][0]:.3f}, {d['ci95'][1]:.3f}] n={d['n']}"
        print(kind, "before: d_nn", f(r["before_decoding"]["d_nn"]), "| d_nn_amd", f(r["before_decoding"]["d_nn_amd"]))
        print(kind, "after:  R_formula", f(r["after_decoding"]["R_formula"]), "| AMD_formula",
              f(r["after_decoding"]["AMD_formula"]), "| formula only", f(r["after_decoding"]["formula_only"]), flush=True)
        for k_, v in (("before", r["before_decoding"]["paired_d_nn_minus_d_nn_amd"]),
                      ("after", r["after_decoding"]["paired_R_minus_AMD"])):
            print(f"{kind} {k_} paired AUC difference {v['diff']:+.3f} [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}] "
                  f"p = {v['p_two_sided']:.2g}", flush=True)
    a_.out.parent.mkdir(parents=True, exist_ok=True)
    a_.out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
