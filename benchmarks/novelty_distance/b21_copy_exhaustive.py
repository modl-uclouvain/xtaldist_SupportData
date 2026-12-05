"""N21: copy detection with exhaustive labels and every distance under the same formula filter.

Corrects two biases of N14 (b14_copy_fair.py): labels there came from StructureMatcher on candidates
proposed partly by R itself, and only R used the same-formula restriction. Here
  labels   StructureMatcher (pymatgen defaults, as in b13_pilot.sm_match) on EVERY pair (query, training
           structure with the same reduced formula). A StructureMatcher copy always has the same reduced
           formula, so these labels are complete and no detector influences them.
  filter   every distance detector uses the same rule: distance to the nearest training structure with
           the same reduced formula, +inf (never a copy) if there is none. The AUC of the filter alone
           (1 if a same-formula training structure exists) is reported as the baseline.
  detectors
           R          default R (k = 50, lambda = 0.5, MatterVial-832, lc scale, L-inf), as in N14
           AMD        plain AMD, k = 100, Chebyshev (average-minimum-distance 1.6.1)
           PDD        PDD, k = 100, Earth mover's distance (same package)
           GNN        CFTD/TNovD equivariant GCN embedding (L2-normalised), Euclidean
           MACE       MACE-MP-0b3 projected 128-d features (CFTD), Euclidean
           tnovd_*, cftd_gnn_n  per-structure memorisation terms of the set-level scores (N14 values),
                      scored on copies whose source is in their reference (as in N14)
Stages (separately resumable outputs under data/n21/):
  labels   python b21_copy_exhaustive.py labels --n-jobs 32      -> data/n21/labels.pkl
  geom     python b21_copy_exhaustive.py geom --n-jobs 32        -> data/n21/geom.pkl   (AMD, PDD per pair)
  analyse  python b21_copy_exhaustive.py analyse                 -> data/n21_copy_exhaustive.json
           (needs data/features/b2_mp20/train_full.parquet: featurize_learned.py --source mp20:train)
--limit N: first N queries per set (tests).
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

from b13_identity import F_TRAIN  # noqa: E402
from ndutils.paths import DATA_DIR, MP20_DIR  # noqa: E402

SETS = ["test", "gen_mattergen", "gen_diffcsp", "gen_diffcsppp", "gen_cdvae", "gen_adit", "gen_chemeleon"]
RAW = {"test": "clean_test", **{s: "xtalmet_" + s[4:] for s in SETS[1:]}}
SC = ["tnovd_gnn_d29", "tnovd_gnn_gold", "cftd_gnn_n"]
OUT = DATA_DIR / "n21"
K_AMD = 100


def train_formulas():
    from pymatgen.core import Composition
    df = pd.read_csv(MP20_DIR / "train.csv", index_col=0)
    tf = np.array([Composition(f).reduced_formula for f in df["pretty_formula"]])
    by = collections.defaultdict(list)
    for j, f in enumerate(tf):
        by[f].append(j)
    return df, by


def queries(limit):
    """(set, i, structure, candidate training indices) for every scored query (N14 rows)."""
    idx = pickle.load(open(DATA_DIR / "n14_copy_fair_v2_labels.pkl", "rb"))
    _, by = train_formulas()
    out = []
    for s in SETS:
        S = pickle.load(open(DATA_DIR / "n13_full" / "sets" / f"{s}.pkl", "rb"))["structures"]
        ii = list(idx[s]["index"])[:limit] if limit else list(idx[s]["index"])
        for i in ii:
            out.append((s, int(i), S[i], by.get(S[i].composition.reduced_formula, [])))
    return out


def sm_all(q, cands):
    from pymatgen.analysis.structure_matcher import StructureMatcher
    sm = StructureMatcher()
    hit, err = [], 0
    for c in cands:
        try:
            if sm.fit(q, c[1]):
                hit.append(c[0])
        except Exception:
            err += 1
    return hit, err


def stage_labels(args):
    from joblib import Parallel, delayed
    from ndutils.structures import load_mp20
    t0 = time.time()
    Q = queries(args.limit)
    train = load_mp20("train", seed=0)[0]
    todo = [(s, i, q, c) for s, i, q, c in Q if c]
    print(f"queries {len(Q)}, with same-formula training structures {len(todo)}, "
          f"pairs {sum(len(c) for *_, c in todo)} ({time.time()-t0:.0f}s)", flush=True)
    todo.sort(key=lambda x: -len(x[2]) * len(x[3]))  # large first
    res = Parallel(n_jobs=args.n_jobs, batch_size=1)(
        delayed(sm_all)(q, [(j, train[j]) for j in c]) for _, _, q, c in todo)
    lab = {(s, i): {"cands": c, "match": [], "err": 0} for s, i, _, c in Q}
    for (s, i, _, c), (hit, err) in zip(todo, res):
        lab[(s, i)].update(match=hit, err=err)
    OUT.mkdir(exist_ok=True)
    fp = OUT / f"labels{'_limit%d' % args.limit if args.limit else ''}.pkl"
    pickle.dump(lab, open(fp, "wb"))
    n_copy = sum(bool(v["match"]) for v in lab.values())
    print(f"copies {n_copy} / {len(lab)}, SM errors {sum(v['err'] for v in lab.values())} "
          f"({time.time()-t0:.0f}s) -> {fp}", flush=True)


def pset(s):
    import amd
    try:
        return amd.periodicset_from_pymatgen_structure(s)
    except Exception:
        return None


def pair_geom(a, b):
    import amd
    if a is None or b is None:
        return np.nan, np.nan
    try:
        da = float(amd.AMD_cdist([amd.AMD(a, K_AMD)], [amd.AMD(b, K_AMD)])[0, 0])
        dp = float(amd.PDD_cdist([amd.PDD(a, K_AMD)], [amd.PDD(b, K_AMD)])[0, 0])
        return da, dp
    except Exception:
        return np.nan, np.nan


def stage_geom(args):
    from joblib import Parallel, delayed
    from ndutils.structures import load_mp20
    t0 = time.time()
    Q = [x for x in queries(args.limit) if x[3]]
    train = load_mp20("train", seed=0)[0]
    tj = sorted({j for *_, c in Q for j in c})
    ps_t = dict(zip(tj, Parallel(n_jobs=args.n_jobs)(delayed(pset)(train[j]) for j in tj)))
    ps_q = Parallel(n_jobs=args.n_jobs)(delayed(pset)(q) for _, _, q, _ in Q)
    print(f"periodic sets: train {len(tj)} ({sum(v is None for v in ps_t.values())} failed), queries {len(Q)} "
          f"({sum(v is None for v in ps_q)} failed) ({time.time()-t0:.0f}s)", flush=True)
    pairs = [(n, j) for n, (*_, c) in enumerate(Q) for j in c]
    res = Parallel(n_jobs=args.n_jobs, batch_size=16)(delayed(pair_geom)(ps_q[n], ps_t[j]) for n, j in pairs)
    geom = collections.defaultdict(dict)
    for (n, j), r in zip(pairs, res):
        geom[(Q[n][0], Q[n][1])][j] = r
    fp = OUT / f"geom{'_limit%d' % args.limit if args.limit else ''}.pkl"
    pickle.dump(dict(geom), open(fp, "wb"))
    print(f"pairs {len(pairs)}, NaN {int(np.isnan(np.array(res)).any(1).sum())} ({time.time()-t0:.0f}s) -> {fp}",
          flush=True)


def stage_analyse(args):
    from sklearn.metrics import average_precision_score, roc_auc_score
    sfx = f"_limit{args.limit}" if args.limit else ""
    lab = pickle.load(open(OUT / f"labels{sfx}.pkl", "rb"))
    geom = pickle.load(open(OUT / f"geom{sfx}.pkl", "rb"))
    df, _ = train_formulas()
    mid = df["material_id"].to_numpy()
    ref20 = set(df.sample(n=20000, random_state=42)["material_id"])
    ref10 = set(df.sample(n=10000, random_state=42)["material_id"])
    F_train = np.load(F_TRAIN)
    tfe = pd.read_parquet(DATA_DIR / "features" / "b2_mp20" / "train_full.parquet")
    if not (tfe["material_id"].to_numpy() == mid).all():
        raise ValueError("train_full.parquet rows do not follow train.csv")
    emb_t = {k: np.vstack(tfe[k]) for k in ("cftd_gnn", "mace_proj128")}
    ECU = DATA_DIR / "features" / "n22_ecumetric"
    use_ecu = (ECU / "train_full.parquet").exists()
    if use_ecu:  # released ecumetric descriptor (run_b22_ecu.sh), Euclidean on the scaled 512-d vector
        te = pd.read_parquet(ECU / "train_full.parquet")
        if not (te["material_id"].to_numpy() == mid).all():
            raise ValueError("ecumetric train rows do not follow train.csv")
        ecol = [c for c in te.columns if c != "material_id"][0]
        emb_t["ecumetric"] = np.vstack(te[ecol])
    sc = json.load(open(DATA_DIR / "n14_tnovd_cftd.json"))["sets"]
    old = pickle.load(open(DATA_DIR / "n14_copy_fair_v2_labels.pkl", "rb"))
    rows = collections.defaultdict(list)
    for s in SETS:
        Fq = np.asarray(sum((json.loads(Path(f).read_text())["f_r"] for f in
                             sorted(glob.glob(str(DATA_DIR / "n13_full" / "A" / f"{s}_[0-9][0-9][0-9][0-9][0-9].json")))), []),
                        float)
        qf = pd.read_parquet(DATA_DIR / "features" / "b2_mp20" / f"{RAW[s]}.parquet")
        emb_q = {k: {int(m[3:]): v for m, v in zip(qf["material_id"], qf[k])} for k in ("cftd_gnn", "mace_proj128")}
        if use_ecu:
            qe = pd.read_parquet(ECU / f"{s}.parquet")
            emb_q["ecumetric"] = {int(m[3:]): v for m, v in zip(qe["material_id"], qe[ecol])}
        mem = {v: {int(i[3:]): m for i, m in zip(sc[RAW[s]]["ids"], sc[RAW[s]][v]["mem_i"])} for v in SC}
        oldy = dict(zip(old[s]["index"], old[s]["copy"]))
        for (ss, i), L in lab.items():
            if ss != s:
                continue
            c = L["cands"]
            rows["set"].append(s)
            rows["copy"].append(bool(L["match"]))
            rows["old_copy"].append(bool(oldy[i]))
            rows["has_formula"].append(bool(c))
            src = mid[L["match"]] if L["match"] else []
            rows["in20"].append(any(m in ref20 for m in src))
            rows["in10"].append(any(m in ref10 for m in src))
            fin = [j for j in c if np.isfinite(F_train[j]).all()]
            rows["R"].append(float(np.abs(F_train[fin] - Fq[i]).max(1).min())
                             if fin and np.isfinite(Fq[i]).all() else np.inf)
            g = geom.get((s, i), {})
            for t, col in (("AMD", 0), ("PDD", 1)):
                v = [g[j][col] for j in c if j in g and np.isfinite(g[j][col])]
                rows[t].append(min(v) if v else np.inf)
            for t, k in (("GNN", "cftd_gnn"), ("MACE", "mace_proj128")) + ((("ECU", "ecumetric"),) if use_ecu else ()):
                e = emb_q[k].get(i)
                rows[t].append(float(np.linalg.norm(emb_t[k][c] - np.asarray(e), axis=1).min())
                               if c and e is not None and np.isfinite(e).all() else np.inf)
            for v in SC:
                rows[v].append(mem[v][i])
    d = {k: np.asarray(v) for k, v in rows.items()}
    y, h = d["copy"], d["has_formula"]
    DETS = ("R", "AMD", "PDD", "GNN", "MACE") + (("ECU",) if use_ecu else ())
    out = {"n": int(len(y)), "n_copies": int(y.sum()), "n_has_formula": int(h.sum()),
           "copies_without_formula": int((y & ~h).sum()),
           "old_labels": {"old_copies": int(d["old_copy"].sum()), "old_not_in_new": int((d["old_copy"] & ~y).sum()),
                          "new_not_in_old": int((y & ~d["old_copy"]).sum())},
           "filter_only_auc": float(roc_auc_score(y, h.astype(float))),
           "unresolved_distances": {t: int((h & ~np.isfinite(d[t])).sum()) for t in DETS},
           "detectors": {}}
    big = 1e6
    for t in DETS:
        sc_all = -np.minimum(d[t], big)
        r = {"auc_all": float(roc_auc_score(y, sc_all)),
             "auc_filtered": float(roc_auc_score(y[h], sc_all[h])),
             "ap_filtered": float(average_precision_score(y[h], sc_all[h]))}
        # recall at 90 % and 95 % precision on the filtered subset
        o = np.argsort(d[t][h], kind="stable")
        yy = y[h][o]
        tp = np.cumsum(yy)
        prec = tp / np.arange(1, len(yy) + 1)
        for p in (0.90, 0.95):
            ok = np.flatnonzero(prec >= p)
            r[f"recall_at_prec{int(p*100)}"] = float(tp[ok[-1]] / yy.sum()) if len(ok) else 0.0
        out["detectors"][t] = r
    for t in (0.04, 0.06):
        p = d["R"] < t
        out["detectors"]["R"][f"t{t}"] = {"recall": float(p[y].mean()), "precision": float(y[p].mean())}
    for v, inref in (("tnovd_gnn_d29", d["in20"]), ("tnovd_gnn_gold", d["in20"]), ("cftd_gnn_n", d["in10"])):
        keep = ~y | inref
        out["detectors"][v] = {"auc_all": float(roc_auc_score(y[keep], d[v][keep])),
                               "auc_filtered": float(roc_auc_score(y[keep & h], d[v][keep & h])),
                               "n_pos": int((y & keep).sum())}
    # paired bootstrap over the filtered structures (same resamples for every detector): AUC and recall at 90 %
    # precision, 95 % intervals, and the difference R - other
    rng = np.random.default_rng(0)
    yh = y[h]
    sc_h = {t: -np.minimum(d[t][h], big) for t in DETS}

    def rec90(yy, ss):
        o = np.argsort(-ss, kind="stable")
        tp = np.cumsum(yy[o])
        ok = np.flatnonzero(tp / np.arange(1, len(o) + 1) >= 0.9)
        return tp[ok[-1]] / yy.sum() if len(ok) else 0.0
    boot = collections.defaultdict(list)
    for _ in range(args.n_boot):
        b = rng.integers(0, len(yh), len(yh))
        for t, s_ in sc_h.items():
            boot[f"auc_{t}"].append(roc_auc_score(yh[b], s_[b]))
            boot[f"rec90_{t}"].append(rec90(yh[b], s_[b]))
    ci = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    out["bootstrap_filtered"] = {"n_boot": args.n_boot}
    for t in sc_h:
        out["bootstrap_filtered"][t] = {"auc_ci": ci(boot[f"auc_{t}"]), "rec90_ci": ci(boot[f"rec90_{t}"])}
        if t != "R":
            out["bootstrap_filtered"][t]["auc_diff_R_minus_ci"] = ci(np.subtract(boot["auc_R"], boot[f"auc_{t}"]))
            out["bootstrap_filtered"][t]["rec90_diff_R_minus_ci"] = ci(np.subtract(boot["rec90_R"], boot[f"rec90_{t}"]))
    pd.DataFrame({k: v for k, v in d.items()}).to_parquet(DATA_DIR / f"n21_copy_exhaustive_scores{sfx}.parquet")
    out["per_set"] = {s: {"copy_fraction": float(y[d["set"] == s].mean()),
                          "old_copy_fraction": float(d["old_copy"][d["set"] == s].mean()),
                          "R<0.06": float((d["R"][d["set"] == s] < 0.06).mean())} for s in SETS}
    fp = DATA_DIR / f"n21_copy_exhaustive{sfx}.json"
    fp.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["labels", "geom", "analyse"])
    ap.add_argument("--n-jobs", type=int, default=32)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--n-boot", type=int, default=1000)
    args = ap.parse_args()
    {"labels": stage_labels, "geom": stage_geom, "analyse": stage_analyse}[args.stage](args)


if __name__ == "__main__":
    main()
