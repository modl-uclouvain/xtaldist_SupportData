"""N23: controlled mixtures with known composition, scored by set-level and per-structure evaluations.

Question: when the composition of a generated set is known, which evaluation recovers it? The ground-truth class of
each structure is defined WITHOUT R, from StructureMatcher (pymatgen defaults) and MACE-MP-0b3 energies only:
  C  copy            StructureMatcher match with a training structure of the same reduced formula (exhaustive,
                     data/n21/labels.pkl)
  D  distorted copy  no match as generated, but a match after MACE relaxation (exhaustive same-formula
                     StructureMatcher on the relaxed structure, stage `relabel` below)
  S  stable novel    no match before or after relaxation, E_hull(relaxed) < EH_S and energy released by relaxation
                     < DROP_S (already close to a local minimum)
  U  unrelaxed novel no match before or after relaxation, energy released by relaxation > DROP_U
Pools: the 35,000 test and generated structures of the copy-detection study (MACE relaxations of all of them,
b13_energy.py / b13_analyze.py).
Mixtures: N_MIX structures, a fraction f of class X in {C, D, U} and 1 - f of S, f = 0, 0.1, ..., 1, N_DRAW draws
(seed 0); drawn from the pooled sets.
Scores per mixture:
  TNovD  published GNN features, 20k MP-20 reference, quantile calibration (gnn_gold): total, mem, qual
  CFTD   published GNN identity + MACE quality, 10k reference, channel-normalised calibration: total, mem, qual
  R per-structure fractions (thresholds of the paper):
         copy_R        same-formula R distance < 0.06
         the two-axis groups at t = 0.03: relaxation distance R(raw, relaxed) and the distance of the relaxed
         structure to the nearest training structure (near/novel x relaxed/unrelaxed)
Reported per (X, score): mean and sd over draws at each f, Spearman rho(f, score), and the shift at f = 0.2 in units
of the sd at f = 0 (detectability of a 20 % contamination).
Stages:
  relabel  python b23_mixtures.py relabel --n-jobs 32   -> data/n23/relaxed_labels.pkl
  mix      python b23_mixtures.py mix --n-jobs 32 [--n-mix 1000 --n-draw 5 --limit-f 2]  -> data/n23_mixtures.json
"""
from __future__ import annotations

import argparse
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

from b21_copy_exhaustive import SETS, RAW, sm_all, train_formulas  # noqa: E402
from b13_identity import F_TRAIN  # noqa: E402
from ndutils.paths import DATA_DIR  # noqa: E402

OUT = DATA_DIR / "n23"
EH_S, DROP_S, DROP_U = 0.1, 0.02, 0.1
T_COPY, T_AXIS = 0.06, 0.03


def relaxed_structures(s):
    from pymatgen.core import Structure
    out = {}
    for f in sorted(glob.glob(str(DATA_DIR / "n13_full" / "C" / f"{s}_relax_[0-9][0-9][0-9][0-9][0-9].pkl"))):
        d = pickle.load(open(f, "rb"))
        for k, r in enumerate(d["results"]):
            if r.get("relaxed") is not None:
                out[d["start"] + k] = Structure.from_dict(r["relaxed"])
    return out


def stage_relabel(args):
    from joblib import Parallel, delayed
    from ndutils.structures import load_mp20
    t0 = time.time()
    _, by = train_formulas()
    train = load_mp20("train", seed=0)[0]
    lab = pickle.load(open(DATA_DIR / "n21" / "labels.pkl", "rb"))
    todo = []
    for s in SETS:
        rel = relaxed_structures(s)
        cur = [(s, i, rel[i], by.get(rel[i].composition.reduced_formula, []))
               for (ss, i) in lab if ss == s and i in rel]
        todo += cur[:args.limit] if args.limit else cur
    work = [x for x in todo if x[3]]
    print(f"relaxed structures {len(todo)}, with same-formula training structures {len(work)}, "
          f"pairs {sum(len(x[3]) for x in work)} ({time.time()-t0:.0f}s)", flush=True)
    res = Parallel(n_jobs=args.n_jobs, batch_size=1)(delayed(sm_all)(q, [(j, train[j]) for j in c])
                                                     for _, _, q, c in work)
    out = {(s, i): [] for s, i, _, _ in todo}
    for (s, i, _, _), (hit, _) in zip(work, res):
        out[(s, i)] = hit
    OUT.mkdir(exist_ok=True)
    fp = OUT / f"relaxed_labels{'_limit%d' % args.limit if args.limit else ''}.pkl"
    pickle.dump(out, open(fp, "wb"))
    print(f"relaxed copies {sum(bool(v) for v in out.values())} / {len(out)} ({time.time()-t0:.0f}s) -> {fp}",
          flush=True)


def table(limit_sfx=""):
    """Per-structure ground truth and R quantities, keyed (set, i)."""
    lab = pickle.load(open(DATA_DIR / "n21" / "labels.pkl", "rb"))
    rlab = pickle.load(open(OUT / f"relaxed_labels{limit_sfx}.pkl", "rb"))
    full = json.load(open(DATA_DIR / "n13_full_relaxall.json"))["sets"]
    rnn = json.load(open(DATA_DIR / "n13_relaxed_nn_relaxall.json"))
    F_train = np.load(F_TRAIN)
    rows = []
    for s in SETS:
        Fq = np.asarray(sum((json.loads(Path(f).read_text())["f_r"] for f in
                             sorted(glob.glob(str(DATA_DIR / "n13_full" / "A" / f"{s}_[0-9][0-9][0-9][0-9][0-9].json")))), []),
                        float)
        rel = {r["i"]: r for r in full[s]["relax"]}
        nn = {r["i"]: r for r in rnn[s]}
        for (ss, i), L in lab.items():
            if ss != s or (s, i) not in rlab:
                continue
            r = rel.get(i, {})
            fin = [j for j in L["cands"] if np.isfinite(F_train[j]).all()]
            rows.append(dict(set=s, i=i, copy=bool(L["match"]), copy_relaxed=bool(rlab[(s, i)]),
                             e_drop=r.get("e_drop_per_atom", np.nan), ehull_relaxed=r.get("ehull_relaxed", np.nan),
                             r_relax=r.get("r_before_after", np.nan), after_nn=nn.get(i, {}).get("after_nn", np.nan),
                             R_formula=float(np.abs(F_train[fin] - Fq[i]).max(1).min())
                             if fin and np.isfinite(Fq[i]).all() else np.inf))
    t = pd.DataFrame(rows)
    nov = ~t["copy"] & ~t["copy_relaxed"]
    t["cls"] = np.select([t["copy"], ~t["copy"] & t["copy_relaxed"],
                          nov & (t["ehull_relaxed"] < EH_S) & (t["e_drop"] < DROP_S), nov & (t["e_drop"] > DROP_U)],
                         ["C", "D", "S", "U"], "other")
    return t


def score_mixture(mix, ref, cal):
    """TNovD (gnn_gold) and CFTD (cftd_gnn_n) totals and terms, as b14_score.py; R per-structure fractions."""
    from b14_score import per_structure
    from b2_cftd_r import ALPHA
    from ndutils.ot_metrics import ot_plan, pairwise_euclidean
    G, M = np.vstack(mix["G"].to_numpy()), np.vstack(mix["M"].to_numpy())
    out = {}
    c = pairwise_euclidean(G, ref["Gt"])
    pi = ot_plan(c)
    tau, m = cal["gnn_gold"]
    q, me = per_structure(c, pi, tau, 1.0, True), per_structure(c, pi, tau, m, False)
    out.update(tnovd_total=float(q.mean() + me.mean()), tnovd_mem=float(me.mean()), tnovd_qual=float(q.mean()))
    del c, pi
    cc = cal["cftd"]
    cid = pairwise_euclidean(G, ref["Gc"]) / cal["norm"]["gnn"]
    cq = pairwise_euclidean(M, ref["Mc"]) / ref["mace_scale"] / cal["norm"]["qual"]
    pi = ot_plan(ALPHA * cid + (1.0 - ALPHA) * cq)
    mm = cid <= cc["tau_mem"]
    q = len(cid) * (pi * (cq - cc["tau_qual"]) * ((cq > cc["tau_qual"]) & ~mm)).sum(1)
    me = len(cid) * (pi * (cc["tau_mem"] - cid) * mm).sum(1) * cc["m"]
    out.update(cftd_total=float(q.mean() + me.mean()), cftd_mem=float(me.mean()), cftd_qual=float(q.mean()))
    near, relaxed = mix["after_nn"] < T_AXIS, mix["r_relax"] < T_AXIS
    out.update(R_copy=float((mix["R_formula"] < T_COPY).mean()),
               R_near_relaxed=float((near & relaxed).mean()), R_near_unrelaxed=float((near & ~relaxed).mean()),
               R_novel_relaxed=float((~near & relaxed).mean()), R_novel_unrelaxed=float((~near & ~relaxed).mean()))
    return out


def stage_mix(args):
    from joblib import Parallel, delayed
    from scipy.stats import spearmanr
    from b14_score import cftd_reference
    t0 = time.time()
    t = table(f"_limit{args.limit}" if args.limit else "")
    print(t.groupby(["set", "cls"]).size().unstack(fill_value=0).to_string(), flush=True)
    feats = {}
    for s in SETS:
        q = pd.read_parquet(DATA_DIR / "features" / "b2_mp20" / f"{RAW[s]}.parquet")
        feats[s] = {int(m[3:]): (g, mm) for m, g, mm in zip(q["material_id"], q["cftd_gnn"], q["mace_proj128"])}
    t["G"] = [feats[s].get(i, (None, None))[0] for s, i in zip(t["set"], t["i"])]
    t["M"] = [feats[s].get(i, (None, None))[1] for s, i in zip(t["set"], t["i"])]
    ok = t["G"].notna() & t["M"].notna() & np.isfinite(t["after_nn"]) & np.isfinite(t["r_relax"])
    t = t[ok].reset_index(drop=True)
    cal_t = json.load(open(DATA_DIR / "n1_tnovd_r_mp20_lc.json"))["calibration"]
    prior = json.load(open(DATA_DIR / "n2_cftd_r_mp20_lc.json"))
    Gt = np.vstack(pd.read_parquet(DATA_DIR / "features" / "n1_gnn" / "train_20000.parquet")["cftd_gnn"])
    Gc, Mc = cftd_reference()
    ref = {"Gt": Gt[np.isfinite(Gt).all(1)], "Gc": Gc, "Mc": Mc, "mace_scale": float(np.linalg.norm(Mc, axis=1).mean())}
    cal = {"gnn_gold": cal_t["gnn_gold"], "norm": prior["id_norm_mean_calib_cost"],
           "cftd": prior["calibration_norm"]["cftd_gnn_n"]}
    pools = {c: np.flatnonzero(t["cls"] == c) for c in ("C", "D", "S", "U")}
    print({c: len(v) for c, v in pools.items()}, f"({time.time()-t0:.0f}s)", flush=True)
    n_mix = min(args.n_mix, *(len(v) for v in pools.values()))
    fs = np.round(np.linspace(0, 1, 11), 2)[:args.limit_f] if args.limit_f else np.round(np.linspace(0, 1, 11), 2)
    rng = np.random.default_rng(0)
    jobs = []
    for X in ("C", "D", "U"):
        for f in fs:
            for d in range(args.n_draw):
                k = int(round(f * n_mix))
                idx = np.r_[rng.choice(pools[X], k, replace=False), rng.choice(pools["S"], n_mix - k, replace=False)]
                jobs.append((X, float(f), d, idx))
    print(f"mixtures {len(jobs)} of {n_mix} structures ({time.time()-t0:.0f}s)", flush=True)
    res = Parallel(n_jobs=args.n_jobs)(delayed(score_mixture)(t.iloc[idx], ref, cal) for _, _, _, idx in jobs)
    recs = [dict(X=X, f=f, draw=d, **r) for (X, f, d, _), r in zip(jobs, res)]
    df = pd.DataFrame(recs)
    scores = [c for c in df.columns if c not in ("X", "f", "draw")]
    summ = {"n_mix": n_mix, "pools": {c: int(len(v)) for c, v in pools.items()},
            "classes_by_set": t.groupby(["set", "cls"]).size().unstack(fill_value=0).to_dict(orient="index"),
            "thresholds": {"EH_S": EH_S, "DROP_S": DROP_S, "DROP_U": DROP_U, "T_COPY": T_COPY, "T_AXIS": T_AXIS},
            "response": {}}
    for X, g in df.groupby("X"):
        summ["response"][X] = {}
        for sc in scores:
            m = g.groupby("f")[sc].agg(["mean", "std"])
            sd0 = float(m.loc[0.0, "std"]) if 0.0 in m.index else np.nan
            shift = (float(m.loc[0.2, "mean"] - m.loc[0.0, "mean"]) / sd0
                     if 0.2 in m.index and sd0 > 0 else np.nan)
            summ["response"][X][sc] = {"mean_by_f": m["mean"].round(5).to_dict(), "sd_by_f": m["std"].round(5).to_dict(),
                                       "spearman": float(spearmanr(g["f"], g[sc]).statistic) if g[sc].std() > 0 else 0.0,
                                       "shift_at_0.2_in_sd0": shift}
    sfx = "_test" if args.limit or args.limit_f else ""
    df.to_csv(DATA_DIR / f"n23_mixtures{sfx}.csv", index=False)
    (DATA_DIR / f"n23_mixtures{sfx}.json").write_text(json.dumps(summ, indent=1))
    for X in summ["response"]:
        print(X, {sc: round(v["spearman"], 2) for sc, v in summ["response"][X].items()}, flush=True)
    print(f"done ({time.time()-t0:.0f}s)")


def stage_extras(args):
    """(a) Which evaluation flags true copies (C) and distorted copies (D); (b) SUN rate per set against set scores."""
    from joblib import Parallel, delayed
    from pymatgen.analysis.structure_matcher import StructureMatcher
    from scipy.stats import spearmanr
    t = table()
    df, _ = train_formulas()
    mid = df["material_id"].to_numpy()
    ref20 = set(df.sample(n=20000, random_state=42)["material_id"])
    ref10 = set(df.sample(n=10000, random_state=42)["material_id"])
    lab = pickle.load(open(DATA_DIR / "n21" / "labels.pkl", "rb"))
    rlab = pickle.load(open(OUT / "relaxed_labels.pkl", "rb"))
    sc = json.load(open(DATA_DIR / "n14_tnovd_cftd.json"))["sets"]
    for v in ("tnovd_gnn_gold", "cftd_gnn_n"):
        mm = {}
        for s in SETS:
            mm.update({(s, int(i[3:])): m for i, m in zip(sc[RAW[s]]["ids"], sc[RAW[s]][v]["mem_i"])})
        t[v] = [mm.get((s, i), np.nan) for s, i in zip(t["set"], t["i"])]
    src = [mid[lab[(s, i)]["match"] or rlab[(s, i)]] if (lab[(s, i)]["match"] or rlab[(s, i)]) else []
           for s, i in zip(t["set"], t["i"])]
    t["in20"] = [any(m in ref20 for m in x) for x in src]
    t["in10"] = [any(m in ref10 for m in x) for x in src]
    out = {"flags": {}}
    for c in ("C", "D"):
        g = t[t["cls"] == c]
        near, relaxed = g["after_nn"] < T_AXIS, g["r_relax"] < T_AXIS
        out["flags"][c] = {
            "n": int(len(g)),
            "R_copy (R_formula<0.06, as generated)": float((g["R_formula"] < T_COPY).mean()),
            "R_near (relaxed form within 0.03 of training)": float(near.mean()),
            "R_near_unrelaxed": float((near & ~relaxed).mean()),
            "tnovd_mem>0 (source in 20k ref)": float((g.loc[g["in20"], "tnovd_gnn_gold"] > 0).mean()),
            "n_in20": int(g["in20"].sum()),
            "cftd_mem>0 (source in 10k ref)": float((g.loc[g["in10"], "cftd_gnn_n"] > 0).mean()),
            "n_in10": int(g["in10"].sum())}
    # SUN: stable (E_hull of the relaxed structure < 0.1), novel (no copy before or after relaxation), unique
    # (no StructureMatcher match with an earlier stable-novel structure of the same set and formula)
    sm = StructureMatcher()
    sun = {}
    for s in SETS:
        g = t[(t["set"] == s) & ~t["copy"] & ~t["copy_relaxed"] & (t["ehull_relaxed"] < EH_S)]
        rel = relaxed_structures(s)
        groups = {}
        for i in g["i"]:
            if i in rel:
                groups.setdefault(rel[i].composition.reduced_formula, []).append(rel[i])

        def n_unique(ss):
            u = []
            for x in ss:
                if not any(sm.fit(x, y) for y in u):
                    u.append(x)
            return len(u)
        nu = sum(Parallel(n_jobs=args.n_jobs)(delayed(n_unique)(v) for v in groups.values()))
        n = int((t["set"] == s).sum())
        sun[s] = {"n": n, "stable_novel": float(len(g) / n), "SUN": float(nu / n)}
    rel_t = json.load(open(DATA_DIR / "n14_tnovd_cftd.json"))["sets"]
    for s in SETS:
        g = t[t["set"] == s]
        sun[s].update(tnovd_total=rel_t[RAW[s]]["tnovd_gnn_gold"]["total"], cftd_total=rel_t[RAW[s]]["cftd_gnn_n"]["total"],
                      R_novel_relaxed=float(((g["after_nn"] >= T_AXIS) & (g["r_relax"] < T_AXIS)).mean()))
    keys = list(sun)
    v = {k: [sun[s][k] for s in keys] for k in ("SUN", "tnovd_total", "cftd_total", "R_novel_relaxed")}
    out["sun"] = sun
    out["spearman_with_SUN"] = {k: float(spearmanr(v["SUN"], v[k]).statistic) for k in ("tnovd_total", "cftd_total",
                                                                                         "R_novel_relaxed")}
    (DATA_DIR / "n23_extras.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["relabel", "mix", "extras"])
    ap.add_argument("--n-jobs", type=int, default=32)
    ap.add_argument("--limit", type=int, default=None, help="relabel/mix tests: structures per set")
    ap.add_argument("--n-mix", type=int, default=1000)
    ap.add_argument("--n-draw", type=int, default=5)
    ap.add_argument("--limit-f", type=int, default=None, help="tests: first levels of f only")
    args = ap.parse_args()
    {"relabel": stage_relabel, "mix": stage_mix, "extras": stage_extras}[args.stage](args)


if __name__ == "__main__":
    main()
