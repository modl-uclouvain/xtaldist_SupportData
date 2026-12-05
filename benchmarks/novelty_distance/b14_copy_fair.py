"""N14: copy detection scored against copy labels found independently of R.

Labels (raw test + generator sets): StructureMatcher copy of a training structure among the 5
nearest by R (b13_identity.py, full training split) OR among the 5 nearest by the GNN embedding
(b14_sm_gnn.py, 20k TNovD reference). Each detector is scored on the copies it can see: R on all;
TNovD on copies with a matched source in its 20k reference; CFTD on copies with a source in its 10k
reference (non-copies always kept).
Detectors:
  R_top5      same-formula nearest R distance among the 5 nearest by R (component A as run)
  R_formula   R distance to the nearest training structure with the same reduced formula,
              searched over all training structures with that formula
  tnovd_*, cftd_gnn_n   per-structure memorisation contributions (b14_score.py)
--confirm-formula: also run StructureMatcher on each structure and its R_formula nearest training
structure, and add confirmed pairs to the labels (proposals from R top-5, GNN top-5 and R_formula;
StructureMatcher decides). Without it the R_formula "false positives" include pairs never checked.
Run (novelty_env):  python b14_copy_fair.py [--confirm-formula --out n14_copy_fair_v2.json]
"""
from __future__ import annotations

import collections
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

from b13_identity import F_TRAIN  # noqa: E402
from ndutils.paths import DATA_DIR, MP20_DIR  # noqa: E402

SETS = ["test", "gen_mattergen", "gen_diffcsp", "gen_diffcsppp", "gen_cdvae", "gen_adit",
        "gen_chemeleon"]
RAW = {"test": "clean_test", **{s: "xtalmet_" + s[4:] for s in SETS[1:]}}
SC = ["tnovd_gnn_d29", "tnovd_gnn_gold", "cftd_gnn_n"]


def main():
    import argparse
    from joblib import Parallel, delayed
    from pymatgen.core import Composition
    from b13_pilot import sm_match
    from ndutils.structures import load_mp20
    ap = argparse.ArgumentParser()
    ap.add_argument("--confirm-formula", action="store_true")
    ap.add_argument("--out", default="n14_copy_fair.json")
    ap.add_argument("--n-jobs", type=int, default=32)
    ap.add_argument("--labels-out", default=None, help="per-structure labels pickle under data/")
    args = ap.parse_args()
    train = load_mp20("train", seed=0)[0] if args.confirm_formula else None
    df = pd.read_csv(MP20_DIR / "train.csv", index_col=0)
    mid = df["material_id"].to_numpy()
    tf = np.array([Composition(f).reduced_formula for f in df["pretty_formula"]])
    ref20 = set(df.sample(n=20000, random_state=42)["material_id"])
    ref10 = set(df.sample(n=10000, random_state=42)["material_id"])
    F_train = np.load(F_TRAIN)
    by_formula = collections.defaultdict(list)
    for j, f in enumerate(tf):
        if np.isfinite(F_train[j]).all():
            by_formula[f].append(j)
    full = json.load(open(DATA_DIR / "n13_full_relaxall.json"))["sets"]
    gnn = json.load(open(DATA_DIR / "n14_sm_gnn.json"))["sets"]
    sc = json.load(open(DATA_DIR / "n14_tnovd_cftd.json"))["sets"]
    rnn = json.load(open(DATA_DIR / "n13_relaxed_nn_relaxall.json"))
    rows = collections.defaultdict(list)
    per_set = {}
    for s in SETS:
        with open(DATA_DIR / "n13_full" / "sets" / f"{s}.pkl", "rb") as fh:
            S = pickle.load(fh)["structures"]
        fr = []
        for f in sorted((DATA_DIR / "n13_full" / "A").glob(f"{s}_[0-9][0-9][0-9][0-9][0-9].json")):
            fr += json.loads(f.read_text())["f_r"]
        Fq = np.asarray(fr, float)
        f = full[s]
        nn = {r["i"]: r for r in rnn[s]}
        mem = {v: {int(i[3:]): m for i, m in zip(sc[RAW[s]]["ids"], sc[RAW[s]][v]["mem_i"])}
               for v in SC}
        lab_r = lab_g = 0
        for i in sorted(mem[SC[0]]):
            src = [mid[f["nn_train_index"][i][k]] for k in f["sm_match_ranks"][i]]
            src += [gnn[s]["nn_material_id"][i][k] for k in gnn[s]["sm_match_ranks"][i]]
            lab_r += bool(f["sm_match_ranks"][i]); lab_g += bool(gnn[s]["sm_match_ranks"][i])
            cand = by_formula.get(S[i].composition.reduced_formula, [])
            if cand and np.isfinite(Fq[i]).all():
                dc = np.abs(F_train[cand] - Fq[i]).max(1)
                r_formula, j_formula = float(dc.min()), cand[int(dc.argmin())]
            else:
                r_formula, j_formula = np.inf, -1
            rows["j_formula"].append(j_formula)
            rows["struct"].append(S[i])
            rows["set"].append(s)
            rows["i"].append(i)
            rows["formula"].append(S[i].composition.reduced_formula)
            rows["copy"].append(bool(src))
            rows["in20"].append(any(m in ref20 for m in src))
            rows["in10"].append(any(m in ref10 for m in src))
            rows["R_top5"].append(min(nn[i]["before_same_formula"] or [np.inf]))
            rows["R_formula"].append(r_formula)
            for v in SC:
                rows[v].append(mem[v][i])
        per_set[s] = {"sm_via_R": lab_r, "sm_via_gnn": lab_g}
    structs = rows.pop("struct")
    d = {k: np.asarray(v) for k, v in rows.items()}
    y = d["copy"]
    if args.confirm_formula:
        todo = np.flatnonzero((d["j_formula"] >= 0) & ~y)
        res = Parallel(n_jobs=args.n_jobs)(delayed(sm_match)(structs[i], [train[d["j_formula"][i]]])
                                           for i in todo)
        conf = todo[[bool(r) for r in res]]
        y = y.copy()
        y[conf] = True
        src = mid[d["j_formula"][conf]]
        d["in20"][conf] |= np.isin(src, list(ref20))
        d["in10"][conf] |= np.isin(src, list(ref10))
        for s in SETS:
            per_set[s]["added_via_R_formula"] = int((d["set"][conf] == s).sum())
    out = {"n": int(len(y)), "n_copies_union": int(y.sum()), "per_set_labels": per_set, "auc": {},
           "threshold": {}, "per_set_copy_fraction": {}}
    big = 10.0
    for v, inref in (("R_top5", None), ("R_formula", None), ("tnovd_gnn_d29", d["in20"]),
                     ("tnovd_gnn_gold", d["in20"]), ("cftd_gnn_n", d["in10"])):
        keep = np.ones_like(y) if inref is None else (~y | inref)
        score = -np.minimum(d[v], big) if v.startswith("R_") else d[v]
        out["auc"][v] = {"auc": float(roc_auc_score(y[keep], score[keep])),
                         "n_pos": int((y & keep).sum())}
    for v in ("R_top5", "R_formula"):
        for t in (0.02, 0.04, 0.06, 0.08):
            p = d[v] < t
            out["threshold"][f"{v}<{t}"] = {"recall": float(p[y].mean()),
                                           "precision": float(y[p].mean()) if p.any() else None,
                                           "agreement": float((p == y).mean())}
    for s in SETS:
        m = d["set"] == s
        out["per_set_copy_fraction"][s] = {"union_SM": float(y[m].mean()),
                                           "R_formula<0.06": float((d["R_formula"][m] < 0.06).mean())}
    if args.labels_out:  # per-structure labels for later analyses (b15)
        lab = {s: {"index": d["i"][d["set"] == s].tolist(), "copy": y[d["set"] == s].tolist(),
                   "formula": d["formula"][d["set"] == s].tolist()} for s in SETS}
        fp = DATA_DIR / args.labels_out
        if fp.exists():
            raise FileExistsError(fp)
        pickle.dump(lab, open(fp, "wb"))
    (DATA_DIR / args.out).write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
