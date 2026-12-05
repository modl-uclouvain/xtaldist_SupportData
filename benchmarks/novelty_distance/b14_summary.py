"""N13/N14 summary over the fully relaxed sets (NOVELTY_REFRAME_PLAN.md components A-D).

Inputs: data/n13_full_relaxall.json, data/n13_relaxed_nn_relaxall.json, data/n14_tnovd_cftd.json.
  1  relaxation: convergence, R(raw, relaxed) vs energy released (Spearman)
  2  two-axis profile: relaxation distance R(raw, relaxed) x novelty after relaxation
     R(relaxed, nearest training), fractions over thresholds t in T_GRID, median E_hull per group
  3  block that sets the nearest-training distance, raw vs relaxed (non-copies only)
  4  copy detection per structure against StructureMatcher (pooled test + generators, raw and
     relaxed): ROC AUC of R (same-formula nearest distance, negated) and of TNovD / CFTD
     per-structure memorisation contributions; fraction of control copies with mem_i > 0
  5  quality per structure: Spearman of TNovD / CFTD per-structure quality terms and of
     R(raw, relaxed) against MACE E_hull of the raw structure
Run (novelty_env):  python b14_summary.py   ->  data/n14_summary.json
"""
from __future__ import annotations

import collections
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

DATA = Path(__file__).resolve().parent / "data"
SETS = ["test", "gen_mattergen", "gen_diffcsp", "gen_diffcsppp", "gen_cdvae", "gen_adit",
        "gen_chemeleon"]
RAW_NAME = {"test": "clean_test", **{s: "xtalmet_" + s[4:] for s in SETS[1:]}}
T_GRID = [0.02, 0.03, 0.04, 0.06]
SCORES = ["tnovd_gnn_d29", "tnovd_gnn_gold", "cftd_gnn_n"]


def by_id(rec, key, sub):
    return {int(i[3:]): v for i, v in zip(rec["ids"], rec[key][sub])}


def main():
    full = json.load(open(DATA / "n13_full_relaxall.json"))["sets"]
    rnn = json.load(open(DATA / "n13_relaxed_nn_relaxall.json"))
    sc = json.load(open(DATA / "n14_tnovd_cftd.json"))["sets"]
    out = {"relaxation": {}, "two_axis": {}, "blocks": {}, "copy_auc": {}, "controls": {},
           "quality": {}}

    pooled = collections.defaultdict(list)
    for s in SETS:
        rel = {o["i"]: o for o in full[s]["relax"]}
        nn = {r["i"]: r for r in rnn[s]}
        idx = sorted(i for i in rel if "steps" in rel[i] and i in nn)
        x = np.array([rel[i]["r_before_after"] for i in idx])
        y = np.array([nn[i]["after_nn"] for i in idx])
        ed = np.array([rel[i]["e_drop_per_atom"] for i in idx])
        eh_rel = np.array([rel[i]["ehull_relaxed"] for i in idx], float)
        eh_raw = np.asarray(full[s]["ehull"], float)[idx]
        ok = np.isfinite(x) & np.isfinite(ed)
        out["relaxation"][s] = {
            "n": len(idx), "converged": float(np.mean([rel[i]["converged"] for i in idx])),
            "median_e_drop": float(np.median(ed)), "median_r_raw_relaxed": float(np.nanmedian(x)),
            "spearman_r_vs_e_drop": float(spearmanr(x[ok], ed[ok])[0]),
            "median_ehull_raw": float(np.nanmedian(eh_raw)),
            "median_ehull_relaxed": float(np.nanmedian(eh_rel))}
        pooled["x"] += list(x[ok]); pooled["ed"] += list(ed[ok])
        prof = {}
        for t in T_GRID:
            g = {"near_relaxed": (x <= t) & (y <= t), "near_unrelaxed": (x > t) & (y <= t),
                 "novel_relaxed": (x <= t) & (y > t), "novel_unrelaxed": (x > t) & (y > t)}
            prof[str(t)] = {k: {"frac": float(m.mean()),
                                "median_ehull_relaxed": float(np.nanmedian(eh_rel[m])) if m.any()
                                else None} for k, m in g.items()}
        out["two_axis"][s] = prof
        noncopy = [i for i in idx if not nn[i]["before_sm"]]
        nc_after = [i for i in idx if not nn[i]["after_sm"]]
        out["blocks"][s] = {
            "raw": dict(collections.Counter(nn[i]["before_block"] for i in noncopy)),
            "relaxed": dict(collections.Counter(nn[i]["after_block"] for i in nc_after))}
    out["relaxation"]["pooled_spearman_r_vs_e_drop"] = float(spearmanr(pooled["x"], pooled["ed"])[0])

    # copy detection
    for stage, rkey, smkey, sname in (("raw", "before_same_formula", "before_sm", RAW_NAME),
                                      ("relaxed", "after_same_formula", "after_sm",
                                       {s: f"n14_relaxed_{s}" for s in SETS})):
        ys, cols = [], collections.defaultdict(list)
        for s in SETS:
            nn = {r["i"]: r for r in rnn[s]}
            rec = sc[sname[s]]
            mem = {v: by_id(rec, v, "mem_i") for v in SCORES}
            idx = sorted(set(nn) & set(mem[SCORES[0]]))
            ys += [nn[i][smkey] for i in idx]
            cols["R_same_formula"] += [-min(nn[i][rkey] or [1.0]) for i in idx]
            for v in SCORES:
                cols[v] += [mem[v][i] for i in idx]
        y = np.array(ys)
        out["copy_auc"][stage] = {"n": int(len(y)), "n_copies": int(y.sum()),
                                  **{k: float(roc_auc_score(y, v)) for k, v in cols.items()}}
    for c in ["n14_train_iso", "n14_train_super", "n14_train_noise_0.01", "n14_train_noise_0.03",
              "n14_train_noise_0.10"]:
        out["controls"][c] = {v: float(np.mean(np.asarray(sc[c][v]["mem_i"]) > 0)) for v in SCORES}

    # quality vs raw E_hull
    for s in SETS:
        rel = {o["i"]: o for o in full[s]["relax"]}
        eh = np.asarray(full[s]["ehull"], float)
        rec = sc[RAW_NAME[s]]
        q = {v: by_id(rec, v, "qual_i") for v in SCORES}
        idx = [i for i in sorted(q[SCORES[0]]) if np.isfinite(eh[i]) and i in rel
               and np.isfinite(rel[i].get("r_before_after", np.nan))]
        r = {v: float(spearmanr([q[v][i] for i in idx], eh[idx])[0]) for v in SCORES}
        r["R_raw_relaxed"] = float(spearmanr([rel[i]["r_before_after"] for i in idx], eh[idx])[0])
        out["quality"][s] = r
    (DATA / "n14_summary.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
