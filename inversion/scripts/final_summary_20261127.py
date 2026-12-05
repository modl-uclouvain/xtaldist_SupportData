"""Numbers for the paper's inversion section with the final decoder (--lattice_fixes --cell_check_either, 2026-11-27),
written to one JSON. Same quantities as final_summary_20261125.py, on the full reruns, plus the generated crystals
(T3) and the change against the previous decoder (rows rerun identically; previous runs as in 20261125).

Inputs (xtaldist_inv/): eval final_cc/results_eval_{search,retr}; T3 final_cc/results_t3_{search,retr} with
t3_generated/data/t3_rows.csv; L1 latent/results_l1_final; L2 latent/l2/l2_analysis_final.csv + l2_rows.csv;
without retrieval (2026-11-28): L1 latent/results_l1_final_search, L2 latent/l2/l2_analysis_final_search.csv
(keys L1_search_only, L2_search_only);
free-coordinate counts results/20261123/x3a_free_params_k50.json; previous decoder
pipeline_results_paper_k50_final_{search,retr} and t3_generated/results_{search,retr}.
Success and failure categories as in diagnostics/failure_modes/failure_modes.py.
Run outputs are read from $XTALDIST_INV (default inversion/results/raw, which holds the inputs listed above).
Usage: python scripts/final_summary_20261127.py results/20261127/final_inversion_summary.json
"""
import glob
import re
import json
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
INV = Path(os.environ.get("XTALDIST_INV", HERE / "results" / "raw"))  # run outputs; default: copy in the repo
sys.path.insert(0, str(HERE / "diagnostics" / "failure_modes"))
from failure_modes import category  # noqa: E402


EVAL = {c: f"final_cc/results_eval_{c}/*/records.jsonl" for c in ("search", "retr")}
PREV = {c: f"pipeline_results_paper_k50_final_{c}/recon_strat_n50_recovered/N*/records.jsonl" for c in ("search", "retr")}
T3 = {c: f"final_cc/results_t3_{c}/*/records.jsonl" for c in ("search", "retr")}
T3_PREV = {c: f"t3_generated/results_{c}/*/records.jsonl" for c in ("search", "retr")}


def load(pattern):
    return {r["row"]: r for f in glob.glob(str(INV / pattern)) for r in map(json.loads, open(f))}


def bucket(f):
    return "0" if f == 0 else "1-5" if f <= 5 else "6-11" if f <= 11 else ">=12"


def l1_summary(root, runs, cfg="retr"):
    """Noise test (L1) under one results root."""
    l1 = {}
    for s in ("0.0", "0.01", "0.03", "0.1"):
        rs = list(load(f"{root}/sigma{s}/N*/records.jsonl").values())
        c = Counter(category(r) for r in rs)
        l1[s] = {"rows": len(rs), "success": c["success"], "categories": dict(c),
                 "joint_ns_correct": sum(bool(r.get("joint_top1")) for r in rs),
                 "success_n_le6": sum(category(r) == "success" for r in rs if r["true_n"] <= 6),
                 "success_n_ge7": sum(category(r) == "success" for r in rs if r["true_n"] >= 7)}
    clean = {r["material_id"]: category(r) == "success" for r in runs[cfg].values()}
    z = load(root + "/sigma0.0/N*/records.jsonl").values()
    l1["control_vs_clean"] = {"sigma0": sum(category(r) == "success" for r in z),
                              "clean_same_rows": sum(clean[r["material_id"]] for r in z)}
    return l1


def l2_summary(fn):
    """Straight-line interpolation (L2) from one analysis CSV."""
    d = pd.read_csv(INV / "latent" / "l2" / fn)
    m = pd.read_csv(INV / "latent" / "l2" / "l2_rows.csv")
    d["sg_A"] = m["sg_A"].to_numpy()
    for c in d.columns:
        if c.endswith(("match_A", "match_B", "framework_A", "valid", "ordered", "decoded")):
            d[c] = d[c].map({True: True, False: False, "True": True, "False": False}).fillna(False).astype(bool)
    l2 = {"substitution": {}, "polymorph": {}}
    for t, g in d[d["kind"] == "substitution"].groupby("t"):
        fw = g[g["geo_framework_A"]]
        l2["substitution"][str(t)] = {
            "pairs": len(g), "decoded": int(g["geo_decoded"].sum()), "framework_A_geo": int(g["geo_framework_A"].sum()),
            "framework_A_sel": int(g["sel_framework_A"].sum()), "sg_A_geo": int((g["geo_sg"] == g["sg_A"]).sum()),
            "valid_geo": int(g["geo_valid"].sum()), "ordered_geo": int(g["geo_ordered"].sum()),
            "vegard_abs_median_framework": float(fw["geo_vegard_dev"].abs().median()),
            "x_B_median": float(g["x_B_rec"].median())}
    for t, g in d[d["kind"] == "polymorph"].groupby("t"):
        dec = g[g["sel_decoded"]]
        de = dec["E_relax"] - np.minimum(dec["E_A_relax"], dec["E_B_relax"])
        l2["polymorph"][str(t)] = {
            "pairs": len(g), "decoded": len(dec), "valid": int(dec["sel_valid"].sum()),
            "match_A": int(dec["sel_match_A"].sum()), "match_B": int(dec["sel_match_B"].sum()),
            "distinct": int((~dec["sel_match_A"] & ~dec["sel_match_B"]).sum()),
            "dE_relax_above_lower_endpoint": [round(float(x), 3) for x in de.dropna()]}
    # interior points (0 < t < 1), aggregated as printed in the paper
    sub = d[(d["kind"] == "substitution") & (d["t"] > 0) & (d["t"] < 1)].copy()

    def nearest_int(r):  # recovered n_B equals the integer nearest to t (n_A + n_B)
        comp = {re.match(r"([A-Za-z]+)(\d+)", x).group(1): int(re.match(r"([A-Za-z]+)(\d+)", x).group(2))
                for x in str(r["comp_rec"]).split()}
        ea, eb = r["label"].split("->")
        na, nb = comp.get(ea, 0), comp.get(eb, 0)
        return na + nb > 0 and abs(nb - r["t"] * (na + nb)) <= 0.5
    l2["substitution_interior"] = {
        "points": len(sub), "decoded_geo": int(sub["geo_decoded"].sum()),
        "ordered_geo": int(sub["geo_ordered"].sum()),
        "disordered_geo": int((sub["geo_decoded"] & ~sub["geo_ordered"]).sum()),
        "valid_geo": int(sub["geo_valid"].sum()),
        "composition_nearest_integer": int(sum(nearest_int(r) for _, r in sub.iterrows()))}
    pol = d[(d["kind"] == "polymorph") & (d["t"] > 0) & (d["t"] < 1)]
    dec = pol[pol["sel_decoded"]]
    de = (dec["E_relax"] - np.minimum(dec["E_A_relax"], dec["E_B_relax"])).dropna()
    l2["polymorph_interior"] = {
        "points": len(pol), "decoded": len(dec), "valid": int(dec["sel_valid"].sum()),
        "ordered": int(dec["sel_ordered"].sum()),
        "distinct": int((~dec["sel_match_A"] & ~dec["sel_match_B"]).sum()),
        "relaxed": len(de), "dE_min": float(de.min()), "dE_max": float(de.max()), "dE_median": float(de.median())}
    l2["lattice_residual_median"] = {f"{k}_{t}": float(v) for (k, t), v in
                                     m.groupby(["kind", "t"])["lat_residual"].median().items()}
    return l2


def main():
    out = {}
    runs = {c: load(EVAL[c])
            for c in ("search", "retr")}
    cat = {c: {k: category(r) for k, r in R.items()} for c, R in runs.items()}
    S, R = cat["search"], cat["retr"]
    out["n_rows"] = len(R)
    out["success"] = {c: sum(v == "success" for v in cat[c].values()) for c in cat}
    out["rate"] = {c: out["success"][c] / len(cat[c]) for c in cat}
    prev = {c: {k: category(r) for k, r in load(PREV[c]).items()} for c in cat}
    out["previous_decoder"] = {c: {"rows": len(prev[c]), "success": sum(v == "success" for v in prev[c].values()),
                                   "gained": sum(prev[c].get(k) != "success" and cat[c][k] == "success" for k in cat[c]),
                                   "lost": sum(prev[c].get(k) == "success" and cat[c][k] != "success" for k in cat[c])}
                               for c in cat}
    out["categories"] = {c: dict(Counter(v.values())) for c, v in cat.items()}
    out["success_by_n"] = {c: {n: float(np.mean([cat[c][k] == "success" for k in R if runs[c][k]["true_n"] == n]))
                               for n in range(2, 21)} for c in cat}
    # N range of the latent-space tests (N <= 12) against N = 13..20 (pooled over rows)
    out["success_n_le12_vs_13_20"] = {c: {b: float(np.mean([cat[c][k] == "success" for k in R if lo <= runs[c][k]["true_n"] <= hi]))
                                          for b, lo, hi in (("2-12", 2, 12), ("13-20", 13, 20))} for c in cat}
    out["gains"] = sum(S[k] != "success" and R[k] == "success" for k in R)
    out["losses"] = sum(S[k] == "success" and R[k] != "success" for k in R)
    out["gain_categories"] = dict(Counter(S[k] for k in R if S[k] != "success" and R[k] == "success"))
    fc = {x["row"]: x["free_coords"] for x in
          json.load(open(HERE / "results" / "20261123" / "x3a_free_params_k50.json"))["rows"]}
    fb = {}
    for k in R:
        b = fb.setdefault(bucket(fc[k]), {"rows": 0, "search": 0, "retr": 0})
        b["rows"] += 1
        b["search"] += S[k] == "success"
        b["retr"] += R[k] == "success"
    out["success_by_free_coords"] = fb

    t3rows = pd.read_csv(INV / "t3_generated" / "data" / "t3_rows.csv").set_index("row")
    t3 = {}
    for c in ("search", "retr"):
        cur = {k: category(r) for k, r in load(T3[c]).items()}
        old = {k: category(r) for k, r in load(T3_PREV[c]).items()}
        rows = t3rows.loc[sorted(cur)]
        ok = pd.Series({k: v == "success" for k, v in cur.items()}).loc[rows.index]
        nb = pd.cut(rows["N"], [1, 6, 12, 20], labels=["2-6", "7-12", "13-20"])
        t3[c] = {"rows": len(cur), "success": int(ok.sum()), "rate": float(ok.mean()),
                 "categories": dict(Counter(cur.values())),
                 "by_N": {str(b): [int(ok[nb == b].sum()), int((nb == b).sum())] for b in nb.cat.categories},
                 "by_type_seen": {str(t): [int(ok[rows["type_seen"] == t].sum()), int((rows["type_seen"] == t).sum())]
                                  for t in (True, False)},
                 "by_generator": {g: [int(ok[rows["gen"] == g].sum()), int((rows["gen"] == g).sum())]
                                  for g in sorted(rows["gen"].unique())},
                 "sg_1_2": [int(ok[rows["sg"].isin([1, 2])].sum()), int(rows["sg"].isin([1, 2]).sum())],
                 "previous_decoder_success": sum(v == "success" for v in old.values()),
                 "gained": sum(old.get(k) != "success" and v == "success" for k, v in cur.items()),
                 "lost": sum(old.get(k) == "success" and v != "success" for k, v in cur.items())}
    out["T3"] = t3

    out["L1"] = l1 = l1_summary("latent/results_l1_final", runs)
    out["L1_search_only"] = l1_summary("latent/results_l1_final_search", runs, "search")  # coordinate search without retrieval
    out["L2"] = l2_summary("l2_analysis_final.csv")
    out["L2_search_only"] = l2_summary("l2_analysis_final_search.csv")
    Path(sys.argv[1]).write_text(json.dumps(out, indent=1, default=int))
    print(json.dumps({k: out[k] for k in ("success", "rate", "previous_decoder", "categories", "gains", "losses",
                                         "success_by_free_coords")}, default=int))
    print(json.dumps({c: {k: v for k, v in t.items() if k != "categories"} for c, t in t3.items()}, default=int))
    print(json.dumps({s: {k: v for k, v in l1[s].items() if k != "categories"} for s in l1 if s != "control_vs_clean"}))


if __name__ == "__main__":
    main()
