"""Numbers for the paper's inversion section (final decoder, L1, L2), written to one JSON.

Inputs (xtaldist_inv/): final runs pipeline_results_paper_k50_final_{search,retr}, L1 latent/results_l1,
L2 latent/l2/l2_analysis.csv + l2_rows.csv; free-coordinate counts results/20261123/x3a_free_params_k50.json.
Success and failure categories as in diagnostics/failure_modes/failure_modes.py.
Run outputs are read from $XTALDIST_INV (default inversion/results/raw, which holds the inputs listed above).
Usage: python scripts/final_summary_20261125.py results/20261125/final_inversion_summary.json
"""
import glob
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


def load(pattern):
    return {r["row"]: r for f in glob.glob(str(INV / pattern)) for r in map(json.loads, open(f))}


def bucket(f):
    return "0" if f == 0 else "1-5" if f <= 5 else "6-11" if f <= 11 else ">=12"


def main():
    out = {}
    runs = {c: load(f"pipeline_results_paper_k50_final_{c}/recon_strat_n50_recovered/N*/records.jsonl")
            for c in ("search", "retr")}
    cat = {c: {k: category(r) for k, r in R.items()} for c, R in runs.items()}
    S, R = cat["search"], cat["retr"]
    out["n_rows"] = len(R)
    out["categories"] = {c: dict(Counter(v.values())) for c, v in cat.items()}
    out["success_by_n"] = {c: {n: float(np.mean([cat[c][k] == "success" for k in R if runs[c][k]["true_n"] == n]))
                               for n in range(2, 21)} for c in cat}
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

    l1 = {}
    for s in ("0.0", "0.01", "0.03", "0.1"):
        rs = list(load(f"latent/results_l1/sigma{s}/N*/records.jsonl").values())
        c = Counter(category(r) for r in rs)
        l1[s] = {"rows": len(rs), "success": c["success"], "categories": dict(c),
                 "joint_ns_correct": sum(bool(r.get("joint_top1")) for r in rs),
                 "success_n_le6": sum(category(r) == "success" for r in rs if r["true_n"] <= 6),
                 "success_n_ge7": sum(category(r) == "success" for r in rs if r["true_n"] >= 7)}
    clean = {r["material_id"]: category(r) == "success" for r in runs["retr"].values()}
    z = load("latent/results_l1/sigma0.0/N*/records.jsonl").values()
    l1["control_vs_clean"] = {"sigma0": sum(category(r) == "success" for r in z),
                              "clean_same_rows": sum(clean[r["material_id"]] for r in z)}
    out["L1"] = l1

    d = pd.read_csv(INV / "latent" / "l2" / "l2_analysis.csv")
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
    l2["lattice_residual_median"] = {f"{k}_{t}": float(v) for (k, t), v in
                                     m.groupby(["kind", "t"])["lat_residual"].median().items()}
    out["L2"] = l2
    Path(sys.argv[1]).write_text(json.dumps(out, indent=1, default=int))
    print(json.dumps({k: out[k] for k in ("categories", "gains", "losses", "success_by_free_coords")}, default=int))


if __name__ == "__main__":
    main()
