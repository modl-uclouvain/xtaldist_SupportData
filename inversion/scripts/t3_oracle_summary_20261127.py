"""Oracle decomposition on the 450 generated crystals (T3) with the final decoder's cell rule, into one JSON.

Input: xtaldist_inv/t3_generated/oracle/t3o_fit_final.jsonl (t3o_fit.py --final-cell; one record per row, last record
kept) and t3_generated/data/t3_rows.csv. Per group (all; SG 1/2; SG > 2; N 2-6 / 7-12 / 13-20; structure type seen /
unseen): rows; true discrete structure given, coordinate search at the decoder's budget ("wide") and at 10x,
selected candidate full match and framework match; refinement from the true free coordinates in the decoder's cell
(framework / full match); recovered lattice equal to the generated one; cell source counts.
Run outputs are read from $XTALDIST_INV (default inversion/results/raw, which holds the inputs listed above).
Usage (orb_env): python scripts/t3_oracle_summary_20261127.py results/20261127/t3_oracle_summary.json
"""
import collections
import json
import os
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parents[1]
INV = Path(os.environ.get("XTALDIST_INV", HERE / "results" / "raw"))  # run outputs; default: copy in the repo
T3 = INV / "t3_generated"


def main():
    recs = {}
    for line in open(T3 / "oracle" / "t3o_fit_final.jsonl"):
        if line.strip():
            r = json.loads(line)
            recs[r["row"]] = r
    meta = pd.read_csv(T3 / "data" / "t3_rows.csv").set_index("row")
    rs = list(recs.values())
    for r in rs:
        m = meta.loc[r["row"]]
        r["_sg12"] = int(r.get("sg", m.sg)) in (1, 2)
        r["_band"] = "2-6" if r["n"] <= 6 else ("7-12" if r["n"] <= 12 else "13-20")
        r["_seen"] = bool(m.type_seen)
    groups = {"all": rs, "sg_1_2": [r for r in rs if r["_sg12"]], "sg_gt_2": [r for r in rs if not r["_sg12"]],
              "type_seen": [r for r in rs if r["_seen"]], "type_unseen": [r for r in rs if not r["_seen"]]}
    for b in ("2-6", "7-12", "13-20"):
        groups[f"N_{b}"] = [r for r in rs if r["_band"] == b]
    out = {"errors": sum("error" in r for r in rs)}
    for g, x in groups.items():
        o = {"rows": len(x), "cell_source": dict(collections.Counter(r.get("lattice_source") for r in x)),
             "recovered_lattice_matches": sum(bool(r.get("rec_lattice_match")) for r in x),
             "polish_true_framework": sum(bool(r.get("exact", {}).get("polish_fw")) for r in x),
             "polish_true_full": sum(bool(r.get("exact", {}).get("polish_sm_match")) for r in x)}
        for s in ("wide", "x10"):
            o[f"{s}_selected_full"] = sum(bool(r.get(s, {}).get("sel_sm")) for r in x)
            o[f"{s}_selected_framework"] = sum(bool(r.get(s, {}).get("sel_fw")) for r in x)
            o[f"{s}_any_framework"] = sum(bool(r.get(s, {}).get("any_fw")) for r in x)
        out[g] = o
    Path(sys.argv[1]).write_text(json.dumps(out, indent=1))
    for g in out:
        if g != "errors":
            o = out[g]
            print(g, o["rows"], "wide", o["wide_selected_full"], "x10", o["x10_selected_full"], "polish fw/full",
                  o["polish_true_framework"], o["polish_true_full"], "lat", o["recovered_lattice_matches"],
                  "search fw (wide/x10 any)", o["wide_any_framework"], o["x10_any_framework"])
    print("errors", out["errors"])


if __name__ == "__main__":
    main()
