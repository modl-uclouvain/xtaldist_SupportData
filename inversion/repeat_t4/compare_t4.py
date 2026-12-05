"""T4: compare the repeated recon run (repeat_t4/results) row by row with the original final retrieval run
(pipeline_results_paper_k50_final_retr/recon_strat_n50_recovered).

Per row: outcome category (failure_modes.category), success, selected candidate rank (best_rank), geometric
residual (best_recon_amd), chemistry residual (best_recon_chem), timeout flag, wall time.
Usage: python compare_t4.py [REPEAT_ROOT [ORIGINAL_ROOT]]   -> prints a summary and writes REPEAT_ROOT/compare.csv
Final decoder: python compare_t4.py results_final ../final_cc/results_eval_retr
The default ORIGINAL_ROOT is read from $XTALDIST_INV (default inversion/results/raw)."""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "diagnostics/failure_modes"))
from failure_modes import category  # noqa: E402

INV = Path(os.environ.get("XTALDIST_INV", HERE.parent / "results" / "raw"))  # run outputs
ORIG = INV / "pipeline_results_paper_k50_final_retr/recon_strat_n50_recovered"
REP = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "results"
if len(sys.argv) > 2:  # final decoder (2026-11-27): python compare_t4.py results_final ../final_cc/results_eval_retr
    ORIG = Path(sys.argv[2])


def load(fp):
    return {r.get("idx", r.get("row")): r for r in map(json.loads, open(fp))} if fp.exists() else {}


def fields(r):
    return {"cat": category(r), "success": category(r) == "success", "rank": r.get("best_rank"),
            "geo": r.get("best_recon_amd"), "chem": r.get("best_recon_chem"), "timeout": bool(r.get("timeout")),
            "t": r.get("wall_s") or r.get("time_total_s")}


rows = []
if not list(REP.glob("N[0-9][0-9]")):  # cell layout (<cell>/records.jsonl, rows of mixed N): match by row
    o, p = {}, {}
    for fp in ORIG.glob("*/records.jsonl"):
        o.update(load(fp))
    for fp in REP.glob("*/records.jsonl"):
        p.update(load(fp))
    for idx, r in p.items():
        a, b = fields(o[idx]), fields(r)
        rows.append({"N": int(r["true_n"]), "row": idx, **{f"{k}_orig": v for k, v in a.items()},
                     **{f"{k}_rep": v for k, v in b.items()}})
for d in sorted(REP.glob("N[0-9][0-9]")):
    o, p = load(ORIG / d.name / "records.jsonl"), load(d / "records.jsonl")
    for idx, r in p.items():
        a, b = fields(o[idx]), fields(r)
        rows.append({"N": int(d.name[1:]), "row": idx, **{f"{k}_orig": v for k, v in a.items()},
                     **{f"{k}_rep": v for k, v in b.items()}})
df = pd.DataFrame(rows)
if df.empty:
    sys.exit("no repeated rows yet")


def close(x, y, rtol=1e-3, atol=1e-8):
    if x is None or y is None:
        return x is None and y is None
    return bool(np.isclose(x, y, rtol=rtol, atol=atol))


df["same_cat"] = df.cat_orig == df.cat_rep
df["same_rank"] = [a == b for a, b in zip(df.rank_orig, df.rank_rep)]
df["same_geo"] = [close(a, b) for a, b in zip(df.geo_orig, df.geo_rep)]
df["same_chem"] = [close(a, b, atol=1e-10) for a, b in zip(df.chem_orig, df.chem_rep)]
df["identical"] = df.same_cat & df.same_rank & df.same_geo & df.same_chem
df["any_timeout"] = df.timeout_orig | df.timeout_rep
# a row "near the limit": either run took > 80 % of the 900 s budget
df["near_limit"] = df.any_timeout | (df.t_orig.fillna(0) > 720) | (df.t_rep.fillna(0) > 720)
df.to_csv(REP / "compare.csv", index=False)
n = len(df)
print(f"rows compared {n}; success orig {df.success_orig.sum()} / repeat {df.success_rep.sum()}")
print(f"same outcome category {df.same_cat.sum()}/{n}, same selected rank {df.same_rank.sum()}/{n}, "
      f"same geometric residual (rtol 1e-3) {df.same_geo.sum()}/{n}, same chemistry residual {df.same_chem.sum()}/{n}")
print(f"identical on all four {df.identical.sum()}/{n}; success flips {(df.success_orig != df.success_rep).sum()}")
diff = df[~df.identical]
print(f"differing rows {len(diff)}, of which timeout in either run {diff.any_timeout.sum()}, "
      f"near the time limit (> 720 s or timeout) {diff.near_limit.sum()}")
if len(diff):
    print(diff[["N", "row", "cat_orig", "cat_rep", "rank_orig", "rank_rep", "geo_orig", "geo_rep",
                "t_orig", "t_rep", "timeout_orig", "timeout_rep"]].to_string(index=False))
