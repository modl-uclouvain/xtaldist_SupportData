"""Numbers of the paper's paragraph "Structure types absent from training" (held-out structure types), from the run
outputs, into one JSON.

Inputs (xtaldist_inv/):
  test cache + retrieval index      -> number of test structures per structure-type frequency (unseen = (SG, Wyckoff
                                       histogram) absent from the training split; rare = 1..10 occurrences)
  eval_sets/ht/ht_rows.csv          -> the 252 unseen + 252 rare rows (heldout/ht_make_sets.py)
  --search / --retr                 -> decoder runs on those rows (<dir>/<cell>/records.jsonl)
  --wide                            -> broader-candidate run on the unseen rows (optional)
  final evaluation runs             -> per-N success rates, for the expectation at the same atom counts
  heldout/wide/nsg20_inclusion.json -> rank of the true (N, SG) pair in the classifier ranking (top-k x top-k grids)
  heldout/oracle/t1_fit.jsonl       -> oracle fits (deduplicated by row, last complete record kept: two jobs appended
                                       to the file on 2026-11-26)
Final decoder (2026-11-27): --search final_cc/results_heldout_search --retr final_cc/results_heldout_retr --wide ""
  --eval "final_cc/results_eval_{cfg}/*" --oracle heldout/oracle/t1_fit_final.jsonl -> results/20261127/heldout_summary.json
Success and failure categories: inversion/diagnostics/failure_modes/failure_modes.py.
Run outputs are read from $XTALDIST_INV (default inversion/results/raw); the test cache and the retrieval index are
not in the raw copy, so XTALDIST_INV must point to the full run directory (xtaldist_inv).
Usage (orb_env):
  python scripts/heldout_summary_20261126.py results/20261126/heldout_summary.json \
      [--search heldout/results_search --retr heldout/results_retr --wide heldout/wide/results_515]
"""
import argparse
import collections
import glob
import json
import os
import pickle
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
INV = Path(os.environ.get("XTALDIST_INV", HERE / "results" / "raw"))  # run outputs; default: copy in the repo
sys.path.insert(0, str(HERE / "diagnostics" / "failure_modes"))
from failure_modes import category  # noqa: E402

CACHE = INV / "common/cache/test_full_mattervial_pca_d40_k50_klat50_compmattervial_nmf_cache.h5"


def load(pattern):
    out = {}
    for f in glob.glob(str(pattern)):
        for line in open(f):
            if line.strip():
                r = json.loads(line)
                out[r["row"]] = r
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--search", default="heldout/results_search")
    ap.add_argument("--retr", default="heldout/results_retr")
    ap.add_argument("--wide", default="heldout/wide/results_515")
    ap.add_argument("--oracle", default="heldout/oracle/t1_fit.jsonl",
                    help="oracle fits; final decoder's cell rule: heldout/oracle/t1_fit_final.jsonl")
    ap.add_argument("--eval", default="pipeline_results_paper_k50_final_{cfg}/recon_strat_n50_recovered/N*",
                    help="final-evaluation runs for the expectation at the same N ({cfg} = search / retr)")
    args = ap.parse_args()
    res = {"inputs": vars(args)}

    idx = pickle.load(open(INV / "common/cache/retrieval_index_k50.pkl", "rb"))
    cnt = {k: len(v[1]) for k, v in idx.items()}
    with h5py.File(CACHE, "r") as f:
        sg, wh = f["sg"][:], np.rint(f["wyckoff_hist"][:]).astype(np.int16)
        lat = np.isfinite(f["lattice_params"][:]).all(1)
    c = np.array([cnt.get((int(a), b.tobytes()), 0) for a, b in zip(sg, wh)])
    res["test_split"] = {"n": int(len(c)), "unseen": int((c == 0).sum()), "unseen_with_lattice": int(((c == 0) & lat).sum()),
                         "rare_1_10": int(((c >= 1) & (c <= 10)).sum()),
                         "rare_with_lattice": int(((c >= 1) & (c <= 10) & lat).sum()),
                         "frac_seen_types": float((c > 0).mean())}

    rows = pd.read_csv(INV / "eval_sets/ht/ht_rows.csv").set_index("row")
    ev = {}
    for cfg in ("search", "retr"):
        M = load(INV / args.eval.format(cfg=cfg) / "records.jsonl")
        ev[cfg] = {n: float(np.mean([category(r) == "success" for r in M.values() if r["true_n"] == n]))
                   for n in range(2, 21)}
    runs = {"search": args.search, "retr": args.retr}
    if args.wide and (INV / args.wide).exists():
        runs["wide"] = args.wide
    res["decoder"] = {}
    for name, d in runs.items():
        R = load(INV / d / "*" / "records.jsonl")
        out = {}
        for g in ("unseen", "rare"):
            ks = [k for k in R if rows.loc[k, "group"] == g]
            cats = collections.Counter(category(R[k]) for k in ks)
            exp_cfg = "search" if name == "search" else "retr"
            out[g] = {"rows": len(ks), "success": cats["success"], "rate": cats["success"] / max(len(ks), 1),
                      "categories": dict(cats),
                      "expected_same_N": float(np.mean([ev[exp_cfg][int(rows.loc[k, "N"])] for k in ks])),
                      "true_pair_in_25": int(sum(bool(R[k].get("true_pair_in_25")) for k in ks)),
                      "true_wyckoff_in_candidates": int(sum(bool(R[k].get("true_wyckoff_in_candidates")) for k in ks))}
            fails = len(ks) - cats["success"]
            out[g]["failures"] = fails
            out[g]["failures_nsg_enum_rank"] = cats["nsg"] + cats["enum"] + cats["rank"]
        res["decoder"][name] = out

    inc = json.load(open(INV / "heldout/wide/nsg20_inclusion.json"))["all"]
    res["true_pair_inclusion_unseen"] = {k: float(v) for k, v in inc.items() if k.startswith("grid_")}

    recs = {}
    for line in open(INV / args.oracle):
        if line.strip():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            recs[r["row"]] = r
    orc = {}
    for g in ("unseen", "rare", "all"):
        rs = [r for r in recs.values() if g == "all" or r["group"] == g]
        n = len(rs)
        o = {"rows": n, "polish_true_params_full": sum(bool(r.get("exact", {}).get("polish_sm_match")) for r in rs),
             "polish_true_params_framework": sum(bool(r.get("exact", {}).get("polish_fw")) for r in rs)}
        for s in ("wide", "x10"):
            o[f"{s}_selected_full"] = sum(bool(r.get(s, {}).get("sel_sm")) for r in rs)
            o[f"{s}_any_full"] = sum(bool(r.get(s, {}).get("any_sm")) for r in rs)
        for k in list(o):
            if k != "rows":
                o[k + "_rate"] = o[k] / max(n, 1)
        rec_src = [r for r in rs if r.get("lattice_source") == "recovered"]
        o["recovered_cell_rows"] = len(rec_src)
        o["recovered_cell_polish_full_rate"] = (sum(bool(r.get("exact", {}).get("polish_sm_match")) for r in rec_src)
                                                / max(len(rec_src), 1))
        orc[g] = o
    res["oracle"] = orc
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("test_split", "true_pair_inclusion_unseen")}, indent=1))
    for name, v in res["decoder"].items():
        print(name, {g: (x["success"], x["rows"], round(x["rate"], 3), round(x["expected_same_N"], 3)) for g, x in v.items()})
    print("oracle", {g: {k: round(v, 3) for k, v in o.items() if k.endswith("rate")} for g, o in orc.items()})


if __name__ == "__main__":
    main()
