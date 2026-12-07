"""T2(b): decoding of the 252 unseen-type rows with the broad candidate configuration, compared row by row with
the final decoder (heldout/results_retr, retrieval on, same rows).

Usage: python heldout/wide/analyse_wide.py RESULTS_DIR --topk 50 [--base heldout/results_retr] [--out json]
RESULTS_DIR holds <chunk>/records.jsonl (chunks unseen_NXX_cY). Failure categories: failure_modes.category()
with TOP_K set to the reconstruction depth of each run. 'true_pair_in_25' in the records means "true (N, SG)
pair in the predicted grid" (5 x 5 for the base run, TOP_N x TOP_SG for the broad run).
"""
import argparse
import glob
import json
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../../xtaldist-dev/inversion/diagnostics/failure_modes"))
import failure_modes as fm  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("results")
ap.add_argument("--topk", type=int, required=True)
ap.add_argument("--base", default="heldout/results_retr")
ap.add_argument("--base_topk", type=int, default=25)
ap.add_argument("--out", default=None)
a = ap.parse_args()


def load(pattern):
    return {r["row"]: r for f in glob.glob(pattern) for r in map(json.loads, open(f)) if r}


def cats(recs, topk):
    fm.TOP_K = topk
    return {row: fm.category(r) for row, r in recs.items()}


new = load(os.path.join(a.results, "unseen_N*", "records.jsonl"))
base = load(os.path.join(a.base, "unseen_N*", "records.jsonl"))
rows = sorted(set(new) & set(base))
cn, cb = cats(new, a.topk), cats(base, a.base_topk)
out = {"rows_done": len(new), "rows_compared": len(rows),
       "success_new": sum(cn[r] == "success" for r in rows) / max(len(rows), 1),
       "success_base": sum(cb[r] == "success" for r in rows) / max(len(rows), 1),
       "gained": sum(cn[r] == "success" and cb[r] != "success" for r in rows),
       "lost": sum(cn[r] != "success" and cb[r] == "success" for r in rows),
       "categories_new": dict(Counter(cn[r] for r in rows)),
       "categories_base": dict(Counter(cb[r] for r in rows)),
       "transitions_base_to_new": dict(Counter(f"{cb[r]}->{cn[r]}" for r in rows if cb[r] != cn[r])),
       "true_pair_in_grid_new": sum(bool(new[r].get("true_pair_in_25")) for r in rows) / max(len(rows), 1),
       "true_wyckoff_enumerated_new": sum(bool(new[r].get("true_wyckoff_in_candidates")) for r in rows)
       / max(len(rows), 1),
       "timeouts_new": sum(bool(new[r].get("timeout")) for r in rows),
       "mean_wall_s_new": sum(new[r].get("wall_s", 0) for r in rows) / max(len(rows), 1),
       "mean_wall_s_base": sum(base[r].get("wall_s", 0) for r in rows) / max(len(rows), 1)}
print(json.dumps(out, indent=1))
if a.out:
    json.dump(out, open(a.out, "w"), indent=1)
