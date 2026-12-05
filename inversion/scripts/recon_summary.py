"""Summary of an I4.4 reconstruction run (xtaldist_inv/eval_pipeline_pruned.py records.jsonl per N).

success = StructureMatcher match (primitive_cell=True, scale=False, attempt_supercell=True) of the
best reconstruction with the target; rows whose lattice was not recovered and rows that hit the
per-structure time limit count as failures. Optional overlap flags (test rows with a
StructureMatcher duplicate in train, I-k) give the success rate without those rows.

Usage: python scripts/recon_summary.py <run_dir> <out.json> [overlap_flags.npy]
  run_dir/N02 .. N20/records.jsonl, or run_dir/<cell>/records.jsonl (grouped by true_n)
"""
import json
import sys
from pathlib import Path

import numpy as np


def main():
    run, out = Path(sys.argv[1]), Path(sys.argv[2])
    if out.exists():
        raise FileExistsError(out)
    flags = np.load(sys.argv[3]) if len(sys.argv) > 3 else None
    rows, by_n = [], {}
    groups = {int(d.name[1:]): [json.loads(l) for l in open(d / "records.jsonl")] for d in sorted(run.glob("N[0-9][0-9]"))}
    if not groups:  # run_dir/<cell>/records.jsonl with rows of mixed N (e.g. final_cc/): group by true_n
        for f in sorted(run.glob("*/records.jsonl")):
            for l in open(f):
                r = json.loads(l)
                groups.setdefault(int(r["true_n"]), []).append(r)
    for n, R in sorted(groups.items()):
        recs = [{"row": r["row"], "n": n,
                 "success": bool((r.get("best_match") or {}).get("sm_match")) and not r.get("timeout")
                 and not r.get("lattice_not_recovered"),
                 "timeout": bool(r.get("timeout")), "no_lattice": bool(r.get("lattice_not_recovered"))} for r in R]
        rows += recs
        by_n[n] = {"count": len(recs), **{k: float(np.mean([x[k] for x in recs]))
                                                       for k in ("success", "timeout", "no_lattice")}}
    res = {"run": str(run), "n": len(rows),
           "overall": {k: float(np.mean([x[k] for x in rows])) for k in ("success", "timeout", "no_lattice")},
           "by_n": by_n}
    if flags is not None:
        nd = [x for x in rows if not flags[x["row"]]]
        res["overall_without_train_duplicates"] = {"n": len(nd), "success": float(np.mean([x["success"] for x in nd]))}
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res["overall"]))


if __name__ == "__main__":
    main()
