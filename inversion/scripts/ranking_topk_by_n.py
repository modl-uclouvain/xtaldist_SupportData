"""Rank of the true Wyckoff assignment in the joint (N, SG, Wyckoff, transport) ranking, overall and
by atom count, from an I4.3 ranking-stage run (xtaldist_inv/eval_pipeline.py, --save_dir output).

The reconstruction stage tries the top `top_k_reconstruct` = 25 candidates, so top-25 is the
fraction of structures whose true assignment reaches reconstruction.

Usage: python scripts/ranking_topk_by_n.py <run_dir> <out.json>
  run_dir holds pipeline_eval_structures.json and pipeline_eval_summary.json.
"""
import collections
import json
import sys
from pathlib import Path

KS = (1, 3, 5, 10, 20, 25)


def main():
    run, out = Path(sys.argv[1]), Path(sys.argv[2])
    if out.exists():
        raise FileExistsError(out)
    S = json.load(open(run / "pipeline_eval_structures.json"))
    S = S if isinstance(S, list) else S["structures"]
    summ = json.load(open(run / "pipeline_eval_summary.json"))
    by = collections.defaultdict(list)
    for s in S:
        by[int(s["true_n"])].append(int(s["true_joint_rank"]))
    allr = [r for v in by.values() for r in v]
    frac = lambda L, k: sum(r <= k for r in L) / len(L)
    res = {"run": str(run), "n": len(allr),
           "overall": {f"top{k}": frac(allr, k) for k in KS},
           "by_n": {n: {"count": len(by[n]), **{f"top{k}": frac(by[n], k) for k in KS}} for n in sorted(by)},
           "summary": {k: v for k, v in summ.items() if isinstance(v, (int, float))}}
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res["overall"]))


if __name__ == "__main__":
    main()
