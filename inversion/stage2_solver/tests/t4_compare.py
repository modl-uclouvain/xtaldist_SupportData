"""T4 (DESIGN_solver.md §8): O-A1 of oracle_ours.py reproduces heldout/oracle/t1_fit_final.jsonl (default matcher).

Compares sel_sm, any_sm, sel_fw, sel_linf (wide and x10) and exact.polish_sm_match row by row. Exit 1 on a difference.
`--pick K` prints K rows of t1_fit_final.jsonl (unseen group) spread over N whose x10 fit took under 300 s (row list of
the debug job).

python t4_compare.py <ours.jsonl> [t1_fit_final.jsonl] | python t4_compare.py --pick 8 [t1_fit_final.jsonl]
"""
import json
import sys
from pathlib import Path

T1 = Path(__file__).resolve().parents[2] / "heldout" / "oracle" / "t1_fit_final.jsonl"


def load(p):
    return {json.loads(l)["row"]: json.loads(l) for l in open(p) if l.strip()}


if sys.argv[1] == "--pick":
    t1 = load(sys.argv[3] if len(sys.argv) > 3 else T1)
    c = sorted((r for r in t1.values() if r.get("group") == "unseen" and r.get("x10", {}).get("t_total_s", 1e9) < 300),
               key=lambda r: (r["n"], r["row"]))
    k = int(sys.argv[2])
    print(" ".join(str(c[int(i * (len(c) - 1) / (k - 1))]["row"]) for i in range(k)))
    sys.exit(0)
ours, t1 = load(sys.argv[1]), load(sys.argv[2] if len(sys.argv) > 2 else T1)
bad = 0
for row, r in sorted(ours.items()):
    a = t1[row]
    d = [f"{s}.{k}" for s in ("wide", "x10") for k in ("sel_sm", "any_sm", "sel_fw", "sel_linf")
         if r.get(s, {}).get(k) != a.get(s, {}).get(k)]
    if r.get("exact", {}).get("polish_sm_match") != a.get("exact", {}).get("polish_sm_match"):
        d.append("exact.polish_sm_match")
    bad += bool(d)
    print(f"row {row} N={r.get('N')}: {'identical' if not d else 'DIFFERENT ' + ', '.join(d)}")
print(f"T4: {len(ours) - bad}/{len(ours)} rows identical")
sys.exit(1 if bad or not ours else 0)
