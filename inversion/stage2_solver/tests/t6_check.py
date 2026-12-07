"""T6 (DESIGN_solver.md §8): pipeline smoke with --stage2_solver gm.

Passes when every row of the given cells has a record, s2_starts.jsonl is written, every fitted candidate carries an
"s2" summary with timings and no error, and failure_modes.category runs on every record. Prints the per-candidate
timings (MACE, polish, compile) used to revise the B1/B2 walltimes. Exit 1 otherwise.

python t6_check.py <results_root> <rows_prefix> <cell> [<cell> ...]   (rows_prefix e.g. final_cc/rows/eval; run from xtaldist_inv)
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parent / "diagnostics" / "failure_modes"))
sys.path.insert(0, str(HERE.parents[1] / "xtaldist-dev" / "inversion" / "diagnostics" / "failure_modes"))
from failure_modes import category  # noqa: E402

root, prefix, cells = Path(sys.argv[1]), sys.argv[2], sys.argv[3:]
ok, cands, n_rows = True, [], 0
for c in cells:
    want = set(int(x) for x in np.load(f"{prefix}{c}.npy")[:2])
    recs = {json.loads(l)["row"]: json.loads(l) for l in open(root / c / "records.jsonl") if l.strip()}
    if not want <= set(recs):
        print(f"{c}: missing rows {sorted(want - set(recs))}")
        ok = False
    st = root / c / "s2_starts.jsonl"
    n_st = sum(1 for l in open(st) if l.strip()) if st.exists() else 0
    for r in recs.values():
        n_rows += 1
        print(f"{c} row {r['row']}: {category(r)}, timeout {r.get('timeout')}, wall {r.get('wall_s', 0):.0f} s, "
              f"candidates {len(r.get('recon') or [])}")
        for x in r.get("recon") or []:
            s = x.get("s2")
            if s is None:
                print(f"   rank {x['rank']}: no s2 summary")
                ok = False
                continue
            cands.append(s)
            if s.get("error"):
                print(f"   rank {x['rank']}: ERROR {s['error']}")
                ok = False
    print(f"{c}: s2_starts lines {n_st}")
    ok &= n_st > 0 or all(s.get("s2_skipped") for s in cands)
for k in ("t_starts_s", "t_mace_s", "t_polish_s", "t_compile_s"):
    v = [s.get(k) or 0 for s in cands]
    if v:
        print(f"{k}: mean {np.mean(v):.1f} s, max {np.max(v):.1f} s over {len(v)} candidates")
print(f"fallbacks: {[s.get('fallback') for s in cands if s.get('fallback')]}; n_free0: "
      f"{sum(s.get('s2_skipped') == 'n_free0' for s in cands)}; rows {n_rows}")
print("T6", "PASSED" if ok and cands else "FAILED")
sys.exit(0 if ok and cands else 1)
