"""B1-long row lists: rows of B1 (stage2_solver/results_eval_s2) whose record is a timeout, per original eval cell, so that
the decoder state of that cell (final_cc/state_eval/<cell>/state) is reused. Writes stage2_solver/rows/eval_long<cell>.npy
and stage2_solver/rows/eval_long_cells.txt. Selection uses the decoder's own outcome (timeout), not the ground truth.
Run from xtaldist_inv: python stage2_solver/slurm/make_long_rows.py
"""
import json
from pathlib import Path

import numpy as np

S2 = Path(__file__).resolve().parents[1]
cells = []
for d in sorted((S2 / "results_eval_s2").glob("_c*")):
    rows = sorted(int(json.loads(l)["row"]) for l in open(d / "records.jsonl") if l.strip() and json.loads(l).get("timeout"))
    if rows:
        np.save(S2 / "rows" / f"eval_long{d.name}.npy", np.array(rows, dtype=np.int64))
        cells.append(d.name)
(S2 / "rows" / "eval_long_cells.txt").write_text(" ".join(cells))
print(f"{len(cells)} cells, {sum(len(np.load(S2 / 'rows' / f'eval_long{c}.npy')) for c in cells)} timed-out rows")
