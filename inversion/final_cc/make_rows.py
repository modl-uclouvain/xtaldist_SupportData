"""Row lists for the full rerun of the final decoder (--lattice_fixes --cell_check_either) on every row of the three
sets (no row selection by outcome or by true structure): eval (950 final-evaluation rows), heldout (504 held-out-type
rows), t3 (450 generated crystals). Chunks of 8 rows, balanced in N (rows sorted by N, dealt round-robin).
Writes rows/<set>_cNNN.npy and rows/<set>_cells.txt."""
import glob, json
from pathlib import Path
import numpy as np, pandas as pd
INV = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
def final_rows():
    rows = {}
    for f in glob.glob(str(INV / "pipeline_results_paper_k50_final_search/recon_strat_n50_recovered/N*/records.jsonl")):
        for l in open(f):
            if l.strip():
                r = json.loads(l); rows[int(r["row"])] = int(r["true_n"])
    return rows
sets = {"eval": final_rows()}
h = pd.read_csv(INV / "eval_sets/ht/ht_rows.csv"); sets["heldout"] = dict(zip(h["row"].astype(int), h["N"].astype(int)))
t = pd.read_csv(INV / "t3_generated/data/t3_rows.csv"); sets["t3"] = dict(zip(t["row"].astype(int), t["N"].astype(int)))
for s, d in sets.items():
    order = sorted(d, key=lambda r: (d[r], r))
    nc = int(np.ceil(len(order) / 8))
    chunks = [order[i::nc] for i in range(nc)]
    names = []
    for i, c in enumerate(chunks):
        np.save(HERE / "rows" / f"{s}_c{i:03d}.npy", np.array(sorted(c), dtype=np.int64)); names.append(f"_c{i:03d}")
    (HERE / "rows" / f"{s}_cells.txt").write_text(" ".join(names))
    print(s, len(order), "rows", nc, "cells")
