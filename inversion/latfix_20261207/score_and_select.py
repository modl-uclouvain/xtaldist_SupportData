"""Score the recomputed cells (lattice_params_eval.jsonl) against the true primitive lattice and select the rows to
rerun. The true structure is looked up by the material_id of each row in the original decoder records
(final_cc/results_eval_search; recompute_lattice.py's own truth columns used the parquet position, which does not
follow the cache row order, and are ignored). Scoring: pymatgen find_mapping, ltol 1e-2, atol 0.5 deg.
Rows to rerun ("changed"): the cached cell changes lattice, i.e. old NaN and new recovered, or old and new both
recovered but not the same lattice. Control rows: 10 rows with an unchanged lattice (seed 0), 5 successes and
5 failures of the original search run. Writes rows/rerun_rows.json, rows/lf<NNN>.npy (sorted, 3 rows per cell),
cells.txt and lattice_scored.csv.
Usage: python score_and_select.py [--set eval|heldout|t3]   (default eval; other sets write into latfix_20261207/<set>/)
"""
import argparse
import glob, json, sys
import numpy as np, pandas as pd
from pymatgen.core import Lattice, Structure
from xtaldist.lattice import primitive_lattice
sys.path.insert(0, "../xtaldist-dev/inversion/diagnostics/failure_modes")
from failure_modes import category

SETS = {  # lattice file, original search records, ground truth, output dir, cell prefix, rows
    "eval": ("latfix_20261207/lattice_params_eval.jsonl", "final_cc/results_eval_search", "data/alex_mp_20/test.parquet",
             "latfix_20261207", "lf", 950),
    "heldout": ("latfix_20261207/heldout/lattice_params.jsonl", "final_cc/results_heldout_search",
                "data/alex_mp_20/test.parquet", "latfix_20261207/heldout", "lh", 504),
    "t3": ("latfix_20261207/t3/lattice_params.jsonl", "final_cc/results_t3_search", "t3_generated/data/t3_gt.parquet",
           "latfix_20261207/t3", "lt", 450)}
ap = argparse.ArgumentParser(); ap.add_argument("--set", default="eval", choices=SETS)
LATF, RECD, GT, L, PFX, NROWS = SETS[ap.parse_args().set]
d = pd.read_json(LATF, lines=True).drop_duplicates("row").set_index("row").sort_index()
assert len(d) == NROWS, len(d)
recs = {r["row"]: r for f in glob.glob(f"{RECD}/*/records.jsonl")
        for r in map(json.loads, filter(str.strip, open(f)))}
gt = pd.read_parquet(GT).set_index("material_id")


def lat(p):
    return Lattice.from_parameters(*p).matrix


def same(a, b):
    return Lattice(a).find_mapping(Lattice(b), ltol=1e-2, atol=0.5) is not None


rows = []
for row, x in d.iterrows():
    mid = recs[row]["material_id"]; g = gt.loc[mid]
    s = Structure(Lattice(np.array([list(v) for v in g["cell"]])), np.array(g["atomic_numbers"]),
                  np.array([list(v) for v in g["positions"]]), coords_are_cartesian=True)
    prim = primitive_lattice(np.array(s.lattice.matrix), np.mod(s.frac_coords, 1), [str(e.specie) for e in s], tol=1e-4)
    abc = sorted(Lattice(prim).abc)
    o_ok, n_ok = bool(x.old_finite), bool(x.new_ok)
    rows.append({"row": row, "material_id": mid, "true_n": recs[row]["true_n"], "c_over_a": abc[2] / abc[0],
                 "old_ok": o_ok, "new_ok": n_ok, "residual": x.residual, "seconds": x.seconds,
                 "old_true": o_ok and same(lat(x.old), prim), "new_true": n_ok and same(lat(x.new), prim),
                 "old_new_same": o_ok and n_ok and same(lat(x.old), lat(x.new)),
                 "search_category": category(recs[row])})
S = pd.DataFrame(rows).set_index("row")
S["changed"] = (~S.old_ok & S.new_ok) | (S.old_ok & S.new_ok & ~S.old_new_same)
S.to_csv(f"{L}/lattice_scored.csv")
print("rows", len(S), "| old recovered", int(S.old_ok.sum()), "true", int(S.old_true.sum()),
      "| new recovered", int(S.new_ok.sum()), "true", int(S.new_true.sum()))
print("old recovered but new not:", S.index[S.old_ok & ~S.new_ok].tolist())
print(pd.crosstab(S.old_true, S.new_true, rownames=["old_true"], colnames=["new_true"]))
ch = S[S.changed]
print(f"changed {len(ch)}:"); print(ch[["material_id", "c_over_a", "old_ok", "old_true", "new_true", "search_category"]])
rng = np.random.default_rng(0)
un = S[~S.changed & S.old_ok]
ctrl = sorted(rng.choice(un.index[un.search_category == "success"], 5, replace=False).tolist()
              + rng.choice(un.index[un.search_category != "success"], 5, replace=False).tolist())
changed = sorted(int(k) for k in ch.index)
json.dump({"changed": changed, "control": [int(k) for k in ctrl]}, open(f"{L}/rows/rerun_rows.json", "w"), indent=1)
allr = sorted(changed + ctrl)
cells = []
for i in range(0, len(allr), 3):
    c = f"{PFX}{i // 3:03d}"; np.save(f"{L}/rows/{c}.npy", np.array(allr[i:i + 3], np.int64)); cells.append(c)
open(f"{L}/rows/cells.txt", "w").write(" ".join(cells) + "\n")
print("control", ctrl, "| cells", len(cells))
