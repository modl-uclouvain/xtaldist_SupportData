"""X3a (COMPUTE_PLAN_20261121.md, 2026-11-23, approved): reconstruction success against the number of
free Wyckoff coordinates of the true structure (pyxtal, symprec 0.01), all rows of a run.
Tests whether the free-coordinate count, not N, explains the success dips (e.g. N = 12).

Run (orb_env):  python x3a_free_params.py <run_dir> <parquet> <out.json>
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from pymatgen.core import Structure
from pyxtal import pyxtal
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "failure_modes"))
from failure_modes import category  # noqa: E402


def free_coords(s):
    c = pyxtal()
    c.from_seed(s, tol=0.01)
    return int(sum(site.wp.get_dof() for site in c.atom_sites)), len(c.atom_sites), int(c.group.number)


def main(run_dir, parquet, out):
    gt_df = pd.read_parquet(parquet, columns=["positions", "cell", "atomic_numbers"])
    gt_df = gt_df[gt_df["atomic_numbers"].apply(len) >= 2].reset_index(drop=True)
    rows = []
    for f in sorted(Path(run_dir).glob("N*/records.jsonl")):
        for line in open(f):
            if not line.strip():
                continue
            r = json.loads(line)
            g = gt_df.iloc[r["row"]]
            s = Structure(np.vstack(g["cell"]), [int(z) for z in g["atomic_numbers"]],
                          np.vstack(g["positions"]), coords_are_cartesian=True)
            try:
                dof, n_orb, sg = free_coords(s)
            except Exception as e:  # noqa: BLE001
                dof, n_orb, sg = None, None, None
                print("pyxtal failed", r["row"], e, flush=True)
            rows.append({"row": r["row"], "n": r["true_n"], "sg_record": r["true_sg"], "sg_pyxtal": sg,
                         "free_coords": dof, "n_orbits": n_orb, "category": category(r),
                         "success": category(r) == "success"})
    ok = [x for x in rows if x["free_coords"] is not None]
    dof = np.array([x["free_coords"] for x in ok])
    n = np.array([x["n"] for x in ok])
    succ = np.array([x["success"] for x in ok], float)
    bins = [(0, 0), (1, 1), (2, 2), (3, 4), (5, 7), (8, 11), (12, 99)]
    by_dof = {f"{a}-{b}": {"count": int(((dof >= a) & (dof <= b)).sum()),
                           "success": float(succ[(dof >= a) & (dof <= b)].mean())
                           if ((dof >= a) & (dof <= b)).any() else None} for a, b in bins}
    by_n = {int(v): {"count": int((n == v).sum()), "success": float(succ[n == v].mean()),
                     "median_free_coords": float(np.median(dof[n == v])),
                     "mean_free_coords": float(dof[n == v].mean())} for v in np.unique(n)}
    # success by N within free-coordinate strata (does N matter at fixed dof?)
    strata = {f"{a}-{b}": {int(v): [int(((n == v) & (dof >= a) & (dof <= b)).sum()),
                                    float(succ[(n == v) & (dof >= a) & (dof <= b)].mean())
                                    if ((n == v) & (dof >= a) & (dof <= b)).any() else None]
                           for v in np.unique(n)} for a, b in [(0, 2), (3, 7), (8, 99)]}
    res = {"run_dir": str(run_dir), "n_rows": len(rows), "n_pyxtal_ok": len(ok),
           "sg_agree": float(np.mean([x["sg_pyxtal"] == x["sg_record"] for x in ok])),
           "spearman_success_vs_free_coords": float(spearmanr(dof, succ)[0]),
           "spearman_success_vs_n": float(spearmanr(n, succ)[0]),
           "spearman_free_coords_vs_n": float(spearmanr(dof, n)[0]),
           "by_free_coords": by_dof, "by_n": by_n, "by_n_within_free_coords": strata, "rows": rows}
    Path(out).write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "rows"}, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])
