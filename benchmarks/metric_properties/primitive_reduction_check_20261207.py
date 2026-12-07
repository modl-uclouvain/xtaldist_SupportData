"""Validation of the 2026-12-07 reduce_to_primitive fix (translation deduplication and identity count, as in
primitive_lattice; reports/v6/DEVIN_primitive_reduction_impact_20261206.md, user decision of 2026-12-06).

For each structure, the primitive cell is computed by
  old   reduce_to_primitive before the fix (lattice.py of git commit --old-rev),
  new   reduce_to_primitive after the fix (the installed xtaldist),
  pmg   pymatgen Structure.get_primitive_structure(tolerance=0.01),
and compared by atom count and volume (relative 1e-4). A ValueError (volume guard) counts as "raised".
Sets: 1000 Alexandria-MP-20 test structures (seed 0) as given; 200 of them as 2x1x1 and 2x2x2 supercells; the same
200 with Gaussian noise of 1e-5 Angstrom per coordinate (below tol = 1e-4); MP-20 mp-504723 (the structure for which
the volume guard was added on 2026-12-04).

Usage: python primitive_reduction_check_20261207.py --alex <alex_mp_20 test.parquet> --mp20-val <mp20_val.parquet>
         --out results/primitive_reduction_check_20261207.json [--n-jobs 32] [--limit N]
"""
import argparse
import importlib.util
import json
import subprocess
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from pymatgen.core import Lattice, Structure

from xtaldist.lattice import reduce_to_primitive as new_rtp

REPO = Path(__file__).resolve().parents[2]


def load_old(rev):
    src = subprocess.run(["git", "-C", str(REPO), "show", f"{rev}:src/xtaldist/lattice.py"], check=True,
                         capture_output=True, text=True).stdout
    f = tempfile.NamedTemporaryFile("w", suffix=".py", delete=False); f.write(src); f.close()
    sp = importlib.util.spec_from_file_location("lattice_old", f.name)
    m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m)
    return m.reduce_to_primitive


def to_struct(x):
    return Structure(Lattice(np.array([list(v) for v in x["cell"]])), np.array(x["atomic_numbers"]),
                     np.array([list(v) for v in x["positions"]]), coords_are_cartesian=True)


def one(label, s, old_rtp):
    out = {"id": label}
    cell, frac, sp = np.array(s.lattice.matrix), np.mod(s.frac_coords, 1), [str(e.specie) for e in s]
    for tag, f in (("old", old_rtp), ("new", new_rtp)):
        try:
            pf, pc, _, _ = f(cell, frac, sp, tol=1e-4)
            out[tag] = {"n": len(pf), "vol": float(abs(np.linalg.det(pc)))}
        except ValueError:
            out[tag] = "raised"
        except Exception as e:  # noqa: BLE001 - recorded, not hidden
            out[tag] = f"error:{type(e).__name__}"
    p = s.get_primitive_structure(tolerance=0.01)
    out["pmg"] = {"n": len(p), "vol": float(p.volume)}
    for tag in ("old", "new"):
        r = out[tag]
        out[tag + "_vs_pmg"] = (r if isinstance(r, str) else
                                "agree" if r["n"] == out["pmg"]["n"] and abs(r["vol"] / out["pmg"]["vol"] - 1) < 1e-4
                                else "differ")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--alex", required=True)
    ap.add_argument("--mp20-val", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--old-rev", default="49018a4")
    ap.add_argument("--n-jobs", type=int, default=1)
    ap.add_argument("--limit", type=int, default=1000)
    a = ap.parse_args()
    if Path(a.out).exists():
        raise FileExistsError(a.out)
    old_rtp = load_old(a.old_rev)
    alex = pd.read_parquet(a.alex).sample(n=a.limit, random_state=0)
    S = [(str(x["material_id"]), to_struct(x)) for _, x in alex.iterrows()]
    rng = np.random.default_rng(0)
    sets = {"exact": S}
    sub = S[:max(1, a.limit // 5)]
    for sc in ((2, 1, 1), (2, 2, 2)):
        sets["super_%d%d%d" % sc] = [(i, s.make_supercell(sc, in_place=False)) for i, s in sub]
    noisy = []
    for i, s in sub:
        noisy.append((i, Structure(s.lattice, s.species, s.cart_coords + rng.normal(0, 1e-5, (len(s), 3)),
                                   coords_are_cartesian=True)))
    sets["noise_1e-5A"] = noisy
    mp = pd.read_parquet(a.mp20_val).set_index("material_id")
    sets["mp-504723"] = [("mp-504723", to_struct(mp.loc["mp-504723"]))]
    res = {"inputs": vars(a), "sets": {}}
    for name, items in sets.items():
        rows = Parallel(n_jobs=a.n_jobs)(delayed(one)(i, s, old_rtp) for i, s in items)
        res["sets"][name] = {"n": len(rows), "old_vs_pmg": dict(Counter(r["old_vs_pmg"] for r in rows)),
                             "new_vs_pmg": dict(Counter(r["new_vs_pmg"] for r in rows)),
                             "disagreements": [r for r in rows if r["new_vs_pmg"] != "agree" or r["old_vs_pmg"] != "agree"]}
        print(name, res["sets"][name]["n"], "old", res["sets"][name]["old_vs_pmg"], "new", res["sets"][name]["new_vs_pmg"],
              flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
