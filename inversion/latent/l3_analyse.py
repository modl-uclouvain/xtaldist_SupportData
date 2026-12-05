"""L3 analysis: structures decoded from vectors sampled in R_ext (latent/l3_make_cache.py, run_staged.sh).

Per sample (decoded structure = the pipeline's selection, row*_best.cif):
  decoded        a structure was returned
  res_geo/chem   residuals of the decoded structure against the sampled vector (geometric / chemical AMD blocks)
  valid          every neighbour pair within 3.5 A is at least 0.5 x the sum of covalent radii
  charge         pymatgen finds a charge-balanced oxidation-state assignment
  novel          no StructureMatcher match (pymatgen defaults, as for copies in the paper) with any Alex-MP-20
                 training structure of the same reduced formula
  match_nominal  StructureMatcher match with the nearest training structure of the sampled group
  unique         not matched to an earlier decoded structure of the set
  MACE (--mace)  MACE-MP-0b3 single point and relaxation (FIRE + Frechet cell filter, fmax 0.05 eV/A, 500 steps),
                 energy above hull of the relaxed structure against xtalmet's MP phase diagram (uncorrected GGA/
                 GGA+U, as for the generators in the paper), StructureMatcher of relaxed vs decoded. The nominal
                 nearest training structures are relaxed and scored the same way (reference).
Output: latent/l3/l3_analysis.csv and a printed summary.
Run (orb_env): python latent/l3_analyse.py --results latent/results_l3 [--mace --device cuda]
"""
from __future__ import annotations

import argparse
import gzip
import json
import pickle
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
INV = HERE.parent
sys.path[:0] = [str(HERE)]
from l2_analyse import MACE_MODEL, min_dist_ok, read_cif  # noqa: E402

PPD = INV.parent / "data" / "xtalmet_phase_diagram" / "ppd-mp_all_entries_uncorrected_250618.pkl.gz"


def to_struct(x):
    from pymatgen.core import Structure
    return Structure(np.vstack(x["cell"]), [int(z) for z in x["atomic_numbers"]], np.vstack(x["positions"]),
                     coords_are_cartesian=True)


def charge_ok(s):
    try:
        return len(s.composition.oxi_state_guesses(max_sites=-20)) > 0
    except Exception:
        return False


def relax(structs, device):
    from ase.filters import FrechetCellFilter
    from ase.optimize import FIRE
    from mace.calculators import mace_mp
    from pymatgen.io.ase import AseAtomsAdaptor
    calc = mace_mp(model=MACE_MODEL, device=device, default_dtype="float64")
    out = []
    for s in structs:
        if s is None or not s.is_ordered:
            out.append((np.nan, np.nan, None))
            continue
        try:
            a = AseAtomsAdaptor.get_atoms(s)
            a.calc = calc
            e0 = a.get_potential_energy()
            FIRE(FrechetCellFilter(a), logfile=None).run(fmax=0.05, steps=500)
            out.append((e0, a.get_potential_energy(), AseAtomsAdaptor.get_structure(a)))
        except Exception:
            out.append((np.nan, np.nan, None))
    return out


def main():
    from pymatgen.analysis.structure_matcher import StructureMatcher
    from pymatgen.core import Composition
    from pymatgen.entries.computed_entries import ComputedEntry
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=INV / "latent" / "results_l3")
    ap.add_argument("--mace", action="store_true")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--sampler", required=True)
    ap.add_argument("--only-run", action="store_true", help="tests: rows with a pipeline record only")
    ap.add_argument("--tag", default="", help="suffix of the output files (e.g. _search, _retr)")
    ap.add_argument("--nominal-parquet", type=Path, default=None,
                    help="training parquet that l3_rows.csv nearest_train indexes (rows with >= 2 sites), for "
                         "match_nominal and the ref_ relaxations; default Alex-MP-20 train. Novelty is always "
                         "against Alex-MP-20 train (v6 MP-20 stream: data/mp20/mp20_train.parquet)")
    args = ap.parse_args()
    L3 = HERE / "l3" / args.sampler
    meta = pd.read_csv(L3 / "l3_rows.csv")
    recs = {}
    for f in args.results.glob("*/records.jsonl"):
        for line in open(f):
            r = json.loads(line)
            recs[r["row"]] = r
    if args.only_run:
        meta = meta[meta["row"].isin(recs)].reset_index(drop=True)
    cifs = {int(p.stem.split("_")[0][3:]): p for p in args.results.glob("*/cifs/row*_best.cif")}
    tr = pd.read_parquet(INV / "data" / "alex_mp_20" / "train.parquet",
                         columns=["positions", "cell", "atomic_numbers"])
    tr = tr[tr["atomic_numbers"].apply(len) >= 2].reset_index(drop=True)
    if args.nominal_parquet is None:
        nom = tr
    else:
        nom = pd.read_parquet(args.nominal_parquet, columns=["positions", "cell", "atomic_numbers"])
        nom = nom[nom["atomic_numbers"].apply(len) >= 2].reset_index(drop=True)
    sm = StructureMatcher()
    dec, bad = {}, set()
    for i, p in cifs.items():  # a CIF with coinciding atoms (occupancy > 1) is a decoded but invalid structure
        try:
            dec[i] = read_cif(p)
        except Exception:
            bad.add(i)
    want = {s.composition.reduced_formula for s in dec.values()}
    from pymatgen.core.periodic_table import Element
    sym = {z: Element.from_Z(z).symbol for z in range(1, 104)}
    by_formula = defaultdict(list)
    for j, z in enumerate(tr["atomic_numbers"]):
        u, c = np.unique(z, return_counts=True)
        f = Composition({sym[int(a)]: int(b) for a, b in zip(u, c)}).reduced_formula
        if f in want:
            by_formula[f].append(j)
    rows, seen = [], []
    for _, m in meta.iterrows():
        i = int(m["row"])
        r = dict(row=i, N=m["N"], sg_group=m["sg"], d_nn=m["d_nn"], d_nn_train=m["d_nn_train"],
                 lat_residual=m["lat_residual"], decoded=i in dec or i in bad, unreadable=i in bad)
        if i in bad:
            r.update(valid=False, ordered=False, charge=False, novel=False, unique=False, match_nominal=False)
        rec = recs.get(i, {})
        r["res_geo"], r["res_chem"] = rec.get("best_recon_amd"), rec.get("best_recon_chem")
        r["timeout"], r["no_lattice"] = bool(rec.get("timeout")), bool(rec.get("lattice_not_recovered"))
        s = dec.get(i)
        if s is not None:
            r["formula"] = s.composition.reduced_formula
            r["ordered"] = s.is_ordered
            try:
                r["sg"] = SpacegroupAnalyzer(s, symprec=0.1).get_space_group_number()
            except Exception:
                r["sg"] = None
            r["valid"] = min_dist_ok(s)
            r["charge"] = charge_ok(s)
            cand = [to_struct(tr.iloc[j]) for j in by_formula.get(r["formula"], [])]
            r["n_same_formula_train"] = len(cand)
            r["novel"] = not any(sm.fit(s, c) for c in cand)
            r["match_nominal"] = bool(sm.fit(s, to_struct(nom.iloc[int(m["nearest_train"])])))
            r["unique"] = not any(t.composition.reduced_formula == r["formula"] and sm.fit(s, t) for t in seen)
            seen.append(s)
        rows.append(r)
    out = pd.DataFrame(rows)
    if args.mace:
        ppd = pickle.load(gzip.open(PPD, "rb"))

        def ehull(s, e):
            try:
                return float(ppd.get_e_above_hull(ComputedEntry(s.composition.element_composition, e),
                                                  allow_negative=True))
            except Exception:
                return np.nan
        order = out["row"].tolist()
        res = relax([dec.get(i) for i in order], args.device)
        ref = relax([to_struct(nom.iloc[int(j)]) for j in meta.set_index("row").loc[order, "nearest_train"]],
                    args.device)
        for col, rr in (("", res), ("ref_", ref)):
            out[f"{col}e_drop"] = [(a - b) / len(s) if s is not None else np.nan for a, b, s in rr]
            out[f"{col}ehull_relaxed"] = [ehull(s, b) if s is not None else np.nan for _, b, s in rr]
        out["sm_relaxed_vs_decoded"] = [bool(sm.fit(dec[i], s)) if s is not None and i in dec else np.nan
                                        for i, (_, _, s) in zip(order, res)]
    out.to_csv(L3 / f"l3_analysis{args.tag}.csv", index=False)
    d = out[out["decoded"]]
    summ = {"samples": len(out), "decoded": int(out["decoded"].sum()), "no_lattice": int(out["no_lattice"].sum()),
            "timeout": int(out["timeout"].sum())}
    for c in ("ordered", "valid", "charge", "novel", "unique", "match_nominal"):
        summ[c] = int(d[c].fillna(False).astype(bool).sum())
    summ["unreadable"] = int(d["unreadable"].sum())
    nb = lambda c: d[c].fillna(False).astype(bool)
    summ["novel_unique_valid"] = int((nb("novel") & nb("unique") & nb("valid")).sum())
    summ["res_geo_median"] = float(d["res_geo"].median())
    if args.mace:
        for c in ("ehull_relaxed", "ref_ehull_relaxed", "e_drop", "ref_e_drop"):
            summ[f"{c}_median"] = float(out[c].median())
        nv = nb("novel")
        summ["ehull_relaxed_novel_median"] = float(d.loc[nv, "ehull_relaxed"].median())
        summ["ehull_below_0.1_novel"] = int((d.loc[nv, "ehull_relaxed"] < 0.1).sum())
    (L3 / f"l3_summary{args.tag}.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))
    print(out.groupby("N")[["decoded"]].mean().round(2).T.to_string())


if __name__ == "__main__":
    main()
