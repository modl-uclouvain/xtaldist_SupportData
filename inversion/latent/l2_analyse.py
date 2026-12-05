"""L2 analysis: decoded interpolation paths (latent/run_l2.sh outputs).

Per row (pair, t), two decodes: "sel" = the pipeline's selected structure (row*_best.cif; selection uses the
chemistry residual) and "geo" = the fitted candidate with the lowest geometric residual (row*_geobest.cif).
The chemistry solver cannot place a fractional composition on one orbit except by splitting a single orbit of
the transport assignment, so at interior points of substitution paths the geometric decode carries the
structure type and lattice. The composition recovered from the composition block is reported separately
(comp_rec). Per decode: space group (spglib, symprec 0.1), volume per atom, matches.
  substitution pairs:
    - parent type kept: framework match (StructureMatcher, species ignored) with endpoint A
    - Vegard: decoded volume per atom against (1 - t) V_A + t V_B of the true endpoints (relative deviation)
    - decoded fraction of the substituted element x_B = n_B / (n_A + n_B) over the two substituted elements
  polymorph pairs:
    - valid: minimum interatomic distance >= 0.5 x sum of covalent radii
    - distinct: no StructureMatcher match with either true endpoint
    - MACE-MP-0b3 energy per atom, single point and after relaxation (FIRE, cell filter, fmax 0.05 eV/A,
      300 steps), with --mace (GPU)
Output: latent/l2/l2_analysis.csv and a summary printed per kind and t.
Run (orb_env): python l2_analyse.py --results latent/results_l2 [--mace --device cuda]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
INV = HERE.parent
MACE_MODEL = str(Path.home() / ".cache" / "mace" / "macemp0b3mediummodel")


def read_cif(p):
    """CIFs written from fractional-composition orbits can carry occupancies of 1 + 1e-8 (float round-off)."""
    from pymatgen.io.cif import CifParser
    return CifParser(p, occupancy_tolerance=1.001).parse_structures(primitive=False)[0]


def min_dist_ok(s):
    """Every neighbour pair within 3.5 A is at least 0.5 x the sum of the covalent radii."""
    from pymatgen.analysis.molecule_structure_comparator import CovalentRadius
    rc = [sum(f * CovalentRadius.radius.get(el.symbol, 1.5) for el, f in site.species.items())
          / sum(site.species.values()) for site in s]  # occupancy-weighted for disordered sites
    return all(n.nn_distance >= 0.5 * (rc[i] + rc[n.index])
               for i, nb in enumerate(s.get_all_neighbors(3.5)) for n in nb)


def mace_energy(structs, device):
    from ase.filters import FrechetCellFilter
    from ase.optimize import FIRE
    from mace.calculators import mace_mp
    from pymatgen.io.ase import AseAtomsAdaptor
    calc = mace_mp(model=MACE_MODEL, device=device, default_dtype="float64")
    out = []
    for s in structs:
        if s is None or not s.is_ordered:
            out.append((np.nan, np.nan))
            continue
        try:
            a = AseAtomsAdaptor.get_atoms(s)
            a.calc = calc
            e0 = a.get_potential_energy() / len(a)
            FIRE(FrechetCellFilter(a), logfile=None).run(fmax=0.05, steps=300)
            out.append((e0, a.get_potential_energy() / len(a)))
        except Exception:
            out.append((np.nan, np.nan))
    return out


def main():
    from pymatgen.analysis.structure_matcher import FrameworkComparator, StructureMatcher
    from pymatgen.core import Structure
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=INV / "latent" / "results_l2")
    ap.add_argument("--mace", action="store_true")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", type=Path, default=HERE / "l2" / "l2_analysis.csv")
    args = ap.parse_args()
    meta = pd.read_csv(HERE / "l2" / "l2_rows.csv")
    df = pd.read_parquet(INV / "data" / "alex_mp_20" / "test.parquet",
                         columns=["positions", "cell", "atomic_numbers"])
    df = df[df["atomic_numbers"].apply(len) >= 2].reset_index(drop=True)

    def true_struct(i):
        x = df.iloc[i]
        return Structure(np.vstack(x["cell"]), [int(z) for z in x["atomic_numbers"]], np.vstack(x["positions"]),
                         coords_are_cartesian=True)

    sm = StructureMatcher(primitive_cell=True, scale=False, attempt_supercell=True)
    fw = StructureMatcher(primitive_cell=True, scale=True, attempt_supercell=True, comparator=FrameworkComparator())
    import h5py
    sys.path[:0] = [str(INV), str(INV / "common")]
    from alexandria_dataset import load_element_embeddings
    from composition_recovery import CompositionRecovery
    from eval_pipeline import ELEMENT_LIST
    _, cdict = load_element_embeddings(None, pca_dim=None, embedding="mattervial_nmf")
    CR = CompositionRecovery(cdict, ELEMENT_LIST[:89])
    with h5py.File(HERE / "l2" / "l2_cache.h5", "r") as f:
        rvec = f["r_vector"][:].astype(float)
    cifs = {(int(p.stem.split("_")[0][3:]), p.stem.split("_")[1]): p
            for p in args.results.glob("c*/cifs/row*_*.cif")}
    rows, sel_structs, ends = [], [], {}
    for _, m in meta.iterrows():
        A, B = true_struct(m["A"]), true_struct(m["B"])
        ends[(m["kind"], m["pair"])] = (A, B)
        r = dict(row=m["row"], kind=m["kind"], pair=m["pair"], t=m["t"], label=m["label"], N=m["N"])
        comp = CR.counts(rvec[m["row"]][152:182], int(m["N"]))
        comp = {ELEMENT_LIST[j]: int(v) for j, v in enumerate(comp) if v}
        r["comp_rec"] = " ".join(f"{e}{n}" for e, n in sorted(comp.items()))
        if m["kind"] == "substitution":
            ea, eb = m["label"].split("->")
            na, nb = comp.get(ea, 0), comp.get(eb, 0)
            r["x_B_rec"] = nb / (na + nb) if na + nb else np.nan
        for d, tag in (("sel", "best"), ("geo", "geobest")):
            p = cifs.get((m["row"], tag))
            s = read_cif(p) if p is not None else None
            if d == "sel":
                sel_structs.append(s)
            r[f"{d}_decoded"] = s is not None
            if s is None:
                continue
            try:
                r[f"{d}_sg"] = SpacegroupAnalyzer(s, symprec=0.1).get_space_group_number()
            except Exception:
                r[f"{d}_sg"] = None
            r[f"{d}_formula"] = s.composition.reduced_formula
            r[f"{d}_ordered"] = s.is_ordered
            r[f"{d}_valid"] = min_dist_ok(s)
            r[f"{d}_match_A"], r[f"{d}_match_B"] = bool(sm.fit(A, s)), bool(sm.fit(B, s))
            r[f"{d}_framework_A"] = bool(fw.fit(A, s))
            vveg = (1 - m["t"]) * A.volume / len(A) + m["t"] * B.volume / len(B)
            r[f"{d}_vegard_dev"] = (s.volume / len(s)) / vveg - 1
        rows.append(r)
    out = pd.DataFrame(rows)
    if args.mace:
        pol = (out["kind"] == "polymorph").to_numpy()
        e = mace_energy([sel_structs[i] if pol[i] else None for i in range(len(out))], args.device)
        out["E_sp"], out["E_relax"] = [x[0] for x in e], [x[1] for x in e]
        keys = sorted(k for k in ends if k[0] == "polymorph")
        ee = mace_energy([s for k in keys for s in ends[k]], args.device)
        for j, k in enumerate(keys):
            msk = (out["kind"] == k[0]) & (out["pair"] == k[1])
            out.loc[msk, "E_A_relax"], out.loc[msk, "E_B_relax"] = ee[2 * j][1], ee[2 * j + 1][1]
    out.to_csv(args.out, index=False)
    num = [c for c in out.columns if c not in ("row", "pair", "N", "t", "kind", "label", "comp_rec", "sel_formula",
                                               "geo_formula", "sel_sg", "geo_sg")]
    print(out.groupby(["kind", "t"])[num].mean(numeric_only=True).round(3).T.to_string())


if __name__ == "__main__":
    main()
