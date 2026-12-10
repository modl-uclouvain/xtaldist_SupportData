"""l3_analyse.py restricted to the rows rerun with the revised lattice recovery (2026-12-09, flow overlay).

Same per-sample definitions as l3_analyse.py (functions imported from it). For rows not in the rerun (unchanged cell,
same decode, confirmed by the rerun controls) every column is taken from the original analysis (--reuse CSV), except:
  lat_residual   from the overlay l3_rows.csv (revised recover_lattice)
  unique         recomputed for every decoded row in row order over the merged set (a changed row can create or
                 remove a duplicate of an unchanged one)
For the changed rows everything is computed as in l3_analyse.py. With --mace only the decoded changed rows are
relaxed; the ref_ columns (relaxation of the nominal nearest training structure, which depends only on the sampled
vector) are taken from the original analysis for every row.
Run (orb_env, from the overlay root): python latent/l3_analyse_reuse.py --sampler S --results latent/results_... \
    --reuse <original l3_analysis CSV> --changed <rerun_rows.json> --tag T [--mace --device cuda] [--nominal-parquet P]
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
from l2_analyse import min_dist_ok, read_cif  # noqa: E402
from l3_analyse import PPD, charge_ok, relax, to_struct  # noqa: E402

PER_ROW = ["formula", "ordered", "sg", "valid", "charge", "n_same_formula_train", "novel", "match_nominal"]


def main():
    from pymatgen.analysis.structure_matcher import StructureMatcher
    from pymatgen.core import Composition
    from pymatgen.core.periodic_table import Element
    from pymatgen.entries.computed_entries import ComputedEntry
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, required=True)
    ap.add_argument("--sampler", required=True)
    ap.add_argument("--reuse", type=Path, required=True)
    ap.add_argument("--changed", type=Path, required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--mace", action="store_true")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--nominal-parquet", type=Path, default=None)
    args = ap.parse_args()
    L3 = HERE / "l3" / args.sampler
    meta = pd.read_csv(L3 / "l3_rows.csv")
    old = pd.read_csv(args.reuse).set_index("row")
    changed = set(json.load(open(args.changed))["changed"])
    recs = {}
    for f in args.results.glob("*/records.jsonl"):
        for line in open(f):
            r = json.loads(line)
            recs[r["row"]] = r
    cifs = {int(p.stem.split("_")[0][3:]): p for p in args.results.glob("*/cifs/row*_best.cif")}
    tr = pd.read_parquet(INV / "data" / "alex_mp_20" / "train.parquet", columns=["positions", "cell", "atomic_numbers"])
    tr = tr[tr["atomic_numbers"].apply(len) >= 2].reset_index(drop=True)
    if args.nominal_parquet is None:
        nom = tr
    else:
        nom = pd.read_parquet(args.nominal_parquet, columns=["positions", "cell", "atomic_numbers"])
        nom = nom[nom["atomic_numbers"].apply(len) >= 2].reset_index(drop=True)
    sm = StructureMatcher()
    dec, bad = {}, set()
    for i, p in cifs.items():
        try:
            dec[i] = read_cif(p)
        except Exception:
            bad.add(i)
    want = {dec[i].composition.reduced_formula for i in dec if i in changed}
    sym = {z: Element.from_Z(z).symbol for z in range(1, 104)}
    by_formula = defaultdict(list)
    for j, z in enumerate(tr["atomic_numbers"]):
        u, c = np.unique(z, return_counts=True)
        f = Composition({sym[int(a)]: int(b) for a, b in zip(u, c)}).reduced_formula
        if f in want:
            by_formula[f].append(j)
    rows, seen = [], []
    n_reused = 0
    for _, m in meta.iterrows():
        i = int(m["row"])
        r = dict(row=i, N=m["N"], sg_group=m["sg"], d_nn=m["d_nn"], d_nn_train=m["d_nn_train"],
                 lat_residual=m["lat_residual"], decoded=i in dec or i in bad, unreadable=i in bad)
        rec = recs.get(i, {})
        r["res_geo"], r["res_chem"] = rec.get("best_recon_amd"), rec.get("best_recon_chem")
        r["timeout"], r["no_lattice"] = bool(rec.get("timeout")), bool(rec.get("lattice_not_recovered"))
        if i in bad:
            r.update(valid=False, ordered=False, charge=False, novel=False, unique=False, match_nominal=False)
        s = dec.get(i)
        if i not in changed:
            o = old.loc[i]
            assert bool(o["decoded"]) == r["decoded"], f"row {i}: decoded differs from the original analysis"
            for c in PER_ROW:
                if c in o.index:
                    r[c] = o[c]
            n_reused += 1
        elif s is not None:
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
        if s is not None:
            f = s.composition.reduced_formula
            r["unique"] = not any(t.composition.reduced_formula == f and sm.fit(s, t) for t in seen)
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
        todo = [int(i) for i in out["row"] if int(i) in changed]
        res = dict(zip(todo, relax([dec.get(i) for i in todo], args.device)))
        cols = {"e_drop": [], "ehull_relaxed": [], "sm_relaxed_vs_decoded": []}
        for i in out["row"].astype(int):
            if i in res:
                a, b, s = res[i]
                cols["e_drop"].append((a - b) / len(s) if s is not None else np.nan)
                cols["ehull_relaxed"].append(ehull(s, b) if s is not None else np.nan)
                cols["sm_relaxed_vs_decoded"].append(bool(sm.fit(dec[i], s)) if s is not None and i in dec else np.nan)
            else:
                for c in cols:
                    cols[c].append(old.loc[i, c] if c in old.columns else np.nan)
        for c, v in cols.items():
            out[c] = v
        for c in ("ref_e_drop", "ref_ehull_relaxed"):
            out[c] = old.loc[out["row"].astype(int), c].to_numpy()
    out.to_csv(L3 / f"l3_analysis{args.tag}.csv", index=False)
    d = out[out["decoded"]]
    nb = lambda c: d[c].fillna(False).astype(bool)
    summ = {"samples": len(out), "decoded": int(out["decoded"].sum()), "no_lattice": int(out["no_lattice"].sum()),
            "timeout": int(out["timeout"].sum()), "rows_reused": n_reused, "rows_recomputed": len(out) - n_reused}
    for c in ("ordered", "valid", "charge", "novel", "unique", "match_nominal"):
        summ[c] = int(nb(c).sum())
    summ["unreadable"] = int(d["unreadable"].sum())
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


if __name__ == "__main__":
    main()
