"""Cell-check control, step 1 (2026-11-26): diagnostic only, no decoding.

Question: the decoder uses the cell recovered from R_ext for a candidate space group only when the recovered cell
passes a crystal-system check at symprec 0.01; otherwise it uses a per-SG fit to the lattice block. The space-group
labels of the whole work are assigned at symprec 0.1. How many rows would the same check at symprec 0.1 give a
correct cell (gain) or a wrong cell (cost)?

Decoder rule reproduced (eval_pipeline_pruned.recovered_conventional with --lattice_fixes): the one-point structure
on the recovered primitive cell is analysed by SpacegroupAnalyzer at `tol`; the cell is accepted for candidate SG s
when its crystal system equals that of s (trigonal: lattice type rhombohedral for R groups, hexagonal otherwise);
the accepted cell is its conventional standard cell. SG 1/2 always use the recovered (Niggli) cell and are excluded.

Inputs the rule sees: the recovered cell (cache `lattice_params`, recovered from the lattice block of R) and the
space group under test. The rule is evaluated for the TRUE space group of each row (cache `sg`, symprec 0.1), i.e. for
the candidate that must succeed. The true structure is used only for scoring:
  rec_correct          recovered primitive lattice maps onto the true primitive lattice (Lattice.find_mapping,
                       ltol 0.02, atol 1 deg)
  acc_correct_<tol>    the accepted conventional cell (primitive standard of the one-point structure) maps onto the
                       true primitive lattice at ltol 0.02 / 0.05
Sets: the 950 final-evaluation rows, the 504 held-out-type rows, the 450 generated crystals (T3), and every row of the
validation split ("val": no decoder run, no reported number uses it; the rule is fixed on this set before it is
applied to the test sets).
Decoder outcome per row: failure_modes.category of the search-configuration run (context only; "n/a" for val).
Rules summarised: 0.01 (current), 0.1, and "either" (accept at 0.01, else at 0.1; the 0.01 cell is used when both
accept).

Usage (orb_env): python cell_check.py [--limit 20] [--n-jobs 32]
  -> out/cell_check_rows.parquet, out/cell_check_summary.json   (out_test/ with --limit)
Data (caches, checkpoints, run outputs) are read from $XTALDIST_INV (default inversion/results/raw, which does
not hold them); XTALDIST_INV must point to the full run directory (xtaldist_inv). Code is imported from inversion/.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

INV = Path(os.environ.get("XTALDIST_INV", Path(__file__).resolve().parents[2] / "results" / "raw"))
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "failure_modes"))
from failure_modes import category  # noqa: E402

TOLS = (0.01, 0.1)
TEST_CACHE = INV / "common/cache/test_full_mattervial_pca_d40_k50_klat50_compmattervial_nmf_cache.h5"
SETS = {  # set -> (cache, ground-truth parquet, filter >= 2 atoms, search-run records glob)
    "eval": (TEST_CACHE, INV / "data/alex_mp_20/test.parquet", True,
             INV / "pipeline_results_paper_k50_final_search/recon_strat_n50_recovered/N*/records.jsonl"),
    "heldout": (TEST_CACHE, INV / "data/alex_mp_20/test.parquet", True, INV / "heldout/results_search/*/records.jsonl"),
    "t3": (INV / "t3_generated/data/t3_cache.h5", INV / "t3_generated/data/t3_gt.parquet", False,
           INV / "t3_generated/results_search/*/records.jsonl"),
    "val": (INV / "common/cache/val_full_mattervial_pca_d40_k50_klat50_compmattervial_nmf_cache.h5",
            INV / "data/alex_mp_20/val.parquet", True, None),
}


def load_records(pattern):
    out = {}
    for f in sorted(glob.glob(str(pattern))):
        for line in open(f):
            if line.strip():
                r = json.loads(line)
                out[int(r["row"])] = r
    return out


def check_row(args):
    set_name, row, sg, rec, cell, numbers, positions = args
    from pymatgen.core import Lattice, Structure
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
    from pymatgen.symmetry.groups import SpaceGroup
    out = {"set": set_name, "row": row, "sg": sg}
    gt = Structure(cell, numbers, positions, coords_are_cartesian=True)
    gt_prim = gt.get_primitive_structure()
    gt_lat = gt_prim.lattice
    out["gt_prim_n"] = len(gt_prim)
    out["rec_correct"] = Lattice.from_parameters(*rec).find_mapping(gt_lat, ltol=0.02, atol=1.0) is not None
    sgo = SpaceGroup.from_int_number(sg)
    for tol in TOLS:
        try:
            sga = SpacegroupAnalyzer(Structure(Lattice.from_parameters(*rec), ["H"], [[0, 0, 0]]), symprec=tol)
            system, ltype = sga.get_crystal_system(), sga.get_lattice_type()
            acc = system == sgo.crystal_system
            if not acc and sgo.crystal_system == "trigonal":
                acc = ltype == ("rhombohedral" if sgo.symbol.startswith("R") else "hexagonal")
            out[f"system_{tol}"] = system
            out[f"accepted_{tol}"] = bool(acc)
            if acc:
                prim = sga.get_primitive_standard_structure().lattice
                for lt in (0.02, 0.05):
                    out[f"acc_correct_{tol}_l{lt}"] = prim.find_mapping(gt_lat, ltol=lt, atol=1.0) is not None
        except Exception as exc:  # recorded, counted as not accepted
            out[f"system_{tol}"], out[f"accepted_{tol}"], out[f"error_{tol}"] = None, False, repr(exc)[:200]
    return out


def summarise(df):
    s = {"rows": int(len(df))}
    s["sg_1_2"] = int(df["sg"].isin([1, 2]).sum())
    s["no_recovered_cell"] = int(df["no_cell"].sum())
    d = df[~df["sg"].isin([1, 2]) & ~df["no_cell"]]
    s["evaluated"] = int(len(d))
    s["recovered_cell_correct"] = int(d["rec_correct"].sum())
    for tol in TOLS:
        a = d[f"accepted_{tol}"].astype(bool)
        s[f"accepted_{tol}"] = int(a.sum())
        for lt in (0.02, 0.05):
            c = d[f"acc_correct_{tol}_l{lt}"].fillna(False).astype(bool)
            s[f"accepted_{tol}_correct_l{lt}"] = int((a & c).sum())
            s[f"accepted_{tol}_wrong_l{lt}"] = int((a & ~c).sum())
        s[f"rejected_{tol}_but_recovered_correct"] = int((~a & d["rec_correct"]).sum())
    a1, a2 = d["accepted_0.01"].astype(bool), d["accepted_0.1"].astype(bool)
    c2 = d["acc_correct_0.1_l0.02"].fillna(False).astype(bool)
    s["newly_accepted"] = int((a2 & ~a1).sum())
    s["newly_accepted_correct_l0.02"] = int((a2 & ~a1 & c2).sum())
    s["newly_accepted_wrong_l0.02"] = int((a2 & ~a1 & ~c2).sum())
    s["newly_rejected"] = int((a1 & ~a2).sum())
    s["newly_rejected_recovered_correct"] = int((a1 & ~a2 & d["rec_correct"]).sum())
    ce = (a1 & d["acc_correct_0.01_l0.02"].fillna(False).astype(bool)) | (~a1 & a2 & c2)
    s["either_accepted"] = int((a1 | a2).sum())
    s["either_accepted_correct_l0.02"] = int(ce.sum())
    s["either_accepted_wrong_l0.02"] = int(((a1 | a2) & ~ce).sum())
    s["either_rejected_but_recovered_correct"] = int((~(a1 | a2) & d["rec_correct"]).sum())
    s["either_added_vs_0.01"] = int((a2 & ~a1).sum())
    s["either_added_correct_l0.02"] = int((a2 & ~a1 & c2).sum())
    s["either_added_wrong_l0.02"] = int((a2 & ~a1 & ~c2).sum())
    s["prim_n_mismatch"] = int((d["gt_prim_n"] != d["n"]).sum())
    s["decoder_category_of_newly_accepted"] = d[a2 & ~a1]["category"].value_counts().to_dict()
    s["decoder_category_of_newly_rejected"] = d[a1 & ~a2]["category"].value_counts().to_dict()
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int)
    ap.add_argument("--n-jobs", type=int, default=32)
    ap.add_argument("--sets", nargs="+", default=list(SETS))
    args = ap.parse_args()
    jobs, meta = [], []
    for set_name in args.sets:
        cache, gt_path, filt, recs_glob = SETS[set_name]
        with h5py.File(cache, "r") as f:
            sgs, lps, cnt = f["sg"][:], f["lattice_params"][:], f["count"][:]
        recs = load_records(recs_glob) if recs_glob else {r: None for r in range(len(sgs))}
        rows = sorted(recs)[: args.limit] if args.limit else sorted(recs)
        gt = pd.read_parquet(gt_path, columns=["positions", "cell", "atomic_numbers"])
        if filt:
            gt = gt[gt["atomic_numbers"].apply(len) >= 2].reset_index(drop=True)
        assert len(gt) == len(sgs), (set_name, len(gt), len(sgs))
        for r in rows:
            if recs[r] is not None:
                assert int(recs[r]["true_sg"]) == int(sgs[r]), (set_name, r)
            m = {"set": set_name, "row": r, "sg": int(sgs[r]), "n": int(cnt[r]),
                 "category": category(recs[r]) if recs[r] is not None else "n/a",
                 "no_cell": not np.isfinite(lps[r]).all()}
            meta.append(m)
            if not m["no_cell"] and m["sg"] not in (1, 2):
                x = gt.iloc[r]
                jobs.append((set_name, r, m["sg"], lps[r].astype(float), np.vstack(x["cell"]).astype(float),
                             [int(z) for z in x["atomic_numbers"]], np.vstack(x["positions"]).astype(float)))
        print(f"{set_name}: {len(rows)} rows", flush=True)
    with ProcessPoolExecutor(args.n_jobs) as ex:
        res = list(ex.map(check_row, jobs, chunksize=8))
    df = pd.DataFrame(meta).merge(pd.DataFrame(res).drop(columns="sg"), on=["set", "row"], how="left")
    out = HERE / ("out_test" if args.limit else "out")
    out.mkdir(exist_ok=True)
    df.to_parquet(out / f"cell_check_rows{'' if args.sets == list(SETS) else '_' + '_'.join(args.sets)}.parquet")
    summ = {"inputs": {k: [str(p) for p in v[:2]] + [str(v[3])] for k, v in SETS.items() if k in args.sets},
            "tolerances": TOLS, "sets": {s: summarise(df[df["set"] == s]) for s in args.sets}}
    tag = "" if args.sets == list(SETS) else "_" + "_".join(args.sets)
    (out / f"cell_check_summary{tag}.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ["sets"], indent=1))


if __name__ == "__main__":
    main()
