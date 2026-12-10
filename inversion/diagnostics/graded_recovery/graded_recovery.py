"""Graded recovery of decoder outputs (2026-11-26): how close is the best reconstruction to the true structure, and does
an MLIP relaxation bring it onto the true structure?

Applied identically to every decoder run listed in RUNS. Per (run, row) with the decoder's best reconstruction
(cifs/row<row>_best.cif) and the true structure (ground-truth parquet of the run's cache):
  A  ladder     returned (a structure exists) -> composition (reduced formula equal) -> space group of the returned
                structure equal to the true SG (spglib, symprec 0.1) -> framework match (species ignored) -> full match.
                Matchers use the decoder's success settings (primitive_cell=True, scale=False, attempt_supercell=True).
  B  sweep      full match at increasing StructureMatcher tolerances LEVELS (level 0 = pymatgen defaults = the decoder's
                success criterion); match-rate curve, its normalised area (trapezoid over levels / (L-1)), and the
                normalised RMS displacement (StructureMatcher.get_rms_dist) at the first matching level.
  C  relax      MACE-MP-0b3 (medium) relaxation (FIRE + FrechetCellFilter, fmax 0.05 eV/A, 500 steps) of the best
                reconstruction and of the true structure, for every failure with a readable ordered structure and up to
                N_CONTROL successes per run (control); then full match (default tolerances) of relaxed reconstruction
                vs relaxed truth, and energy difference per atom of the two relaxed structures.
Tolerances and protocol were fixed before any result was looked at; strict success (level 0) remains the headline.

Stages (orb_env):
  index                    -> out/index.parquet
  sweep  --chunk i --nchunks n (CPU)   -> out/sweep_<i>.parquet
  relax  --chunk i --nchunks n (GPU)   -> out/relax_<i>.pkl   (unique structures: recon of (run,row) and truth of (set,row))
  final                    -> out/graded_rows.parquet, out/graded_summary.json
--limit k: k rows per run (tests); outputs then go to out_test/.
Data (caches, checkpoints, run outputs) are read from $XTALDIST_INV (default inversion/results/raw, which does
not hold them); XTALDIST_INV must point to the full run directory (xtaldist_inv). Code is imported from inversion/.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

INV = Path(os.environ.get("XTALDIST_INV", Path(__file__).resolve().parents[2] / "results" / "raw"))
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1] / "latent"), str(HERE.parent / "failure_modes")]

TEST_GT = INV / "data" / "alex_mp_20" / "test.parquet"
T3_GT = INV / "t3_generated" / "data" / "t3_gt.parquet"
# run name -> (glob of per-cell result dirs, ground-truth parquet, filter rows with >= 2 atoms, set name)
RUNS = {
    "eval_search": (INV / "pipeline_results_paper_k50_final_search" / "recon_strat_n50_recovered" / "N*", TEST_GT, True, "test"),
    "eval_retr": (INV / "pipeline_results_paper_k50_final_retr" / "recon_strat_n50_recovered" / "N*", TEST_GT, True, "test"),
    "heldout_search": (INV / "heldout" / "results_search" / "*", TEST_GT, True, "test"),
    "heldout_retr": (INV / "heldout" / "results_retr" / "*", TEST_GT, True, "test"),
    "heldout_wide": (INV / "heldout" / "wide" / "results_515" / "*", TEST_GT, True, "test"),
    "t3_search": (INV / "t3_generated" / "results_search" / "*", T3_GT, False, "t3"),
    "t3_retr": (INV / "t3_generated" / "results_retr" / "*", T3_GT, False, "t3"),
}
# final decoder (--lattice_fixes --cell_check_either, full reruns of 2026-11-27; xtaldist_inv/final_cc/): --runs final
FCC = INV / "final_cc"
RUNS_FINAL = {
    "eval_search": (FCC / "results_eval_search" / "*", TEST_GT, True, "test"),
    "eval_retr": (FCC / "results_eval_retr" / "*", TEST_GT, True, "test"),
    "heldout_search": (FCC / "results_heldout_search" / "*", TEST_GT, True, "test"),
    "heldout_retr": (FCC / "results_heldout_retr" / "*", TEST_GT, True, "test"),
    "t3_search": (FCC / "results_t3_search" / "*", T3_GT, False, "t3"),
    "t3_retr": (FCC / "results_t3_retr" / "*", T3_GT, False, "t3"),
}
LEVELS = [  # (ltol, stol, angle_tol); level 0 = pymatgen defaults
    (0.2, 0.3, 5), (0.25, 0.4, 7), (0.3, 0.5, 10), (0.35, 0.6, 10), (0.4, 0.8, 15), (0.5, 1.0, 20)]
N_CONTROL = 50
MACE_MODEL = str(Path.home() / ".cache" / "mace" / "macemp0b3mediummodel")


def outdir(args):
    d = HERE / (("out_test" if args.limit else "out") + ("_final" if args.runs == "final" else ""))
    if os.environ.get("GRADED_OUT"):  # 2026-12-07: separate output folder (lattice-fix rerun); default unchanged
        d = Path(os.environ["GRADED_OUT"])
    d.mkdir(exist_ok=True)
    return d


def gt_table(path, filt):
    df = pd.read_parquet(path, columns=["positions", "cell", "atomic_numbers"])
    if filt:
        df = df[df["atomic_numbers"].apply(len) >= 2].reset_index(drop=True)
    return df


def to_struct(x):
    from pymatgen.core import Structure
    return Structure(np.vstack(x["cell"]), [int(z) for z in x["atomic_numbers"]], np.vstack(x["positions"]),
                     coords_are_cartesian=True)


def stage_index(args):
    from failure_modes import category
    rows = []
    for run, (pat, gt, filt, sset) in RUNS.items():
        recs = []
        for d in sorted(glob.glob(str(pat))):
            fp = Path(d) / "records.jsonl"
            if not fp.exists():
                continue
            for line in open(fp):
                if line.strip():
                    r = json.loads(line)
                    recs.append((d, r))
        seen = {}
        for d, r in recs:  # last record per row wins
            seen[r["row"]] = (d, r)
        items = sorted(seen.items())
        if args.limit:  # tests: the first `limit` successes and the first `limit` failures
            ok = [x for x in items if category(x[1][1]) == "success"][:args.limit]
            bad = [x for x in items if category(x[1][1]) != "success"][:args.limit]
            items = sorted(ok + bad)
        for row, (d, r) in items:
            cif = Path(d) / "cifs" / f"row{row}_best.cif"
            rows.append(dict(run=run, set=sset, row=int(row), gt=str(gt), gt_filter=filt,
                             cif=str(cif) if cif.exists() else "", success=category(r) == "success",
                             category=category(r), true_sg=int(r["true_sg"]), true_n=int(r["true_n"])))
        print(f"{run}: {len(items)} rows", flush=True)
    t = pd.DataFrame(rows)
    t.to_parquet(outdir(args) / "index.parquet")
    print(t.groupby("run")[["success"]].agg(["sum", "count"]).to_string())


def read_cif(p):
    from l2_analyse import read_cif as rc
    return rc(p)


def sweep_one(rec, truth):
    from pymatgen.analysis.structure_matcher import FrameworkComparator, StructureMatcher
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
    out = dict(returned=False, readable=False, composition=False, sg_equal=False, framework=False,
               **{f"match_L{i}": False for i in range(len(LEVELS))}, first_level=-1, rms=np.nan)
    if not rec["cif"]:
        return out
    out["returned"] = True
    try:
        s = read_cif(rec["cif"])
    except Exception:
        return out
    out["readable"] = True
    out["composition"] = s.composition.reduced_formula == truth.composition.reduced_formula
    try:
        out["sg_equal"] = SpacegroupAnalyzer(s, symprec=0.1).get_space_group_number() == rec["true_sg"]
    except Exception:
        pass
    kw = dict(primitive_cell=True, scale=False, attempt_supercell=True)
    try:
        out["framework"] = bool(StructureMatcher(comparator=FrameworkComparator(), **kw).fit(truth, s))
    except Exception:
        pass
    if out["composition"]:
        for i, (lt, st, at) in enumerate(LEVELS):
            try:
                sm = StructureMatcher(ltol=lt, stol=st, angle_tol=at, **kw)
                if sm.fit(truth, s):
                    out[f"match_L{i}"] = True
                    if out["first_level"] < 0:
                        out["first_level"] = i
                        rr = sm.get_rms_dist(truth, s)
                        out["rms"] = float(rr[0]) if rr is not None else np.nan
            except Exception:
                pass
    return out


def stage_sweep(args):
    from joblib import Parallel, delayed
    t = pd.read_parquet(outdir(args) / "index.parquet")
    part = t.iloc[args.chunk::args.nchunks]
    gts = {}
    for gt, filt in part[["gt", "gt_filter"]].drop_duplicates().itertuples(index=False):
        gts[gt] = gt_table(gt, filt)
    t0 = time.time()
    res = Parallel(n_jobs=args.n_jobs, batch_size=4)(
        delayed(sweep_one)(rec, to_struct(gts[rec["gt"]].iloc[rec["row"]])) for rec in part.to_dict("records"))
    out = pd.concat([part.reset_index(drop=True), pd.DataFrame(res)], axis=1)
    out.to_parquet(outdir(args) / f"sweep_{args.chunk}.parquet")
    print(f"chunk {args.chunk}: {len(out)} rows ({time.time()-t0:.0f}s)", flush=True)


def relax_jobs(t):
    """Unique structures to relax: reconstructions of failures with a cif (+ N_CONTROL successes per run) and the
    corresponding true structures (keyed by set and row)."""
    rng = np.random.default_rng(0)
    pick = []
    for run, g in t.groupby("run"):
        f = g[~g["success"] & (g["cif"] != "")]
        s = g[g["success"] & (g["cif"] != "")]
        s = s.iloc[rng.choice(len(s), min(N_CONTROL, len(s)), replace=False)] if len(s) else s
        pick.append(pd.concat([f, s]))
    p = pd.concat(pick)
    jobs = [("recon", r["run"], r["row"], r["cif"], None, None) for r in p.to_dict("records")]
    truths = p[["set", "row", "gt", "gt_filter"]].drop_duplicates(["set", "row"])
    jobs += [("truth", s, row, None, gt, filt) for s, row, gt, filt in truths.itertuples(index=False)]
    return jobs


def stage_relax(args):
    from ase.filters import FrechetCellFilter
    from ase.optimize import FIRE
    from mace.calculators import mace_mp
    from pymatgen.io.ase import AseAtomsAdaptor
    t = pd.read_parquet(outdir(args) / "index.parquet")
    jobs = relax_jobs(t)[args.chunk::args.nchunks]
    fp = outdir(args) / f"relax_{args.chunk}.pkl"
    done = pickle.load(open(fp, "rb")) if fp.exists() else {}
    calc = mace_mp(model=MACE_MODEL, device=args.device, default_dtype="float64")
    gts = {}
    t0 = time.time()
    for n, (kind, key, row, cif, gt, filt) in enumerate(jobs):
        k = (kind, key, int(row))
        if k in done:
            continue
        rec = dict(e0=np.nan, e1=np.nan, natoms=0, steps=0, relaxed=None, error=None)
        try:
            if kind == "recon":
                s = read_cif(cif)
            else:
                if gt not in gts:
                    gts[gt] = gt_table(gt, filt)
                s = to_struct(gts[gt].iloc[int(row)])
            if not s.is_ordered:
                raise ValueError("disordered")
            a = AseAtomsAdaptor.get_atoms(s)
            a.calc = calc
            rec["e0"] = a.get_potential_energy() / len(a)
            opt = FIRE(FrechetCellFilter(a), logfile=None)
            opt.run(fmax=0.05, steps=500)
            rec.update(e1=a.get_potential_energy() / len(a), natoms=len(a), steps=opt.nsteps,
                       relaxed=AseAtomsAdaptor.get_structure(a).as_dict())
        except Exception as e:
            rec["error"] = f"{type(e).__name__}: {e}"[:200]
        done[k] = rec
        if n % 25 == 0:
            pickle.dump(done, open(fp, "wb"))
            print(f"chunk {args.chunk}: {n + 1}/{len(jobs)} ({time.time()-t0:.0f}s)", flush=True)
    pickle.dump(done, open(fp, "wb"))
    print(f"chunk {args.chunk}: done {len(done)} ({time.time()-t0:.0f}s)", flush=True)


def stage_final(args):
    from pymatgen.analysis.structure_matcher import StructureMatcher
    from pymatgen.core import Structure
    d = outdir(args)
    sw = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(str(d / "sweep_*.parquet")))], ignore_index=True)
    relax = {}
    for f in sorted(glob.glob(str(d / "relax_*.pkl"))):
        relax.update(pickle.load(open(f, "rb")))
    sm = StructureMatcher(primitive_cell=True, scale=False, attempt_supercell=True)
    rel_match, de, relaxed_done = [], [], []
    for r in sw.to_dict("records"):
        a, b = relax.get(("recon", r["run"], r["row"])), relax.get(("truth", r["set"], r["row"]))
        if a and b and a["relaxed"] and b["relaxed"]:
            sa, sb = Structure.from_dict(a["relaxed"]), Structure.from_dict(b["relaxed"])
            try:
                m = bool(sm.fit(sb, sa))
            except Exception:
                m = False
            rel_match.append(m)
            de.append(a["e1"] - b["e1"])
            relaxed_done.append(True)
        else:
            rel_match.append(False)
            de.append(np.nan)
            relaxed_done.append(False)
    sw["relaxed_done"], sw["match_after_relax"], sw["dE_relaxed"] = relaxed_done, rel_match, de
    sw.to_parquet(d / "graded_rows.parquet")
    L = len(LEVELS)
    summ = {"levels": LEVELS, "runs": {}}
    for run, g in sw.groupby("run"):
        n = len(g)
        curve = [float(g[f"match_L{i}"].mean()) for i in range(L)]
        f = g[~g["success"]]
        fr = f[f["relaxed_done"]]
        c = g[g["success"] & g["relaxed_done"]]
        summ["runs"][run] = {
            "n": n, "success": int(g["success"].sum()),
            "ladder": {k: int(g[k].sum()) for k in ("returned", "readable", "composition", "sg_equal", "framework")},
            "match_curve": curve, "curve_area": float(sum((curve[i] + curve[i + 1]) / 2 for i in range(L - 1)) / (L - 1)),
            "rms_median_matched": float(g.loc[g["first_level"] >= 0, "rms"].median()),
            "failures": {"n": int(len(f)), "framework": int(f["framework"].sum()),
                         "match_any_level": int((f["first_level"] >= 0).sum()),
                         "relaxed": int(len(fr)), "match_after_relax": int(fr["match_after_relax"].sum()),
                         "dE_relaxed_median": float(fr["dE_relaxed"].median())},
            "control_successes": {"relaxed": int(len(c)), "match_after_relax": int(c["match_after_relax"].sum())}}
    (d / "graded_summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["index", "sweep", "relax", "final"])
    ap.add_argument("--chunk", type=int, default=0)
    ap.add_argument("--nchunks", type=int, default=1)
    ap.add_argument("--n-jobs", type=int, default=32)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--runs", choices=["previous", "final"], default="previous",
                    help="final: runs of the final decoder (RUNS_FINAL), outputs in out_final/")
    args = ap.parse_args()
    if args.runs == "final":
        global RUNS
        RUNS = RUNS_FINAL
    {"index": stage_index, "sweep": stage_sweep, "relax": stage_relax, "final": stage_final}[args.stage](args)


if __name__ == "__main__":
    main()
