"""T3 oracle step 2 (CPU): oracle decomposition on the 450 generated crystals (MatterGen, DiffCSP, Chemeleon).

Copy of heldout/oracle/t1_fit.py adapted to the T3 data (t3_cache.h5, t3_gt.parquet, t3_rows.csv, state/). For each
row the TRUE discrete structure (true N, space group, Wyckoff histogram; from the cache, i.e. symmetry of the
generated structure at symprec 0.1) is given to the coordinate fit of the decoder; everything else is what the
decoder would have:
  cell     : SG 1/2: the Niggli-reduced R_ext-recovered cell ("recovered_triclinic"; any cell is admissible for
             P1/P-1; same cell as the decoder's --lattice_fixes path). Other SGs: the conventional cell of the
             recovered primitive cell when its crystal system matches the true SG ("recovered"), otherwise the
             per-SG fit to the lattice block (cached stage state "fit_cached", or recomputed "fit").
             Rows without a recovered cell (lattice_params NaN) get "none" and no fit (the decoder skips them too).
  species  : transport of the true candidate (t3o_transport.py), then the S2 chemistry assignment per geometry.
  search   : d1_fit.fit_all (polish forced, every local minimum kept) at the decoder's budget (wide) and x10.
Per row also: space group of the generated structure at symprec 0.01 and 0.1 (generated structures are often
slightly distorted; the cache SG is the symprec 0.1 one), and the sanity block of T1 ("exact").

Run (orb_env, CPU): python t3o_fit.py --n-jobs 32 [--limit 3] [--rows ...]  -> t3o_fit.jsonl (resumable per row)
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
T3 = HERE.parent
INV = HERE.parents[1]
sys.path.insert(0, str(INV / "diagnostics" / "recon_fit"))
import d1_fit as d1  # noqa: E402  (sets the decoder import paths)
from d3_basin import extract_fp  # noqa: E402

CACHE = T3 / "data" / "t3_cache.h5"
STATE = T3 / "state"
CACHE_OVERRIDE = STATE_ROOT = None
ROWS = T3 / "data" / "t3_rows.csv"
GT = T3 / "data" / "t3_gt.parquet"
TRANSPORT = HERE / "transport_true.pkl"



FINAL_CELL = False  # --final-cell (2026-11-27): cell rule of the final decoder (--lattice_fixes --cell_check_either)


def final_decoder_cell(rec_prim, sg):
    """Cell of the final decoder for space group sg: Niggli-reduced recovered cell for SG 1/2; otherwise the
    conventional cell of the recovered lattice when its crystal system matches sg at symprec 0.01, else at 0.1
    (trigonal groups: lattice type rhombohedral for R groups, hexagonal otherwise). Returns (params, source)."""
    from pymatgen.core import Lattice, Structure
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
    from pymatgen.symmetry.groups import SpaceGroup
    if not np.isfinite(rec_prim).all():
        return None, "none"
    if sg in (1, 2):
        return np.array(Lattice.from_parameters(*rec_prim).get_niggli_reduced_lattice().parameters, float), \
            "recovered_triclinic"
    sgo = SpaceGroup.from_int_number(sg)
    for tol in (0.01, 0.1):
        try:
            sga = SpacegroupAnalyzer(Structure(Lattice.from_parameters(*rec_prim), ["H"], [[0, 0, 0]]), symprec=tol)
            ok = sga.get_crystal_system() == sgo.crystal_system
            if not ok and sgo.crystal_system == "trigonal":
                ok = sga.get_lattice_type() == ("rhombohedral" if sgo.symbol.startswith("R") else "hexagonal")
            if ok:
                return np.array(sga.get_conventional_standard_structure().lattice.parameters, float), \
                    ("recovered" if tol == 0.01 else "recovered_0.1")
        except Exception:
            pass
    return None, "none"

def jsonable(v):
    if isinstance(v, (np.floating, float)):
        return float(v)
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, np.bool_):
        return bool(v)
    return v


def run_row(row, gen, gt_dict, tr):
    import h5py
    import reconstruct_optimize as ro
    import eval_pipeline_pruned as ep
    from jax_polish import jax_polish_wyckoff
    from alexandria_dataset import load_element_embeddings
    from pymatgen.analysis.structure_matcher import StructureMatcher, FrameworkComparator
    from pymatgen.core import Lattice, Structure
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
    from pymatgen.symmetry.groups import SpaceGroup

    gt = Structure.from_dict(gt_dict)
    sm = StructureMatcher(primitive_cell=True, scale=False, attempt_supercell=True)
    sm_fw = StructureMatcher(primitive_cell=True, scale=False, attempt_supercell=True,
                             comparator=FrameworkComparator())
    with h5py.File(CACHE_OVERRIDE or CACHE, "r") as f:
        r_vec = f["r_vector"][row].astype(np.float64)
        true_sg, true_n = int(f["sg"][row]), int(f["count"][row])
        true_w = np.rint(f["wyckoff_hist"][row]).astype(np.int32)
        rec_prim = f["lattice_params"][row].astype(float)
    out = {"row": int(row), "n": true_n, "sg": true_sg, "gen": gen}
    for tol in (0.01, 0.1):
        try:
            out[f"sg_symprec_{tol}"] = int(SpacegroupAnalyzer(gt, symprec=tol).get_space_group_number())
        except Exception:
            out[f"sg_symprec_{tol}"] = None
    if np.isfinite(rec_prim).all():  # basis-independent check of the R_ext-recovered primitive lattice
        rec_l = Lattice.from_parameters(*rec_prim)
        out["rec_vol_rel_err"] = float(rec_l.volume / gt.lattice.volume - 1)
        out["rec_lattice_match"] = rec_l.find_mapping(gt.lattice, ltol=0.02, atol=1.0) is not None
    if tr is None:  # no recovered cell: no transport input, the decoder does not run this row
        out["lattice_source"] = "none"
        return out
    if STATE_ROOT:  # 2026-12-09: lattice-recovery rerun layout <root>/<cell>/state/<row>.pkl
        import glob
        (st_fp,) = glob.glob(f"{STATE_ROOT}/*/state/{row}.pkl")
    else:
        st_fp = STATE / f"{gen}_N{true_n:02d}" / "state" / f"{row}.pkl"
    st = pickle.load(open(st_fp, "rb"))
    cands, _ = st["wyckoff"]
    out |= {"true_cand_in_pipeline": any(c["n"] == true_n and c["sg"] == true_sg
                                         and np.array_equal(c["wyckoff_hist"], true_w) for c in cands),
            "true_sg_in_top5": true_sg in [int(s) for s in st["nsg"][1]],
            "comp_equals_label": tr["comp_equals_label"]}
    geom_t, chem_t, lat_t, prim_vol, _ = ep.extract_amd_targets(r_vec, k=d1.K, k_lat=d1.KLAT)

    # decoder cell for the true space group
    lat, out["lattice_source"] = None, "none"
    if FINAL_CELL:
        lat, out["lattice_source"] = final_decoder_cell(rec_prim, true_sg)
    elif true_sg in (1, 2):
        lat = np.array(Lattice.from_parameters(*rec_prim).get_niggli_reduced_lattice().parameters, float)
        out["lattice_source"] = "recovered_triclinic"
    else:
        try:
            sga = SpacegroupAnalyzer(Structure(Lattice.from_parameters(*rec_prim), ["H"], [[0, 0, 0]]),
                                     symprec=0.01)
            if sga.get_crystal_system() == SpaceGroup.from_int_number(true_sg).crystal_system:
                lat = np.array(sga.get_conventional_standard_structure().lattice.parameters, float)
                out["lattice_source"] = "recovered"
        except Exception:
            pass
    if lat is None:
        if true_sg in st["lattice"]:
            lp, le = st["lattice"][true_sg]
            src = "fit_cached"
        else:
            lp, le = ep.compute_lattice_amd_error(true_sg, prim_vol * ro.get_centering_factor(true_sg), lat_t,
                                                  k_lat=d1.KLAT)
            src = "fit"
        out["lattice_fit_error"] = jsonable(le)
        if lp is not None:
            lat, out["lattice_source"] = np.asarray(lp, float), src

    tm = tr["transport_matrix"]
    orbit_specs = ep.build_orbit_specs(true_sg, true_w, tm, 89)
    _, bounds, n_free = ro.get_free_param_info(true_sg, orbit_specs)
    out["n_free"] = n_free
    _, element_dict = load_element_embeddings(embedding="mattervial_pca", pca_dim=15)
    comp = tr["comp"]

    def ev(p, L):
        try:
            s = ro.build_conventional_structure(true_sg, L, orbit_specs, list(p))
            a = ro.fast_amd_normalized(s.cart_coords, ro.lattice_params_to_cell(L), k=d1.K)
            return float(np.max(np.abs(a - geom_t[:d1.K]))), s
        except Exception:
            return None, None

    def chem_match(s):
        r = {}
        try:
            cs = ro.optimize_chemistry_exact(s, orbit_specs, chem_t, comp, element_dict, k=d1.K, transport_matrix=tm,
                                             num_elements=89, featuriser_scoring=True)
            r["chem_loss"] = ep._compute_amd_chem_loss(cs, chem_t, element_dict, k=d1.K)
            r["sm_match"] = bool(sm.fit(gt, cs))
        except Exception as exc:
            r["chem_error"] = str(exc)[:200]
        return r

    def fw(s):
        try:
            return bool(sm_fw.fit(gt, s))
        except Exception:
            return False

    # sanity: true (symmetrised) parameters
    ex = {}
    try:
        fp_true, lat_true = extract_fp(gt, true_sg, orbit_specs, ro)
        linf, s_true = ev(fp_true, lat_true)
        ex["linf_true_at_true_cell"] = linf
        if s_true is not None:  # symmetrised structure vs the generated one (distortion of the generated crystal)
            ex["true_sym_fw"] = fw(s_true)
        if lat is not None:
            ex["linf_true_at_dec_cell"] = ev(fp_true, lat)[0]
            ex["cell_rel_err"] = float(np.max(np.abs(np.asarray(lat[:3]) / np.asarray(lat_true[:3]) - 1)))
            ex["cell_ang_err"] = float(np.max(np.abs(np.asarray(lat[3:]) - np.asarray(lat_true[3:]))))
            p = fp_true if n_free == 0 else np.asarray(jax_polish_wyckoff(
                true_sg, lat, orbit_specs, geom_t, np.asarray(fp_true), bounds, k=d1.K, maxiter=250,
                wyckoff_db=ro.WYCKOFF_DB))
            linf, s = ev(p, lat)
            ex["polish_linf"] = linf
            if s is not None:
                ex["polish_fw"] = fw(s)
                ex |= {"polish_" + k: v for k, v in chem_match(s).items()}
    except Exception as exc:
        ex["error"] = f"extract: {exc}"[:300]
    out["exact"] = {k: jsonable(v) for k, v in ex.items()}
    if lat is None:
        return out

    for name, (rm, sm_, rc, sc) in d1.SETTINGS.items():
        t0 = time.time()
        mins, _ = d1.fit_all(ro, true_sg, lat, orbit_specs, geom_t, rm, sm_, rc, sc)
        t_fit = time.time() - t0
        uniq = {}
        for m in sorted(mins, key=lambda m: m["mse"]):
            uniq.setdefault((round(m["linf"], 5), round(m["mse"], 9)), m)
        mins = list(uniq.values())
        for j, m in enumerate(mins):
            m["struct"] = ro.build_conventional_structure(true_sg, lat, orbit_specs, list(m["fp"]))
            m["fw_match"] = fw(m["struct"])
            if j < d1.N_CHEM or m["fw_match"]:
                m |= chem_match(m["struct"])
        sel = mins[0] if mins else {}
        out[name] = {"t_fit_s": t_fit, "t_total_s": time.time() - t0, "n_minima": len(mins),
                     "sel_linf": sel.get("linf"), "sel_mse": sel.get("mse"),
                     "sel_fw": bool(sel.get("fw_match", False)), "sel_sm": bool(sel.get("sm_match", False)),
                     "any_fw": any(m["fw_match"] for m in mins), "any_sm": any(m.get("sm_match") for m in mins),
                     "minima": [{k: jsonable(v) for k, v in m.items() if k not in ("fp", "struct")}
                                | {"fp": list(map(float, m["fp"]))} for m in mins]}
    return out


def main():
    import pandas as pd
    from pymatgen.core import Structure
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-jobs", type=int, default=32)
    ap.add_argument("--limit", type=int, help="smallest-N rows only (test)")
    ap.add_argument("--rows", type=int, nargs="+")
    ap.add_argument("--final-cell", action="store_true", help="cell rule of the final decoder (FINAL_CELL)")
    ap.add_argument("--out", default="t3o_fit.jsonl")
    ap.add_argument("--transport", help="2026-12-09: transport pickle (default TRANSPORT)")
    ap.add_argument("--cache", help="2026-12-09: cache with the lattice-recovery rerun cells (default CACHE)")
    ap.add_argument("--state-root", help="2026-12-09: pipeline states of the rerun (<root>/<cell>/state/<row>.pkl)")
    args = ap.parse_args()
    global FINAL_CELL, CACHE_OVERRIDE, STATE_ROOT
    CACHE_OVERRIDE, STATE_ROOT = args.cache, args.state_root
    FINAL_CELL = args.final_cell
    rows = pd.read_csv(ROWS)
    tr = pickle.load(open(args.transport or TRANSPORT, "rb"))
    jobs = sorted(zip(rows["row"].astype(int), rows["gen"], rows["N"].astype(int)), key=lambda j: -j[2])
    if args.rows:
        jobs = [j for j in jobs if j[0] in args.rows]
    if args.limit:
        jobs = jobs[-args.limit:]
    fp = HERE / args.out
    done = {json.loads(l)["row"] for l in open(fp) if l.strip()} if fp.exists() else set()
    jobs = [j for j in jobs if j[0] not in done]
    print(f"{len(rows)} rows; {len(done)} done, {len(jobs)} to run", flush=True)
    df = pd.read_parquet(GT, columns=["positions", "cell", "atomic_numbers"])

    def gt_dict(r):
        x = df.iloc[r]
        return Structure(np.vstack(x["cell"]).astype(float), [int(z) for z in x["atomic_numbers"]],
                         np.vstack(x["positions"]).astype(float), coords_are_cartesian=True).as_dict()

    with ProcessPoolExecutor(args.n_jobs) as ex, open(fp, "a") as fh:
        futs = {ex.submit(run_row, r, g, gt_dict(r), tr.get(r)): (r, g, n) for r, g, n in jobs}
        for fut in as_completed(futs):
            r, g, n = futs[fut]
            try:
                res = fut.result()
            except Exception as exc:
                res = {"row": r, "gen": g, "n": n, "error": repr(exc)[:300]}
            fh.write(json.dumps(res) + "\n")
            fh.flush()
            print(f"row {r} N={n} {g} done", flush=True)


if __name__ == "__main__":
    main()
