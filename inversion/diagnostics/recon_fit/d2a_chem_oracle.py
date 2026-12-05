"""D2a (COMPUTE_PLAN_20261121.md, D1 follow-up): element assignment on framework-matched minima.

Rows: D1 rows where a minimum with N_CHEM-evaluated chemistry is framework-matched (species ignored) but the S2
assignment does not give a full StructureMatcher match. The minimum used is the lowest-residual
framework-matched one, per setting (wide, x10).

On that fixed point cloud every pure orbit -> element assignment consistent with the true composition is
enumerated (cap MAX_ASSIGN). Per assignment: AMD_chem residual (_compute_amd_chem_loss, as in D1) and full
match. Question: is a matching assignment the AMD_chem minimum over all assignments?
  yes -> the S2 search missed it (search-limited; fix the assignment search)
  no  -> at the distorted geometry the AMD_chem target prefers a wrong assignment (geometry refinement with
         chemistry, e.g. a smooth AMD_chem term, is needed)

Run (orb_env, CPU): python d2a_chem_oracle.py --n-jobs 32  -> d2a_chem_oracle.jsonl
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

import d1_fit as d1

MAX_ASSIGN = 20000


def assignments(sizes, counts):
    """All maps orbit -> element (pure) with per-element atom counts equal to `counts`."""
    els = list(counts)
    out = []

    def rec(i, rem, cur):
        if len(out) >= MAX_ASSIGN:
            return
        if i == len(sizes):
            if all(v == 0 for v in rem.values()):
                out.append(list(cur))
            return
        for e in els:
            if rem[e] >= sizes[i]:
                rem[e] -= sizes[i]
                cur.append(e)
                rec(i + 1, rem, cur)
                cur.pop()
                rem[e] += sizes[i]
    rec(0, dict(counts), [])
    return out


def run_row(rec, gt_dict, settings):
    import h5py
    import reconstruct_optimize as ro
    import eval_pipeline_pruned as ep
    from alexandria_dataset import load_element_embeddings
    from pymatgen.analysis.structure_matcher import StructureMatcher
    from pymatgen.core import Element, Lattice, Structure
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
    from pymatgen.symmetry.groups import SpaceGroup

    row, n = rec["row"], rec["n"]
    gt = Structure.from_dict(gt_dict)
    sm = StructureMatcher(primitive_cell=True, scale=False, attempt_supercell=True)
    st = pickle.load(open(d1.STAGES / f"N{n:02d}" / "state" / f"{row}.pkl", "rb"))
    with h5py.File(d1.CACHE, "r") as f:
        r_vec = f["r_vector"][row].astype(np.float64)
        true_sg, true_n = int(f["sg"][row]), int(f["count"][row])
        true_w = np.rint(f["wyckoff_hist"][row]).astype(np.int32)
        rec_prim = f["lattice_params"][row].astype(float)
    cands, _ = st["wyckoff"]
    ci = next(i for i, c in enumerate(cands) if c["n"] == true_n and c["sg"] == true_sg
              and np.array_equal(c["wyckoff_hist"], true_w))
    lat = st["lattice"].get(true_sg, (None, None))[0]
    if rec["reclat_used"]:
        sga = SpacegroupAnalyzer(Structure(Lattice.from_parameters(*rec_prim), ["H"], [[0, 0, 0]]), symprec=0.01)
        lat = np.array(sga.get_conventional_standard_structure().lattice.parameters, float)
    _, chem_t, _, _, _ = ep.extract_amd_targets(r_vec, k=d1.K, k_lat=d1.KLAT)
    _, element_dict = load_element_embeddings(embedding="mattervial_pca", pca_dim=15)
    orbit_specs = ep.build_orbit_specs(true_sg, cands[ci]["wyckoff_hist"], st["transport"][ci]["transport_matrix"], 89)
    # placeholder species per orbit to recover orbit membership of the sites
    tag = [dict(o, dominant=Element.from_Z(i + 1).symbol, composition=None) for i, o in enumerate(orbit_specs)]
    out = {"row": row, "n": n}
    for name in settings:
        fwm = [m for m in rec[name]["minima"] if m.get("fw_match")]
        if not fwm or any(m.get("sm_match") for m in fwm):
            continue
        m = min(fwm, key=lambda m: m["linf"])
        s = ro.build_conventional_structure(true_sg, lat, tag, m["fp"])
        orb = np.array([sp.Z - 1 for sp in s.species])
        sizes = [int((orb == i).sum()) for i in range(len(orbit_specs))]
        frac = gt.composition.fractional_composition
        counts = {str(e): int(round(frac[e] * len(s))) for e in frac}
        A = assignments(sizes, counts)
        res = []
        for a in A:
            cs = s.copy()
            for i, z in enumerate(orb):
                cs.replace(i, a[z])
            loss = ep._compute_amd_chem_loss(cs, chem_t, element_dict, k=d1.K)
            res.append((loss, bool(sm.fit(gt, cs))))
        res.sort(key=lambda x: x[0])
        match_losses = [l for l, ok in res if ok]
        out[name] = {"linf": m["linf"], "s2_chem_loss": m.get("chem_loss"), "n_assign": len(A),
                     "capped": len(A) >= MAX_ASSIGN, "sizes": sizes,
                     "min_loss": res[0][0] if res else None, "min_is_match": bool(res and res[0][1]),
                     "best_match_loss": min(match_losses) if match_losses else None,
                     "match_rank": next((i for i, (_, ok) in enumerate(res) if ok), None),
                     "any_match": bool(match_losses)}
    return out


def main():
    import pandas as pd
    from pymatgen.core import Structure
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-jobs", type=int, default=32)
    ap.add_argument("--inp", default="d1_fit.jsonl")
    ap.add_argument("--out", default="d2a_chem_oracle.jsonl")
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()
    recs = [json.loads(l) for l in open(d1.HERE / args.inp)]
    todo = [r for r in recs if "error" not in r and any(
        any(m.get("fw_match") for m in r[s]["minima"]) and not any(m.get("sm_match") for m in r[s]["minima"] if m.get("fw_match"))
        for s in d1.SETTINGS)]
    todo = todo[:args.limit] if args.limit else todo
    print(f"{len(todo)} rows", flush=True)
    df = pd.read_parquet(d1.INV / "data" / "alex_mp_20" / "test.parquet",
                         columns=["positions", "cell", "atomic_numbers"])
    df = df[df["atomic_numbers"].apply(len) >= 2].reset_index(drop=True)

    def gt_dict(row):
        x = df.iloc[row]
        return Structure(np.vstack(x["cell"]).astype(float), [int(z) for z in x["atomic_numbers"]],
                         np.vstack(x["positions"]).astype(float), coords_are_cartesian=True).as_dict()

    with ProcessPoolExecutor(args.n_jobs) as ex, open(d1.HERE / args.out, "w") as fh:
        futs = {ex.submit(run_row, r, gt_dict(r["row"]), list(d1.SETTINGS)): r["row"] for r in todo}
        for fut in as_completed(futs):
            try:
                res = fut.result()
            except Exception as exc:
                res = {"row": futs[fut], "error": repr(exc)[:300]}
            fh.write(json.dumps(res) + "\n")
            fh.flush()
            print(f"row {res['row']} done", flush=True)


if __name__ == "__main__":
    main()
