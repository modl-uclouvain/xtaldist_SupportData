"""Generated and sampled crystals against LeMat-Bulk and under UMA (2026-11-28).

Candidates: decoded structures of the latent sets (retrieval configuration, l3_analysis_final_retr.csv) that are
new (vs Alex-MP-20 training), unique, valid and ordered, read from results_<set>_final_retr/*/cifs/row*_best.cif.

Stages (outputs in latent/l3/uma_lemat/):
  collect  candidates.pkl (set, row, reduced formula, chemical system, MACE e_above_hull, structure)
  novelty  StructureMatcher (pymatgen defaults, as for "new" in the paper) of each candidate against every
           LeMat-BulkUnique (PBE) entry with the same reduced formula -> novelty.csv
  control  coverage of LeMat: the same matching for 300 random Alex-MP-20 training structures (seed 0), each of
           which must be in LeMat if LeMat were complete -> control.json (fraction found)
  refs     reference phases for the UMA hull: for each candidate chemical system, all LeMat entries
           (cross_compatibility = True) whose elements are a subset of it; a PBE phase diagram from the LeMat
           energies per chemical system; entries within 0.05 eV/atom of that hull are kept (a margin, so that
           phases stable under UMA but slightly above the PBE hull are included) -> refs.pkl
  relax    UMA (uma-m-1.1, task omat) relaxation of candidates and reference phases, FIRE + FrechetCellFilter,
           fmax 0.05 eV/A, <= 500 steps (the MACE protocol of l3_analyse.py); one output file per chunk
           (--chunk i of --n-chunks), resumable -> relax/chunk_XXX.pkl. GPU, uma_env.
  hull     UMA energy above the hull of the UMA-relaxed reference phases of the candidate's chemical system
           -> uma_hull.csv, summary.json
Run: CPU stages with xtaldist_env, relax with vibroml_runs/04_envs_and_archives/uma_env.
  python latent/uma_lemat.py collect --sets flow_t0.4 local660 gauss660
  python latent/uma_lemat.py novelty --n-jobs 32
  python latent/uma_lemat.py refs
  python latent/uma_lemat.py relax --chunk 0 --n-chunks 8
  python latent/uma_lemat.py hull
"""
from __future__ import annotations

import argparse
import glob
import itertools
import json
import pickle
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
L3 = HERE / "l3"
OUT = L3 / "uma_lemat"
LEMAT = Path("/path/to/xtaldist_workspace/ProtoCSP_priv/lemat_parquet_files/unique_pbe")
UMA_CKPT = Path("/path/to/xtaldist_workspace/vibroml_runs/01_codebase/VibroML/fairchem_models/uma-m-1p1.pt")
REF_MARGIN = 0.05  # eV/atom above the LeMat PBE hull
POOLS = {"flow_t0.4+flow_t0.4_s1": ["flow_t0.4", "flow_t0.4_s1"]}  # two sampling seeds of the generator


def save_df(df, path):
    """Plain pickle of records: readable in environments without pyarrow (uma_env)."""
    pickle.dump(df.to_dict("records"), open(path, "wb"))


def load_df(path):
    return pd.DataFrame(pickle.load(open(path, "rb")))


def read_cif(p):
    from pymatgen.io.cif import CifParser
    return CifParser(p, occupancy_tolerance=1.001).parse_structures(primitive=False)[0]


def optimade_formula(comp):
    """Reduced formula in the OPTIMADE convention of LeMat (elements alphabetical, count 1 omitted)."""
    red = comp.reduced_composition.get_el_amt_dict()
    return "".join(f"{el}{'' if int(round(n)) == 1 else int(round(n))}" for el, n in sorted(red.items()))


def lemat_structure(r):
    from pymatgen.core import Lattice, Structure
    # LeMat stores the 3x3 lattice and the positions as arrays of row arrays (object dtype)
    return Structure(Lattice(np.vstack(r["lattice_vectors"]).astype(float)), list(r["species_at_sites"]),
                     np.vstack(r["cartesian_site_positions"]).astype(float), coords_are_cartesian=True)


def collect(args):
    rows = []
    for s in args.sets:
        a = pd.read_csv(L3 / s / "l3_analysis_final_retr.csv")
        b = lambda c: a[c].fillna(False).astype(bool)
        sel = a[b("decoded") & b("novel") & b("unique") & b("valid") & b("ordered")]
        cifs = {int(Path(p).stem.split("_")[0][3:]): p
                for p in glob.glob(str(HERE / f"results_{s}_final_retr" / "*" / "cifs" / "row*_best.cif"))}
        for _, r in sel.iterrows():
            st = read_cif(cifs[int(r["row"])])
            rows.append({"set": s, "row": int(r["row"]), "N": int(r["N"]), "formula": optimade_formula(st.composition),
                         "chemsys": "-".join(sorted(el.symbol for el in st.composition.elements)),
                         "mace_ehull": float(r["ehull_relaxed"]), "structure": st.as_dict()})
        print(s, len(sel), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    save_df(pd.DataFrame(rows), OUT / "candidates.pkl")


def _match_one(cand, refs):
    from pymatgen.analysis.structure_matcher import StructureMatcher
    from pymatgen.core import Structure
    sm, s = StructureMatcher(), Structure.from_dict(cand)
    for rid, r in refs:
        try:
            if sm.fit(s, lemat_structure(r)):
                return rid
        except Exception:
            continue
    return ""


def novelty(args):
    import pyarrow.dataset as ds
    import pyarrow.compute as pc
    from joblib import Parallel, delayed
    c = load_df(OUT / "candidates.pkl")
    t = ds.dataset(LEMAT, format="parquet").to_table(
        columns=["immutable_id", "chemical_formula_reduced", "lattice_vectors", "species_at_sites",
                 "cartesian_site_positions"],
        filter=pc.field("chemical_formula_reduced").isin(sorted(set(c["formula"])))).to_pandas()
    groups = {f: list(zip(g["immutable_id"], g.to_dict("records"))) for f, g in t.groupby("chemical_formula_reduced")}
    print(f"LeMat entries with a candidate formula: {len(t)}", flush=True)
    res = Parallel(n_jobs=args.n_jobs, batch_size=1)(delayed(_match_one)(r["structure"], groups.get(r["formula"], []))
                                                     for _, r in c.iterrows())
    out = c.drop(columns="structure").copy()
    out["n_lemat_same_formula"] = [len(groups.get(f, [])) for f in c["formula"]]
    out["lemat_match_id"] = res
    out.to_csv(OUT / "novelty.csv", index=False)
    print(out.groupby("set").agg(n=("row", "size"), in_lemat=("lemat_match_id", lambda x: int((x != "").sum()))))


def control(args):
    import pyarrow.dataset as ds
    import pyarrow.compute as pc
    from joblib import Parallel, delayed
    from pymatgen.core import Structure
    df = pd.read_parquet(HERE.parent / "data" / "alex_mp_20" / "train.parquet",
                         columns=["positions", "cell", "atomic_numbers", "material_id"])
    df = df.iloc[np.random.default_rng(0).choice(len(df), 300, replace=False)]
    ss = [Structure(np.vstack(r.cell), [int(z) for z in r.atomic_numbers], np.vstack(r.positions),
                    coords_are_cartesian=True) for r in df.itertuples()]
    fs = [optimade_formula(s.composition) for s in ss]
    t = ds.dataset(LEMAT, format="parquet").to_table(
        columns=["immutable_id", "chemical_formula_reduced", "lattice_vectors", "species_at_sites",
                 "cartesian_site_positions"], filter=pc.field("chemical_formula_reduced").isin(sorted(set(fs)))).to_pandas()
    groups = {f: list(zip(g["immutable_id"], g.to_dict("records"))) for f, g in t.groupby("chemical_formula_reduced")}
    res = Parallel(n_jobs=args.n_jobs, batch_size=1)(delayed(_match_one)(s.as_dict(), groups.get(f, []))
                                                     for s, f in zip(ss, fs))
    out = {"n": len(ss), "found": int(sum(x != "" for x in res)), "formula_present": int(sum(f in groups for f in fs)),
           "found_by_source": {src: [int(sum(x != "" for x, m in zip(res, df["material_id"]) if m.startswith(src))),
                                     int(sum(m.startswith(src) for m in df["material_id"]))] for src in ("mp-", "alex")}}
    out["fraction_found"] = out["found"] / out["n"]
    (OUT / "control.json").write_text(json.dumps(out, indent=1))
    print(out)


def refs(args):
    import pyarrow.dataset as ds
    import pyarrow.compute as pc
    from pymatgen.analysis.phase_diagram import PDEntry, PhaseDiagram
    from pymatgen.core import Composition
    c = load_df(OUT / "candidates.pkl")
    systems = sorted(set(c["chemsys"]))
    need = set()
    for cs in systems:
        el = cs.split("-")
        for k in range(1, len(el) + 1):
            need.update(frozenset(x) for x in itertools.combinations(el, k))
    d = ds.dataset(LEMAT, format="parquet")
    t = d.to_table(columns=["immutable_id", "elements", "elements_ratios", "nsites", "energy", "cross_compatibility"],
                   filter=pc.field("cross_compatibility")).to_pandas()
    t = t[[frozenset(e) in need for e in t["elements"]]].reset_index(drop=True)
    print(f"{len(systems)} chemical systems, {len(t)} LeMat entries in their subsystems", flush=True)
    t["comp"] = [Composition(dict(zip(e, np.asarray(r) * n))) for e, r, n in zip(t["elements"], t["elements_ratios"], t["nsites"])]
    t["eset"] = [frozenset(e) for e in t["elements"]]
    keep, per_sys = set(), {}
    for cs in systems:
        el = frozenset(cs.split("-"))
        sub = t[[e <= el for e in t["eset"]]]
        ents = [PDEntry(cp, en, name=i) for cp, en, i in zip(sub["comp"], sub["energy"], sub["immutable_id"])]
        try:
            pd_ = PhaseDiagram(ents)
        except Exception as exc:  # an element without a LeMat entry
            print(f"  {cs}: no phase diagram ({exc})", flush=True)
            per_sys[cs] = []
            continue
        ids = [e.name for e in ents if pd_.get_e_above_hull(e, allow_negative=True) <= REF_MARGIN]
        per_sys[cs] = ids
        keep.update(ids)
    st = d.to_table(columns=["immutable_id", "lattice_vectors", "species_at_sites", "cartesian_site_positions", "nsites"],
                    filter=pc.field("immutable_id").isin(sorted(keep))).to_pandas()
    st["structure"] = [lemat_structure(r).as_dict() for r in st.to_dict("records")]
    save_df(st[["immutable_id", "nsites", "structure"]].astype(object), OUT / "refs.pkl")
    (OUT / "refs_by_system.json").write_text(json.dumps(per_sys))
    print(f"reference phases: {len(st)} (sites: median {st['nsites'].median():.0f}, max {st['nsites'].max()})")


def relax(args):
    import torch
    from ase.filters import FrechetCellFilter
    from ase.optimize import FIRE
    from fairchem.core import FAIRChemCalculator
    from fairchem.core.calculate.pretrained_mlip import load_predict_unit
    from pymatgen.core import Structure
    from pymatgen.io.ase import AseAtomsAdaptor
    c = load_df(OUT / "candidates.pkl")
    r = load_df(OUT / "refs.pkl") if (OUT / "refs.pkl").exists() else pd.DataFrame(
        columns=["immutable_id", "structure"])  # candidates only (smoke test before the refs stage)
    jobs = [("cand", f"{s}:{w}", d) for s, w, d in zip(c["set"], c["row"], c["structure"])]
    jobs += [("ref", i, d) for i, d in zip(r["immutable_id"], r["structure"])]
    # chunk by a hash of the key: adding candidates later (second sampling seed) does not move existing jobs
    mine = sorted([j for j in jobs if zlib.crc32(str(j[1]).encode()) % args.n_chunks == args.chunk],
                  key=lambda j: j[1])[:args.limit or None]
    (OUT / "relax").mkdir(exist_ok=True)
    fp = OUT / "relax" / f"chunk_{args.chunk:03d}_of_{args.n_chunks:03d}.pkl"
    done = pickle.load(open(fp, "rb")) if fp.exists() else {}
    if args.n_sub > 1:  # several processes per GPU: every n_sub-th job of the chunk, own file (hull merges chunk_*.pkl)
        mine = mine[args.sub::args.n_sub]
        done = {k: v for k, v in done.items() if k in {(j[0], j[1]) for j in mine}}
        fp = OUT / "relax" / f"chunk_{args.chunk:03d}_of_{args.n_chunks:03d}.sub{args.sub:02d}of{args.n_sub:02d}.pkl"
        if fp.exists():
            done.update(pickle.load(open(fp, "rb")))
    calc = FAIRChemCalculator(predict_unit=load_predict_unit(str(UMA_CKPT), device="cuda" if torch.cuda.is_available()
                                                             else "cpu"), task_name="omat")
    t0 = time.time()
    for k, (kind, key, sd) in enumerate(mine):
        if (kind, key) in done:
            continue
        try:
            a = AseAtomsAdaptor.get_atoms(Structure.from_dict(sd))
            a.calc = calc
            e0 = a.get_potential_energy()
            opt = FIRE(FrechetCellFilter(a), logfile=None)
            opt.run(fmax=0.05, steps=500)
            done[(kind, key)] = {"e0": e0, "e": a.get_potential_energy(), "n": len(a), "steps": opt.nsteps,
                                 "structure": AseAtomsAdaptor.get_structure(a).as_dict()}
        except Exception as exc:
            done[(kind, key)] = {"error": repr(exc)}
        if k % 25 == 0:
            pickle.dump(done, open(str(fp) + ".tmp", "wb"))
            Path(str(fp) + ".tmp").rename(fp)
            print(f"{k + 1}/{len(mine)} ({time.time() - t0:.0f}s)", flush=True)
    pickle.dump(done, open(str(fp) + ".tmp", "wb"))
    Path(str(fp) + ".tmp").rename(fp)
    print(f"chunk {args.chunk}: {len(done)} done ({time.time() - t0:.0f}s)")


def hull(args):
    from pymatgen.analysis.phase_diagram import PDEntry, PhaseDiagram
    from pymatgen.core import Structure
    res = {}
    for f in sorted((OUT / "relax").glob("chunk_*.pkl")):
        res.update(pickle.load(open(f, "rb")))
    c = load_df(OUT / "candidates.pkl")
    r = load_df(OUT / "refs.pkl")
    per_sys = json.loads((OUT / "refs_by_system.json").read_text())
    comp = {i: Structure.from_dict(d).composition for i, d in zip(r["immutable_id"], r["structure"])}
    missing = [k for k in [("cand", f"{s}:{w}") for s, w in zip(c["set"], c["row"])] + [("ref", i) for i in comp]
               if k not in res]
    if missing:
        raise SystemExit(f"{len(missing)} relaxations missing (e.g. {missing[:3]})")
    rows = []
    for _, x in c.iterrows():
        o = res[("cand", f"{x['set']}:{x['row']}")]
        ents = [PDEntry(comp[i], res[("ref", i)]["e"]) for i in per_sys.get(x["chemsys"], []) if "e" in res[("ref", i)]]
        eh = np.nan
        if "e" in o and ents:
            try:
                cand = PDEntry(Structure.from_dict(x["structure"]).composition, o["e"])
                eh = PhaseDiagram(ents).get_decomp_and_e_above_hull(cand, allow_negative=True)[1]
            except Exception:
                pass
        rows.append({"set": x["set"], "row": x["row"], "N": x["N"], "formula": x["formula"], "chemsys": x["chemsys"],
                     "mace_ehull": x["mace_ehull"], "uma_ehull": eh, "uma_steps": o.get("steps", np.nan),
                     "uma_error": o.get("error", "")})
    h = pd.DataFrame(rows)
    h.to_csv(OUT / "uma_hull.csv", index=False)
    nov = pd.read_csv(OUT / "novelty.csv") if (OUT / "novelty.csv").exists() else None
    summ = {"ref_margin_eV_atom": REF_MARGIN, "n_reference_phases": len(r),
            "ref_errors": int(sum("error" in res[("ref", i)] for i in comp)), "sets": {}}
    if (OUT / "control.json").exists():
        summ["lemat_coverage_control"] = json.loads((OUT / "control.json").read_text())
    groups = [(s, g, [s]) for s, g in h.groupby("set")]
    for name, parts in POOLS.items():  # independent generator samples pooled
        if all(p in set(h["set"]) for p in parts):
            groups.append((name, h[h["set"].isin(parts)], parts))
    for s, g, parts in groups:
        n_vec = sum(len(pd.read_csv(L3 / p / "l3_rows.csv")) for p in parts)
        o = {"vectors": n_vec, "nuv_ordered": len(g), "uma_failed": int(g["uma_ehull"].isna().sum()),
             "uma_below_0.1": int((g["uma_ehull"] < 0.1).sum()), "mace_below_0.1": int((g["mace_ehull"] < 0.1).sum()),
             "both_below_0.1": int(((g["uma_ehull"] < 0.1) & (g["mace_ehull"] < 0.1)).sum()),
             "uma_ehull_median": float(g["uma_ehull"].median()), "mace_ehull_median": float(g["mace_ehull"].median()),
             "spearman_uma_mace": float(g[["uma_ehull", "mace_ehull"]].corr("spearman").iloc[0, 1]),
             "per_vector_uma_below_0.1": int((g["uma_ehull"] < 0.1).sum()) / n_vec}
        if nov is not None:
            m = g.merge(nov[["set", "row", "lemat_match_id", "n_lemat_same_formula"]], on=["set", "row"])
            inl = m["lemat_match_id"].fillna("") != ""
            o.update({"in_lemat": int(inl.sum()), "formula_in_lemat": int((m["n_lemat_same_formula"] > 0).sum()),
                      "mace_below_0.1_in_lemat": int((inl & (m["mace_ehull"] < 0.1)).sum()),
                      "uma_below_0.1_in_lemat": int((inl & (m["uma_ehull"] < 0.1)).sum()),
                      "per_vector_uma_below_0.1_not_in_lemat": int((~inl & (m["uma_ehull"] < 0.1)).sum()) / n_vec,
                      "per_vector_mace_below_0.1_not_in_lemat": int((~inl & (m["mace_ehull"] < 0.1)).sum()) / n_vec})
        summ["sets"][s] = o
    (OUT / "summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("collect")
    p.add_argument("--sets", nargs="+", required=True)
    p = sp.add_parser("novelty")
    p.add_argument("--n-jobs", type=int, default=32)
    p = sp.add_parser("control")
    p.add_argument("--n-jobs", type=int, default=32)
    sp.add_parser("refs")
    p = sp.add_parser("relax")
    p.add_argument("--chunk", type=int, required=True)
    p.add_argument("--n-chunks", type=int, required=True)
    p.add_argument("--limit", type=int, default=0, help="first N jobs of the chunk (tests)")
    p.add_argument("--sub", type=int, default=0)
    p.add_argument("--n-sub", type=int, default=1, help="split the chunk over n_sub processes (relax --sub i)")
    sp.add_parser("hull")
    args = ap.parse_args()
    {"collect": collect, "novelty": novelty, "control": control, "refs": refs, "relax": relax, "hull": hull}[args.cmd](args)


if __name__ == "__main__":
    main()
