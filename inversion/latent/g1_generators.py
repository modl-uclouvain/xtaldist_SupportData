"""G1. Published generators under the per-sample criterion of l3_analyse.py (v6 Table 5).

Design in reports/v6/DESIGN_generators.md (its critic review applies). A sample is a hit when it is valid, ordered,
unique, new and within 0.1 eV/atom of the MP hull after MACE-MP-0b3 relaxation, with the definitions of
l3_analyse.py and l2_analyse.py imported from them. The rate divides by all evaluated samples.

Sets. The 5,000-sample xtalmet subsets of the evaluation section (benchmarks/novelty_distance/data/n13_full/sets),
restricted to 2 <= N <= 12 sites in the primitive cell, N = len(s.get_primitive_structure(tolerance=0.1)) as in
t3_build.py. Validity, ordering, novelty and uniqueness are tested on the stored structure. The relaxed structures
and energies are the b13 relaxations (n13_full/C/gen_<g>_relax_*.pkl, same MACE protocol as l3_analyse.relax).
A set named <g>_10k appends the second 5,000 samples of the xtalmet file (the complement of the prep_gen_sets.py
selection), relaxed here with l3_analyse.relax (stages complement and relax2).

Novelty is tested against Alex-MP-20 training (as l3_analyse.py, rows with at least 2 atoms) and against MP-20
training (data/mp20/train.csv), each by StructureMatcher() on every training structure of the same reduced formula.
The union reference (new against both) is the primary one.

Stages (outputs in latent/l3/gen<tag>/, every stage resumable)
  1. build --gen g            rows.pkl (evaluated samples, primitive N, b13 relaxation joined), counts.json
  2. score --gen g            score/chunk_XXX.csv per 250 rows (validity, charge, novelty, hull)
  3. unique --gen g           unique.csv (in stored order, within the set and within blocks of 660)
  4. merge --gen g            g1_analysis.csv (one row per evaluated sample, n21 MP-20 labels as cross-check)
  5. ours --cfg c             novelty vs MP-20 and pooled uniqueness of our decoded flow_t0.4 sets -> ours/<s>_<c>.csv
  6. relaxcheck --n 300       re-relaxation of a seeded subset with l3_analyse.relax (GPU) -> relaxcheck.{csv,json}
  7. complement --gen g       second 5,000 samples (complement of the identified selection) -> <g>/complement.pkl
  8. relax2 --gen g           relaxation of the complement (GPU, chunks of 250) -> <g>/relax2/chunk_XXXXX.pkl
  9. decide                   decision rule of the design (section 3.3) -> decision.json
Site hardening of our decoded sets (2026-12-01, latent/site_harden.py; outputs in latent/l3/gen<tag>/hard/)
 10. harden                   candidate orderings and blind selections (occupancy, residual) -> cand/<s>_<cfg>_XXX.pkl
 11. hscore                   pool of selected structures (pool.pkl) scored as score_one -> score/chunk_XXX.csv
 12. hrelax                   relaxation of the pool with l3_analyse.relax (GPU) -> relax/chunk_XXXXX.pkl
 13. hmerge --cfg c           l3_analysis frames with hardened structures, per selector -> <selector>/<s>_<c>.csv
External sample sets (2026-12-04; EXT below, Chemeleon2 with RL released by its authors, MP-20 and Alex-MP-20)
 14. extprep --gen e          5,000 drawn from the file with default_rng(42).choice (the rule of prep_gen_sets.py),
                              rows with 2 <= N <= 12 -> <e>/complement.pkl (the file relax2 reads); then
                              relax2 --gen e, build --gen e, score, unique, merge as for the xtalmet sets
--limit L uses the first L samples of each full set (tests); --tag _test writes to latent/l3/gen_test/.
Run from xtaldist_inv (orb_env), the run copy of this file, e.g. python latent/g1_generators.py build --gen adit
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import pickle
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE)]
from l2_analyse import min_dist_ok, read_cif  # noqa: E402
from l3_analyse import INV, PPD, charge_ok, relax, to_struct  # noqa: E402

XT = Path(os.environ.get("XTALDIST_REPO", INV.parent / "xtaldist-dev"))
sys.path.insert(1, str(XT / "benchmarks" / "novelty_distance"))
from ndutils.paths import DATA_DIR, XTALMET_DIR  # noqa: E402

GENS = ["mattergen", "diffcsp", "diffcsppp", "cdvae", "adit", "chemeleon"]  # prep_gen_sets.py order
EXT_DIR = INV.parent / "data" / "chemeleon2_samples"  # github.com/hspark1212/chemeleon2 benchmarks/dng (MIT), MD5SUMS
MG_DIR = INV.parent / "data" / "mattergen_samples"  # our samples of the public checkpoints (gen_jobs/mattergen_gen.sh)
EXT = {"chemeleon2_mp20": EXT_DIR / "chemeleon2_rl_dng_mp_20.json.gz",
       "chemeleon2_alex": EXT_DIR / "chemeleon2_rl_dng_alex_mp_20.json.gz",
       "mattergen_alex": MG_DIR / "mattergen_base",         # Alex-MP-20 checkpoint
       "mattergen_mp20_ours": MG_DIR / "mp_20_base"}        # MP-20 checkpoint, control against the xtalmet samples


def load_ext(g):
    """Structures of an external set: a .json.gz list of Structure dicts, or a MatterGen output folder with
    part_XX/generated_crystals_cif.zip (parts in order, gen_<i>.cif in numeric order)."""
    import io
    import zipfile
    from pymatgen.core import Structure
    from pymatgen.io.cif import CifParser
    f = EXT[g]
    if f.is_file():
        return [Structure.from_dict(x) for x in json.load(gzip.open(f))]
    X = []
    for part in sorted(f.glob("part_[0-9][0-9]")):
        z = zipfile.ZipFile(part / "generated_crystals_cif.zip")
        for n in sorted(z.namelist(), key=lambda x: int(x.split("_")[1].split(".")[0])):
            X.append(CifParser(io.StringIO(z.read(n).decode())).parse_structures(primitive=False)[0])
    return X
N13 = DATA_DIR / "n13_full"
CHUNK = 250
N_MIN, N_MAX = 2, 12
OURS = ["flow_t0.4", "flow_t0.4_s1"]


def out_dir(tag):
    return HERE / "l3" / f"gen{tag}"


def base_of(g):
    return g[:-4] if g.endswith("_10k") else g


def prim_n(s):
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
    p = s.get_primitive_structure(tolerance=0.1)
    try:
        nf = len(SpacegroupAnalyzer(p, symprec=0.1).find_primitive())
    except Exception:
        nf = -1
    return len(p), nf


def load_b13(base):
    from pymatgen.core import Structure
    rec = {}
    for f in sorted((N13 / "C").glob(f"gen_{base}_relax_[0-9][0-9][0-9][0-9][0-9].pkl")):
        d = pickle.load(open(f, "rb"))
        for k, r in enumerate(d["results"]):
            r = dict(r)
            r["relaxed"] = Structure.from_dict(r["relaxed"]) if "relaxed" in r else None
            rec[d["start"] + k] = r
    return rec


def load_relax2(od, base):
    from pymatgen.core import Structure
    rec = {}
    for f in sorted((od / base / "relax2").glob("chunk_[0-9][0-9][0-9][0-9][0-9].pkl")):
        d = pickle.load(open(f, "rb"))
        for k, r in enumerate(d["results"]):
            r = dict(r)
            r["relaxed"] = Structure.from_dict(r["relaxed"]) if r.get("relaxed") else None
            rec[d["start"] + k] = r
    return rec


# ---------------------------------------------------------------- build
def stage_build(a):
    from joblib import Parallel, delayed
    od, base = out_dir(a.tag), base_of(a.gen)
    if a.gen in EXT:  # external set: rows of extprep, relaxations of relax2
        comp = pickle.load(open(od / base / "complement.pkl", "rb"))
        r2 = load_relax2(od, base)
        L = comp["rows"][:a.limit] if a.limit else comp["rows"]
        missing = [k for k in range(len(L)) if k not in r2]
        if missing:
            sys.exit(f"relax2 missing for {len(missing)} of {len(L)} rows (first {missing[:5]})")
        items = [dict(idx=k, part="external", xtalmet_index=c["xtalmet_index"], s=c["s"], N=c["N"],
                      N_findprim=c["N_findprim"], rec=r2[k]) for k, c in enumerate(L)]
        return _build_rows(a, od, items)
    S = pickle.load(open(N13 / "sets" / f"gen_{base}.pkl", "rb"))["structures"]
    S = S[:a.limit] if a.limit else S
    b13 = load_b13(base)
    nn = Parallel(n_jobs=a.n_jobs)(delayed(prim_n)(s) for s in S)
    items = [dict(idx=i, part="first5000", xtalmet_index=None, s=s, N=n, N_findprim=nf, rec=b13.get(i, {}))
             for i, (s, (n, nf)) in enumerate(zip(S, nn))]
    if a.gen.endswith("_10k"):  # second 5,000: complement.pkl holds only the 2 <= N <= 12 rows, relax2 their relaxation
        comp = pickle.load(open(od / base / "complement.pkl", "rb"))
        r2 = load_relax2(od, base)
        L = comp["rows"][:a.limit] if a.limit else comp["rows"]
        missing = [k for k in range(len(L)) if k not in r2]
        if missing:
            sys.exit(f"relax2 missing for {len(missing)} of {len(L)} complement rows (first {missing[:5]})")
        items += [dict(idx=5000 + k, part="second5000", xtalmet_index=c["xtalmet_index"], s=c["s"], N=c["N"],
                       N_findprim=c["N_findprim"], rec=r2[k]) for k, c in enumerate(L)]
    return _build_rows(a, od, items)


def _build_rows(a, od, items):
    rows = []
    for it in items:
        if not N_MIN <= it["N"] <= N_MAX:
            continue
        r = it.pop("rec")
        rel = r.get("relaxed")
        if rel is not None:
            assert len(rel) == r["natoms"] == len(it["s"]), (a.gen, it["idx"])  # hull from the stored cell
        rows.append(dict(it, N_stored=len(it["s"]), relaxed=rel, energy=r.get("energy", np.nan),
                         energy_relaxed=r.get("energy_relaxed", np.nan), natoms=r.get("natoms", len(it["s"])),
                         converged=r.get("converged"), steps=r.get("steps", np.nan), relax_error=r.get("error")))
    d = od / a.gen
    d.mkdir(parents=True, exist_ok=True)
    pickle.dump(rows, open(d / "rows.pkl", "wb"))
    cnt = {"stored_set": len(items), "evaluated": len(rows),
           "by_N": {int(n): int(sum(r["N"] == n for r in rows)) for n in range(N_MIN, N_MAX + 1)},
           "by_N_stored_cell": {int(n): int(sum(len(it["s"]) == n for it in items))
                                for n in range(N_MIN, N_MAX + 1)},
           "n_prim_lt_stored": int(sum(r["N"] < r["N_stored"] for r in rows)),
           "n_prim_disagree_findprim": int(sum(r["N"] != r["N_findprim"] for r in rows)),
           "no_relaxation": int(sum(r["relaxed"] is None for r in rows))}
    (d / "counts.json").write_text(json.dumps(cnt, indent=1))
    print(a.gen, json.dumps(cnt), flush=True)


# ---------------------------------------------------------------- references
def alex_by_formula(want):
    """Alex-MP-20 training rows with at least 2 atoms grouped by reduced formula, as in l3_analyse.py."""
    from pymatgen.core import Composition
    from pymatgen.core.periodic_table import Element
    tr = pd.read_parquet(INV / "data" / "alex_mp_20" / "train.parquet",
                         columns=["positions", "cell", "atomic_numbers"])
    tr = tr[tr["atomic_numbers"].apply(len) >= 2].reset_index(drop=True)
    sym = {z: Element.from_Z(z).symbol for z in range(1, 104)}
    by = defaultdict(list)
    for j, z in enumerate(tr["atomic_numbers"]):
        u, c = np.unique(z, return_counts=True)
        f = Composition({sym[int(x)]: int(y) for x, y in zip(u, c)}).reduced_formula
        if f in want:
            by[f].append(to_struct(tr.iloc[j]))
    return by


def mp20_by_formula(want):
    """MP-20 training structures (data/mp20/train.csv) grouped by the reduced formula of the parsed structure."""
    from ndutils.structures import load_mp20
    train = load_mp20("train")[0]
    by = defaultdict(list)
    for s in train:
        f = s.composition.reduced_formula
        if f in want:
            by[f].append(s)
    return by


def sm_novel(q, cands):
    """(new, errors). New = no StructureMatcher() match; a matcher exception counts as no match and is counted."""
    from pymatgen.analysis.structure_matcher import StructureMatcher
    sm, err = StructureMatcher(), 0
    for c in cands:
        try:
            if sm.fit(q, c):
                return False, err
        except Exception:
            err += 1
    return True, err


def score_one(s, rel, ca, cm):
    r = dict(ordered=bool(s.is_ordered), valid=bool(min_dist_ok(s)), charge=bool(charge_ok(s)),
             n_same_formula_train=len(ca), n_same_formula_mp20=len(cm))
    err = 0
    for key, q, c in (("novel", s, ca), ("novel_mp20", s, cm), ("novel_relaxed", rel, ca),
                      ("novel_mp20_relaxed", rel, cm)):
        if q is None:
            r[key] = None
            continue
        r[key], e = sm_novel(q, c)
        err += e
    r["sm_errors"] = err
    return r


# ---------------------------------------------------------------- score
def stage_score(a):
    from joblib import Parallel, delayed
    from pymatgen.entries.computed_entries import ComputedEntry
    d = out_dir(a.tag) / a.gen
    rows = pickle.load(open(d / "rows.pkl", "rb"))
    (d / "score").mkdir(exist_ok=True)
    todo = [c for c in range(0, len(rows), CHUNK) if not (d / "score" / f"chunk_{c // CHUNK:03d}.csv").exists()]
    print(f"{a.gen}: {len(rows)} rows, {len(todo)} chunks to score", flush=True)
    if not todo:
        return
    t0 = time.time()
    want = {r["s"].composition.reduced_formula for c in todo for r in rows[c:c + CHUNK]}
    ba, bm = alex_by_formula(want), mp20_by_formula(want)
    ppd = pickle.load(gzip.open(PPD, "rb"))
    print(f"references loaded ({time.time() - t0:.0f}s)", flush=True)

    def ehull(s, e):  # as in l3_analyse.py
        try:
            return float(ppd.get_e_above_hull(ComputedEntry(s.composition.element_composition, e),
                                              allow_negative=True))
        except Exception:
            return np.nan
    for c in todo:
        t1 = time.time()
        R = rows[c:c + CHUNK]
        res = Parallel(n_jobs=a.n_jobs)(
            delayed(score_one)(r["s"], r["relaxed"], ba.get(f, []), bm.get(f, []))
            for r in R for f in [r["s"].composition.reduced_formula])
        out = []
        for r, x in zip(R, res):
            rel = r["relaxed"]
            eh = ehull(rel, r["energy_relaxed"]) if rel is not None and np.isfinite(r["energy_relaxed"]) else np.nan
            out.append(dict(idx=r["idx"], formula=r["s"].composition.reduced_formula, **x, ehull_relaxed=eh,
                            e_drop=(r["energy"] - r["energy_relaxed"]) / r["natoms"]))
        fp = d / "score" / f"chunk_{c // CHUNK:03d}.csv"
        pd.DataFrame(out).to_csv(fp.with_suffix(".tmp"), index=False)
        fp.with_suffix(".tmp").rename(fp)
        print(f"  chunk {c // CHUNK:03d} ({len(R)} rows, {time.time() - t1:.0f}s)", flush=True)


# ---------------------------------------------------------------- unique
def unique_group(items):
    """items = [(position, structure)] of one reduced formula in stored order -> {position: (unique, unique_block660)}.
    unique as l3_analyse.py (no StructureMatcher match with any earlier structure of the set); the block variant
    compares only within consecutive blocks of 660 positions."""
    from pymatgen.analysis.structure_matcher import StructureMatcher
    sm, out = StructureMatcher(), {}
    for k, (p, s) in enumerate(items):
        same = [t for q, t in items[:k] if q // 660 == p // 660]
        other = [t for q, t in items[:k] if q // 660 != p // 660]
        ub = not any(sm.fit(s, t) for t in same)
        out[p] = (ub and not any(sm.fit(s, t) for t in other), ub)
    return out


def stage_unique(a):
    from joblib import Parallel, delayed
    d = out_dir(a.tag) / a.gen
    if (d / "unique.csv").exists():
        print(f"{a.gen}: unique.csv exists")
        return
    rows = pickle.load(open(d / "rows.pkl", "rb"))
    grp = defaultdict(list)
    for p, r in enumerate(rows):
        grp[r["s"].composition.reduced_formula].append((p, r["s"]))
    gl = sorted(grp.values(), key=len, reverse=True)
    res = Parallel(n_jobs=a.n_jobs, batch_size=1)(delayed(unique_group)(g) for g in gl)
    u = {p: v for x in res for p, v in x.items()}
    pd.DataFrame([dict(idx=r["idx"], unique=u[p][0], unique_block660=u[p][1]) for p, r in enumerate(rows)]
                 ).to_csv(d / "unique.csv", index=False)
    print(f"{a.gen}: unique {sum(v[0] for v in u.values())} / {len(u)}", flush=True)


# ---------------------------------------------------------------- merge
def stage_merge(a):
    d = out_dir(a.tag) / a.gen
    rows = pickle.load(open(d / "rows.pkl", "rb"))
    sc = pd.concat([pd.read_csv(f) for f in sorted((d / "score").glob("chunk_[0-9][0-9][0-9].csv"))],
                   ignore_index=True)
    un = pd.read_csv(d / "unique.csv")
    base = pd.DataFrame([{k: r[k] for k in ("idx", "part", "xtalmet_index", "N", "N_stored", "N_findprim", "natoms",
                                            "converged", "steps", "relax_error")} for r in rows])
    df = base.merge(sc, on="idx", how="left", validate="1:1").merge(un, on="idx", how="left", validate="1:1")
    assert len(df) == len(rows) and df["valid"].notna().all() and df["unique"].notna().all(), "incomplete stages"
    df.insert(1, "decoded", True)
    lab = pickle.load(open(DATA_DIR / "n21" / "labels.pkl", "rb"))
    key = f"gen_{base_of(a.gen)}"
    df["n21_mp20_copy"] = [bool(lab[(key, int(i))]["match"]) if p == "first5000" and (key, int(i)) in lab else None
                           for i, p in zip(df["idx"], df["part"])]
    b = lambda c: df[c].fillna(False).astype(bool)
    core = b("valid") & b("ordered") & b("unique") & (df["ehull_relaxed"] < 0.1)
    df["novel_union"] = b("novel") & b("novel_mp20")
    df["hit_alex"], df["hit_mp20"], df["hit_union"] = core & b("novel"), core & b("novel_mp20"), core & df["novel_union"]
    df.to_csv(d / "g1_analysis.csv", index=False)
    n21 = df[df["n21_mp20_copy"].notna()]
    dis = int((n21["n21_mp20_copy"].astype(bool) == b("novel_mp20")[n21.index]).sum())
    print(f"{a.gen}: {len(df)} rows, hits union {int(df['hit_union'].sum())} alex {int(df['hit_alex'].sum())} "
          f"mp20 {int(df['hit_mp20'].sum())}; n21 disagreements {dis} of {len(n21)}; "
          f"sm errors {int(df['sm_errors'].sum())}", flush=True)


# ---------------------------------------------------------------- ours
def stage_ours(a):
    """novel_mp20 of our decoded structures (flow_t0.4, both seeds) and uniqueness over the pooled 1,320."""
    from joblib import Parallel, delayed
    od = out_dir(a.tag) / "ours"
    od.mkdir(parents=True, exist_ok=True)
    dec, meta = {}, {}
    for s in OURS:
        res = HERE / f"results_{s}_{a.decode}_{a.cfg}"
        m = pd.read_csv(HERE / "l3" / s / f"l3_analysis_{a.decode}_{a.cfg}.csv")
        meta[s] = m.iloc[:a.limit] if a.limit else m
        cifs = {int(p.stem.split("_")[0][3:]): p for p in res.glob("*/cifs/row*_best.cif")}
        for i in meta[s]["row"]:
            if int(i) in cifs:
                try:
                    dec[(s, int(i))] = read_cif(cifs[int(i)])
                except Exception:  # unreadable CIF, invalid in l3_analyse.py
                    pass
    bm = mp20_by_formula({x.composition.reduced_formula for x in dec.values()})
    keys = list(dec)
    nov = Parallel(n_jobs=a.n_jobs)(delayed(sm_novel)(dec[k], bm.get(dec[k].composition.reduced_formula, []))
                                    for k in keys)
    nov = dict(zip(keys, nov))
    order = [(s, int(i)) for s in OURS for i in meta[s]["row"] if (s, int(i)) in dec]  # seed 0 rows, then seed 1
    grp = defaultdict(list)
    for p, k in enumerate(order):
        grp[dec[k].composition.reduced_formula].append((p, dec[k]))
    res = Parallel(n_jobs=a.n_jobs, batch_size=1)(delayed(unique_group)(g) for g in grp.values())
    up = {order[p]: v[0] for x in res for p, v in x.items()}
    for s in OURS:
        m = meta[s]
        o = pd.DataFrame({"row": m["row"].astype(int)})
        o["formula_check"] = [dec[(s, i)].composition.reduced_formula if (s, i) in dec else None for i in o["row"]]
        o["novel_mp20"] = [nov[(s, i)][0] if (s, i) in dec else None for i in o["row"]]
        o["sm_errors"] = [nov[(s, i)][1] if (s, i) in dec else 0 for i in o["row"]]
        o["n_same_formula_mp20"] = [len(bm.get(dec[(s, i)].composition.reduced_formula, [])) if (s, i) in dec else 0
                                    for i in o["row"]]
        o["unique_pooled"] = [up.get((s, i)) for i in o["row"]]
        o.to_csv(od / (f"{s}_{a.cfg}.csv" if a.decode == "final" else f"{s}_{a.decode}_{a.cfg}.csv"), index=False)
        print(f"{s} {a.cfg}: decoded readable {o['novel_mp20'].notna().sum()}, novel_mp20 "
              f"{int(o['novel_mp20'].fillna(False).astype(bool).sum())}", flush=True)


# ---------------------------------------------------------------- site hardening of our decoded sets (2026-12-01)
HCHUNK = 100  # rows per harden chunk
RCHUNK = 50  # structures per hrelax chunk
K_AMD = 50  # R_ext blocks of the l3 caches: [lc_geo, geo 50, chem 50, ...]; the decoder scores chem with k = 50


def hard_dir(tag, var="hard"):
    return out_dir(tag) / var


def _ss_rows(items, tgt):
    """As _harden_rows for the solid-solution variant: ordered supercells (site_solid_solution.ss_candidates), the
    residual of each, the K_ENERGY best by residual kept (status hardened when at least one ordering exists)."""
    import warnings
    warnings.filterwarnings("ignore")
    sys.path.insert(0, str(INV))
    from eval_pipeline_pruned import _compute_amd_chem_loss
    from alexandria_dataset import load_element_embeddings
    from site_solid_solution import K_ENERGY, ss_candidates
    ed = load_element_embeddings(embedding="mattervial_pca", pca_dim=15)[1]
    out = []
    for row, s in items:
        t = tgt[row]
        rec = dict(res_raw=_compute_amd_chem_loss(s, t, ed, k=K_AMD))
        if s.is_ordered:
            rec["info"] = {"status": "ordered"}
            out.append((row, rec))
            continue
        st, info = ss_candidates(s)
        info["ss_status"] = info["status"]
        info["status"] = "hardened" if st else "failed"
        rec["info"] = info
        if st:
            res = [_compute_amd_chem_loss(x, t, ed, k=K_AMD) for x in st]
            order = sorted(range(len(st)), key=lambda j: (res[j] if np.isfinite(res[j]) else np.inf, j))[:K_ENERGY]
            rec.update(cands=[dict(structure=st[j].as_dict(), enum_rank=j, n_atoms=len(st[j])) for j in order],
                       residuals=[res[j] for j in order], sel={"residual": 0})
        out.append((row, rec))
    return out


def _harden_rows(items, tgt):
    """items [(row, structure)] -> [(row, record)]; record holds the candidates (as dicts), the residual of every
    candidate and of the decoded structure (decoder's own chem score against the sampled vector), the selections."""
    import warnings
    warnings.filterwarnings("ignore")
    sys.path.insert(0, str(INV))
    from eval_pipeline_pruned import _compute_amd_chem_loss
    from alexandria_dataset import load_element_embeddings
    from site_harden import SELECTORS, candidates, select
    ed = load_element_embeddings(embedding="mattervial_pca", pca_dim=15)[1]
    out = []
    for row, s in items:
        t = tgt[row]
        res_raw = _compute_amd_chem_loss(s, t, ed, k=K_AMD)
        cands, info = candidates(s)
        rec = dict(info=info, res_raw=res_raw)
        if info["status"] == "hardened":
            res = [_compute_amd_chem_loss(c["structure"], t, ed, k=K_AMD) for c in cands]
            rec.update(cands=[dict(structure=c["structure"].as_dict(), occ=c["occ"],
                                   composition=c["composition"]) for c in cands], residuals=res,
                       sel={k: select(cands, k, res) for k in SELECTORS})
        out.append((row, rec))
    return out


def stage_harden(a):
    """Candidates and selections for every decoded disordered structure of our four sets (2 seeds x search, retr).
    Chunks of HCHUNK rows per set (hard/cand/<s>_<cfg>_XXX.pkl). Ordered structures pass through unchanged."""
    import h5py
    from joblib import Parallel, delayed
    hd = hard_dir(a.tag, a.variant) / "cand"
    worker = _ss_rows if a.variant == "ss" else _harden_rows
    hd.mkdir(parents=True, exist_ok=True)
    for q, (cfg, s) in enumerate((c, s_) for c in ("search", "retr") for s_ in OURS):
        if q % a.ntasks != a.task:  # array tasks split the four sets
            continue
        m = pd.read_csv(HERE / "l3" / s / f"l3_analysis_final_{cfg}.csv")
        m = m.iloc[:a.limit] if a.limit else m
        recs = {}
        for f in (HERE / f"results_{s}_final_{cfg}").glob("*/records.jsonl"):
            for line in open(f):
                r = json.loads(line)
                recs[r["row"]] = r
        cifs = {int(p.stem.split("_")[0][3:]): p for p in (HERE / f"results_{s}_final_{cfg}").glob("*/cifs/row*_best.cif")}
        with h5py.File(HERE / "l3" / s / "l3_cache.h5", "r") as f:
            rv = f["r_vector"][:].astype(np.float32)
        tgt = {int(i): rv[int(i), 1 + K_AMD:1 + 2 * K_AMD] for i in m["row"]}
        rows = [int(i) for i in m["row"]]
        for c0 in range(0, len(rows), HCHUNK):
            fp = hd / f"{s}_{cfg}_{c0 // HCHUNK:03d}.pkl"
            if fp.exists():
                continue
            items = []
            for i in rows[c0:c0 + HCHUNK]:
                if i in cifs:
                    try:
                        items.append((i, read_cif(cifs[i])))
                    except Exception:  # unreadable CIF: invalid in l3_analyse.py, stays a failure
                        pass
            parts = [items[k::a.n_jobs] for k in range(a.n_jobs)]
            res = Parallel(n_jobs=a.n_jobs)(delayed(worker)(p, tgt) for p in parts if p)
            out = dict(x for r in res for x in r)
            for i, s_ in items:  # pass-through and decoder parity checks
                if s_.is_ordered:
                    assert out[i]["info"]["status"] == "ordered"
                out[i]["res_decoder"] = recs.get(i, {}).get("best_recon_chem")
            pickle.dump(out, open(fp.with_suffix(".tmp"), "wb"))
            fp.with_suffix(".tmp").rename(fp)
            nh = sum(r["info"]["status"] == "hardened" for r in out.values())
            print(f"  {s} {cfg} chunk {c0 // HCHUNK}: {len(out)} decoded, {nh} hardened", flush=True)


def load_hard(tag, s, cfg, var="hard"):
    return {i: r for f in sorted((hard_dir(tag, var) / "cand").glob(f"{s}_{cfg}_[0-9][0-9][0-9].pkl"))
            for i, r in pickle.load(open(f, "rb")).items()}


def hard_pool(a):
    """Selected hardened structures of both selectors, all sets, deduplicated by exact identity -> (pool, map).
    Written once to hard/pool.pkl and reused, so hscore and hrelax index the same list."""
    from pymatgen.core import Structure
    from site_harden import SELECTORS
    fp = hard_dir(a.tag, a.variant) / "pool.pkl"
    if fp.exists():
        return pickle.load(open(fp, "rb"))
    pool, key_id, mp = [], {}, []
    for cfg in ("search", "retr"):
        for s in OURS:
            H = load_hard(a.tag, s, cfg, a.variant)
            for i in sorted(H):
                r = H[i]
                if r["info"]["status"] != "hardened":
                    continue
                sels = ([(sel, r["sel"][sel]) for sel in SELECTORS] if a.variant == "hard"
                        else [(f"cand{j}", j) for j in range(len(r["cands"]))])  # ss: all kept orderings
                for sel, j in sels:
                    st = Structure.from_dict(r["cands"][j]["structure"])
                    k = skey(st)
                    if k not in key_id:
                        key_id[k] = len(pool)
                        pool.append(st)
                    mp.append(dict(selector=sel, cand=j, cfg=cfg, seed_set=s, row=i, pool_id=key_id[k]))
    out = (pool, pd.DataFrame(mp))
    pickle.dump(out, open(fp, "wb"))
    print(f"pool: {len(pool)} distinct structures for {len(mp)} selections", flush=True)
    return out


def stage_hscore(a):
    """Validity, charge and novelty (Alex-MP-20, MP-20) of the pool, as score_one; chunks hard/score/chunk_XXX.csv."""
    from joblib import Parallel, delayed
    pool, _ = hard_pool(a)
    d = hard_dir(a.tag, a.variant) / "score"
    d.mkdir(exist_ok=True)
    todo = [c for c in range(0, len(pool), CHUNK) if not (d / f"chunk_{c // CHUNK:03d}.csv").exists()]
    print(f"pool {len(pool)}, {len(todo)} chunks to score", flush=True)
    if not todo:
        return
    want = {pool[k].composition.reduced_formula for c in todo for k in range(c, min(c + CHUNK, len(pool)))}
    ba, bm = alex_by_formula(want), mp20_by_formula(want)
    for c in todo:
        ids = list(range(c, min(c + CHUNK, len(pool))))
        res = Parallel(n_jobs=a.n_jobs)(delayed(score_one)(pool[k], None, ba.get(f, []), bm.get(f, []))
                                        for k in ids for f in [pool[k].composition.reduced_formula])
        fp = d / f"chunk_{c // CHUNK:03d}.csv"
        pd.DataFrame([dict(pool_id=k, formula=pool[k].composition.reduced_formula, **x) for k, x in zip(ids, res)]
                     ).to_csv(fp.with_suffix(".tmp"), index=False)
        fp.with_suffix(".tmp").rename(fp)
        print(f"  chunk {c // CHUNK:03d} ({len(ids)})", flush=True)


def stage_hrelax(a):
    """MACE-MP-0b3 relaxation of the pool with l3_analyse.relax (GPU), chunks hard/relax/chunk_XXXXX.pkl."""
    import torch
    assert torch.cuda.is_available() or a.device != "cuda", "no GPU visible"
    if a.limit and not a.tag:
        sys.exit("hrelax --limit needs a test --tag")
    pool, _ = hard_pool(a)
    pool = pool[:a.limit] if a.limit else pool
    d = hard_dir(a.tag, a.variant) / "relax"
    d.mkdir(exist_ok=True)
    for k, c0 in enumerate(range(0, len(pool), RCHUNK)):
        fp = d / f"chunk_{c0:05d}.pkl"
        if k % a.ntasks != a.task or fp.exists():
            continue
        t1 = time.time()
        R = pool[c0:c0 + RCHUNK]
        res = relax(R, a.device)
        out = [dict(energy=e0, energy_relaxed=e, natoms=len(s0), relaxed=s.as_dict()) if s is not None
               else dict(error="relaxation failed", natoms=len(s0)) for s0, (e0, e, s) in zip(R, res)]
        pickle.dump({"start": c0, "results": out}, open(fp.with_suffix(".tmp"), "wb"))
        fp.with_suffix(".tmp").rename(fp)
        print(f"  hrelax chunk {c0}: {len(R)} structures, {(time.time() - t1) / len(R):.2f} s/structure, "
              f"failed {sum('error' in o for o in out)}", flush=True)


def stage_hmerge(a):
    """Per selector and set, the l3_analysis frame with hardened structures in place of the disordered ones:
    valid, ordered, charge, novel (Alex-MP-20), novel_mp20, ehull_relaxed (same PPD and ComputedEntry as
    l3_analyse.py) for hardened rows; unique (within the 660 of a seed, row order) and unique_pooled (1,320)
    recomputed for every row with unique_group. Rows of ordered decodes keep their l3_analysis values; the recomputed
    uniqueness of the raw structures is asserted equal to l3_analysis 'unique' and to ours 'unique_pooled'.
    Output <variant>/<selector>/<s>_<cfg>.csv (the columns ours() of the summary reads, plus diagnostics) and
    diversity_<cfg>.json (hits of the pooled 1,320: distinct reduced formulas, prototypes by anonymous
    StructureMatcher grouping, atoms per primitive cell). Selectors: hard = residual, occupancy (site_harden);
    ss = residual (best ordering by residual) and energy (lowest relaxed MACE energy per atom among the kept
    orderings; residual choice when none relaxed)."""
    from joblib import Parallel, delayed
    from pymatgen.core import Structure
    from pymatgen.entries.computed_entries import ComputedEntry
    from site_harden import SELECTORS
    pool, mp = hard_pool(a)
    hd = hard_dir(a.tag, a.variant)
    sc = pd.concat([pd.read_csv(f) for f in sorted((hd / "score").glob("chunk_[0-9][0-9][0-9].csv"))],
                   ignore_index=True).set_index("pool_id")
    rl = {}
    for f in sorted((hd / "relax").glob("chunk_[0-9][0-9][0-9][0-9][0-9].pkl")):
        d = pickle.load(open(f, "rb"))
        for k, r in enumerate(d["results"]):
            rl[d["start"] + k] = r
    assert len(sc) == len(pool) and len(rl) == len(pool), f"incomplete: score {len(sc)} relax {len(rl)} pool {len(pool)}"
    ppd = pickle.load(gzip.open(PPD, "rb"))

    def ehull(s, e):  # as in l3_analyse.py
        try:
            return float(ppd.get_e_above_hull(ComputedEntry(s.composition.element_composition, e), allow_negative=True))
        except Exception:
            return np.nan
    eh = {}
    for k, r in rl.items():
        rel = Structure.from_dict(r["relaxed"]) if r.get("relaxed") else None
        if rel is not None:
            assert len(rel) == r["natoms"] == len(pool[k])
        eh[k] = ehull(rel, r["energy_relaxed"]) if rel is not None and np.isfinite(r["energy_relaxed"]) else np.nan
    cfg = a.cfg
    frames, dec = {}, {}
    for s in OURS:
        m = pd.read_csv(HERE / "l3" / s / f"l3_analysis_final_{cfg}.csv")
        u = pd.read_csv(out_dir("") / "ours" / f"{s}_{cfg}.csv")
        frames[s] = m.merge(u, on="row", how="left", validate="1:1")
        cifs = {int(p.stem.split("_")[0][3:]): p for p in (HERE / f"results_{s}_final_{cfg}").glob("*/cifs/row*_best.cif")}
        for i in frames[s]["row"]:
            if int(i) in cifs:
                try:
                    dec[(s, int(i))] = read_cif(cifs[int(i)])
                except Exception:
                    pass
    if a.limit:
        frames = {s: f.iloc[:a.limit].copy() for s, f in frames.items()}

    def uniq(struct):  # unique within each seed set (row order) and pooled over both seeds, as l3_analyse/ours
        order = [(s, int(i)) for s in OURS for i in frames[s]["row"] if (s, int(i)) in struct]
        out = {}
        for pooled in (False, True):
            grp = defaultdict(list)
            for p, k in enumerate(order):
                grp[(struct[k].composition.reduced_formula, "" if pooled else k[0])].append((p, struct[k]))
            res = Parallel(n_jobs=a.n_jobs, batch_size=1)(delayed(unique_group)(g) for g in grp.values())
            out[pooled] = {order[p]: v[0] for x in res for p, v in x.items()}
        return out
    u_raw = uniq(dec)
    for s in OURS:  # parity of the recomputed uniqueness on the raw structures
        f = frames[s]
        k = [(s, int(i)) for i in f["row"]]
        ok = f["decoded"].astype(bool) & ~f["unreadable"].astype(bool)
        assert (f.loc[ok, "unique"].astype(bool).to_numpy() == np.array([u_raw[False][x] for x, o in zip(k, ok) if o])).all(), s
        if not a.limit:  # pooled uniqueness of a limited frame compares against fewer earlier rows
            assert (f.loc[ok, "unique_pooled"].astype(bool).to_numpy()
                    == np.array([u_raw[True][x] for x, o in zip(k, ok) if o])).all(), s
    mc = mp[mp["cfg"] == cfg]
    if a.variant == "hard":
        HH = {s: load_hard(a.tag, s, cfg) for s in OURS}  # candidate index from the stored selections
        maps = {sel: {(r.seed_set, int(r.row)): (int(r.pool_id), int(HH[r.seed_set][int(r.row)]["sel"][sel]))
                      for r in mc[mc["selector"] == sel].itertuples()} for sel in SELECTORS}
    else:
        def e_atom(q):
            r = rl[q]
            return r["energy_relaxed"] / r["natoms"] if "error" not in r and np.isfinite(r["energy_relaxed"]) else np.inf
        maps = {"residual": {}, "energy": {}}
        for (s_, i_), g in mc.groupby(["seed_set", "row"]):
            g = g.sort_values("cand")
            maps["residual"][(s_, int(i_))] = (int(g["pool_id"].iloc[0]), 0)
            e = [e_atom(int(q)) for q in g["pool_id"]]
            j = int(np.argmin(e)) if np.isfinite(min(e)) else 0
            maps["energy"][(s_, int(i_))] = (int(g["pool_id"].iloc[j]), int(g["cand"].iloc[j]))
    for sel, mpd in maps.items():
        pid = {k: v[0] for k, v in mpd.items()}
        cid = {k: v[1] for k, v in mpd.items()}
        other = [m for s2, m in maps.items() if s2 != sel][0]
        struct = {k: (pool[pid[k]] if k in pid else v) for k, v in dec.items()}
        u_new = uniq(struct)
        od = hd / sel
        od.mkdir(exist_ok=True)
        frames_out = {}
        for s in OURS:
            f = frames[s].copy()
            H = load_hard(a.tag, s, cfg, a.variant)
            f["unique_raw"], f["ordered_raw"] = f["unique"], f["ordered"]
            f["hard_status"] = [H[int(i)]["info"]["status"] if int(i) in H else None for i in f["row"]]
            for c in ("n_candidates", "capped", "worst_site_max_occ", "worst_site_margin", "max_dev", "within_tol",
                      "rounding_naive", "n_orbits", "sym_ok", "ss_status", "d", "max_mult", "n_orderings",
                      "n_mixed_after_rounding", "reason"):
                f[f"hard_{c}"] = [H[int(i)]["info"].get(c) if int(i) in H else None for i in f["row"]]
            f["hard_pool_id"] = [pid.get((s, int(i))) for i in f["row"]]
            f["hard_cand"] = [cid.get((s, int(i))) for i in f["row"]]
            f["hard_occ"] = [H[int(i)]["cands"][cid[(s, int(i))]].get("occ") if (s, int(i)) in pid else None
                             for i in f["row"]]
            f["hard_natoms"] = [len(pool[pid[(s, int(i))]]) if (s, int(i)) in pid else None for i in f["row"]]
            f["hard_residual"] = [H[int(i)]["residuals"][cid[(s, int(i))]] if (s, int(i)) in pid else None
                                  for i in f["row"]]
            f["res_raw"] = [H[int(i)]["res_raw"] if int(i) in H else None for i in f["row"]]
            f["same_as_other_selector"] = [other[(s, int(i))][0] == pid[(s, int(i))] if (s, int(i)) in pid else None
                                           for i in f["row"]]
            for j, i in enumerate(f["row"]):
                k = (s, int(i))
                if k in pid:
                    x = sc.loc[pid[k]]
                    f.loc[f.index[j], ["formula", "valid", "ordered", "charge", "novel", "novel_mp20", "sm_errors",
                                       "n_same_formula_train", "n_same_formula_mp20"]] = [
                        x["formula"], bool(x["valid"]), bool(x["ordered"]), bool(x["charge"]), bool(x["novel"]),
                        bool(x["novel_mp20"]), int(x["sm_errors"]), int(x["n_same_formula_train"]),
                        int(x["n_same_formula_mp20"])]
                    f.loc[f.index[j], "formula_check"] = x["formula"]
                    f.loc[f.index[j], "ehull_relaxed"] = eh[pid[k]]
                    f.loc[f.index[j], "e_drop"] = ((rl[pid[k]]["energy"] - rl[pid[k]]["energy_relaxed"])
                                                   / rl[pid[k]]["natoms"]) if "error" not in rl[pid[k]] else np.nan
                if k in struct:
                    f.loc[f.index[j], "unique"] = u_new[False][k]
                    f.loc[f.index[j], "unique_pooled"] = u_new[True][k]
            f.to_csv(od / f"{s}_{cfg}.csv", index=False)
            frames_out[s] = f
            dz = f["decoded"].astype(bool)
            print(f"{sel} {s} {cfg}: hardened {int((f['hard_status'] == 'hardened').sum())}, ordered "
                  f"{int((dz & f['ordered'].fillna(False).astype(bool)).sum())} (raw "
                  f"{int((dz & f['ordered_raw'].fillna(False).astype(bool)).sum())})", flush=True)
        (od / f"diversity_{cfg}.json").write_text(json.dumps(diversity(frames_out, struct), indent=1))


def diversity(frames, struct):
    """Hits (decoded, valid, ordered, ehull < 0.1, unique, new vs Alex-MP-20 and MP-20) over both seeds: distinct
    reduced formulas, prototypes (StructureMatcher().group_structures(anonymous=True)), atoms per primitive cell;
    for all hits and for the hits from hardened rows."""
    from pymatgen.analysis.structure_matcher import StructureMatcher
    nb = lambda f, c: f[c].fillna(False).astype(bool)
    out = {}
    hits = []
    for s, f in frames.items():
        h = (nb(f, "decoded") & nb(f, "valid") & nb(f, "ordered") & (f["ehull_relaxed"] < 0.1) & nb(f, "unique")
             & nb(f, "novel") & nb(f, "novel_mp20"))
        hits += [((s, int(i)), st == "hardened") for i, st in zip(f.loc[h, "row"], f.loc[h, "hard_status"])]
    for name, sel in (("all", hits), ("from_hardened", [x for x in hits if x[1]])):
        S = [struct[k] for k, _ in sel]
        groups = StructureMatcher().group_structures(S, anonymous=True) if S else []
        na = [len(x.get_primitive_structure(tolerance=0.1)) for x in S]
        out[name] = {"hits": len(S), "distinct_formulas": len({x.composition.reduced_formula for x in S}),
                     "prototypes": len(groups), "atoms_primitive": {int(n): na.count(n) for n in sorted(set(na))}}
    return out


# ---------------------------------------------------------------- relaxcheck (GPU)
def stage_relaxcheck(a):
    import torch
    from pymatgen.entries.computed_entries import ComputedEntry
    assert torch.cuda.is_available() or a.device != "cuda", "no GPU visible"
    od = out_dir(a.tag)
    rng = np.random.default_rng(0)
    per = a.n // len(GENS)
    pick = []
    for g in GENS:  # half from long b13 trajectories (> 200 steps) where available (critic m10)
        rows = pickle.load(open(od / g / "rows.pkl", "rb"))
        ok = [r for r in rows if r["relaxed"] is not None]
        long_ = [r for r in ok if r["steps"] > 200]
        nl = min(len(long_), per // 2)
        sel = list(rng.choice(len(long_), nl, replace=False)) if nl else []
        chosen = [long_[k] for k in sel]
        rest = [r for r in ok if not any(r is c for c in chosen)]
        chosen += [rest[k] for k in rng.choice(len(rest), per - nl, replace=False)]
        pick += [(g, r) for r in chosen]
    ppd = pickle.load(gzip.open(PPD, "rb"))

    def ehull(s, e):
        try:
            return float(ppd.get_e_above_hull(ComputedEntry(s.composition.element_composition, e),
                                              allow_negative=True))
        except Exception:
            return np.nan
    t0 = time.time()
    new = relax([r["s"] for _, r in pick], a.device)
    sec = (time.time() - t0) / len(pick)
    out = []
    for (g, r), (_, e, s) in zip(pick, new):
        out.append(dict(gen=g, idx=r["idx"], N=r["N"], N_stored=r["N_stored"], b13_steps=r["steps"],
                        b13_converged=r["converged"], long=r["steps"] > 200,
                        dE_meV_atom=1000 * (e - r["energy_relaxed"]) / r["natoms"],
                        ehull_b13=ehull(r["relaxed"], r["energy_relaxed"]),
                        ehull_new=ehull(s, e) if s is not None else np.nan))
    df = pd.DataFrame(out)
    df["label_agree"] = (df["ehull_b13"] < 0.1) == (df["ehull_new"] < 0.1)

    def stats(x):
        ad = x["dE_meV_atom"].abs()
        return {"n": len(x), "median_abs_dE_meV_atom": float(ad.median()), "p95_abs_dE_meV_atom": float(ad.quantile(.95)),
                "max_abs_dE_meV_atom": float(ad.max()), "label_agreement": float(x["label_agree"].mean()),
                "nan_new": int(x["ehull_new"].isna().sum())}
    js = {"all": stats(df), "non_primitive": stats(df[df["N_stored"] != df["N"]]),
          "long_trajectory": stats(df[df["long"]]), "by_gen": {g: stats(x) for g, x in df.groupby("gen")},
          "sec_per_structure": sec, "criteria": "median |dE| <= 1 meV/atom, p95 <= 10 meV/atom, label agreement >= 0.97"}
    s = js["all"]
    js["pass"] = bool(s["median_abs_dE_meV_atom"] <= 1 and s["p95_abs_dE_meV_atom"] <= 10 and s["label_agreement"] >= .97)
    sfx = "" if a.n == 300 else f"_n{a.n}"
    df.to_csv(od / f"relaxcheck{sfx}.csv", index=False)
    (od / f"relaxcheck{sfx}.json").write_text(json.dumps(js, indent=1))
    print(json.dumps({k: js[k] for k in ("all", "non_primitive", "long_trajectory", "sec_per_structure", "pass")},
                     indent=1), flush=True)


# ---------------------------------------------------------------- complement and relax2 (G3b)
def skey(s):
    return (tuple(s.atomic_numbers), np.round(s.lattice.matrix, 8).tobytes(), np.round(s.frac_coords, 8).tobytes())


def stage_complement(a):
    """Identify each of the 5,000 structures of n13_full/sets/gen_<g>.pkl in the xtalmet file (exact species,
    lattice and fractional coordinates), assert all are found, keep the complement rows with 2 <= N <= 12.
    The selection cannot be replayed from one default_rng(42) stream: prep_gen_sets.py skips existing files without
    drawing, and its xtalmet sets were written in two runs (2026-10-22 and 2026-11-09)."""
    from joblib import Parallel, delayed
    from ndutils.structures import load_xtalmet
    base = base_of(a.gen)
    X = load_xtalmet(base, XTALMET_DIR)
    S = pickle.load(open(N13 / "sets" / f"gen_{base}.pkl", "rb"))["structures"]
    pool = defaultdict(list)
    for i, x in enumerate(X):
        pool[skey(x)].append(i)
    sel = []
    for k, s in enumerate(S):  # structure by structure; identical duplicates take the next free index
        c = pool.get(skey(s))
        assert c, f"set structure {k} not found in the xtalmet file"
        sel.append(c.pop(0))
    comp = sorted(set(range(len(X))) - set(sel))
    assert len(comp) == len(X) - len(S)
    nn = Parallel(n_jobs=a.n_jobs)(delayed(prim_n)(X[i]) for i in comp)
    rows = [dict(xtalmet_index=i, s=X[i], N=n, N_findprim=nf) for i, (n, nf) in zip(comp, nn) if N_MIN <= n <= N_MAX]
    d = out_dir(a.tag) / base
    d.mkdir(parents=True, exist_ok=True)
    info = {"file_size": len(X), "complement": len(comp), "kept_2_12": len(rows), "identified": len(sel),
            "duplicates_in_file": int(len(X) - len(pool)),
            "by_N": {int(n): int(sum(r["N"] == n for r in rows)) for n in range(N_MIN, N_MAX + 1)}}
    pickle.dump({"info": info, "rows": rows}, open(d / "complement.pkl", "wb"))
    (d / "complement.json").write_text(json.dumps(info, indent=1))
    print(base, json.dumps(info), flush=True)


def stage_extprep(a):
    """External set: draw 5,000 of the file with default_rng(42).choice(n, 5000, replace=False), the rule of
    prep_gen_sets.py for the xtalmet sets (there one generator stream ran over all six models; here a fresh stream
    per file), keep 2 <= N <= 12 and write them as <e>/complement.pkl for relax2 and build."""
    from joblib import Parallel, delayed
    assert a.gen in EXT, f"{a.gen} is not an external set ({list(EXT)})"
    X = load_ext(a.gen)
    sel = np.random.default_rng(42).choice(len(X), min(5000, len(X)), replace=False)
    nn = Parallel(n_jobs=a.n_jobs)(delayed(prim_n)(X[i]) for i in sel)
    rows = [dict(xtalmet_index=int(i), s=X[i], N=n, N_findprim=nf) for i, (n, nf) in zip(sel, nn)
            if N_MIN <= n <= N_MAX]
    d = out_dir(a.tag) / a.gen
    d.mkdir(parents=True, exist_ok=True)
    info = {"file": str(EXT[a.gen]), "file_size": len(X), "selected": int(len(sel)), "kept_2_12": len(rows),
            "selection": "numpy default_rng(42).choice(file_size, 5000, replace=False), file order of draws",
            "by_N": {int(n): int(sum(r["N"] == n for r in rows)) for n in range(N_MIN, N_MAX + 1)}}
    pickle.dump({"info": info, "rows": rows}, open(d / "complement.pkl", "wb"))
    (d / "complement.json").write_text(json.dumps(info, indent=1))
    print(a.gen, json.dumps(info), flush=True)


def stage_relax2(a):
    import torch
    assert torch.cuda.is_available() or a.device != "cuda", "no GPU visible"
    if a.limit and not a.tag:  # a partial chunk file would be skipped by the full run
        sys.exit("relax2 --limit needs a test --tag")
    base = base_of(a.gen)
    d = out_dir(a.tag) / base
    rows = pickle.load(open(d / "complement.pkl", "rb"))["rows"]
    rows = rows[:a.limit] if a.limit else rows
    (d / "relax2").mkdir(exist_ok=True)
    for k, c0 in enumerate(range(0, len(rows), CHUNK)):
        fp = d / "relax2" / f"chunk_{c0:05d}.pkl"
        if k % a.ntasks != a.task or fp.exists():
            continue
        t1 = time.time()
        R = rows[c0:c0 + CHUNK]
        res = relax([r["s"] for r in R], a.device)
        out = [dict(energy=e0, energy_relaxed=e, natoms=len(r["s"]), relaxed=s.as_dict()) if s is not None
               else dict(error="relaxation failed", natoms=len(r["s"])) for r, (e0, e, s) in zip(R, res)]
        pickle.dump({"start": c0, "results": out}, open(fp.with_suffix(".tmp"), "wb"))
        fp.with_suffix(".tmp").rename(fp)
        print(f"  relax2 {base} chunk {c0}: {len(R)} structures, {(time.time() - t1) / len(R):.2f} s/structure, "
              f"failed {sum('error' in o for o in out)}", flush=True)


# ---------------------------------------------------------------- decide
def stage_decide(a):
    """Rule of design 3.3. Relax the second 5,000 of a generator when the half-width of its N-balanced 95% interval
    (union hits) exceeds 4 points or any N cell (2..12) has fewer than 20 samples. Without g1_analysis.csv only the
    count criterion is evaluated."""
    od = out_dir(a.tag)
    dec = {}
    for g in GENS:
        c = json.loads((od / g / "counts.json").read_text())
        small = {n: v for n, v in c["by_N"].items() if v < 20}
        r = {"by_N": c["by_N"], "cells_below_20": small}
        f = od / g / "g1_analysis.csv"
        if f.exists():
            df = pd.read_csv(f)
            rng, reps = np.random.default_rng(0), []
            strata = [df.loc[df["N"] == n, "hit_union"].to_numpy(float) for n in range(N_MIN, N_MAX + 1)]
            strata = [x for x in strata if len(x)]
            for x in strata:
                reps.append(x[rng.integers(0, len(x), (10000, len(x)))].mean(1))
            bal = np.mean(reps, axis=0)
            lo, hi = np.percentile(bal, [2.5, 97.5])
            r.update(rate_bal=float(np.mean([x.mean() for x in strata])), ci95=[float(lo), float(hi)],
                     half_width=float((hi - lo) / 2))
        r["trigger"] = bool(small) or r.get("half_width", 0) > 0.04
        dec[g] = r
    (od / "decision.json").write_text(json.dumps(dec, indent=1))
    trig = [g for g in GENS if dec[g]["trigger"]]
    (od / "decision_trigger.txt").write_text(" ".join(trig) + "\n")
    print("triggered:", trig, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["build", "score", "unique", "merge", "ours", "relaxcheck", "complement",
                                      "relax2", "decide", "extprep", "harden", "hscore", "hrelax", "hmerge"])
    ap.add_argument("--gen")
    ap.add_argument("--cfg", choices=["search", "retr"])
    ap.add_argument("--limit", type=int)
    ap.add_argument("--tag", default="")
    ap.add_argument("--n-jobs", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 4)))
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--task", type=int, default=0)
    ap.add_argument("--ntasks", type=int, default=1)
    ap.add_argument("--variant", choices=["hard", "ss"], default="hard", help="harden..hmerge: site hardening or "
                    "solid-solution orderings (latent/l3/gen<tag>/<variant>/)")
    ap.add_argument("--decode", default="final", help="ours: decoded set results_<s>_<decode>_<cfg> (final, pure)")
    a = ap.parse_args()
    t0 = time.time()
    globals()[f"stage_{a.stage}"](a)
    print(f"{a.stage} {a.gen or a.cfg or ''} done ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
