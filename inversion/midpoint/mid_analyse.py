"""Analysis of the midpoint pilot decodes (M2 and M3), one table per configuration.

Rows: the 150 (pair, t) rows of m2/m2_rows.csv (60 polymorph + 90 substitution, t = 0.25 / 0.5 / 0.75).
Configurations (results directories as written by jobs/recon.sh and m3_project.py):
  m2p  M2 (i)  R_ext(morph(t)), plain final decoder + retrieval + --lattice_fixes       target = R_ext(image)
  m2o  M2 (ii) same, image's own (N, SG, Wyckoff) injected (oracle symmetry)            target = R_ext(image)
  m3a  M3 a    x_lin(t) with the lattice block of R_ext(morph(t)) (lattice surgery)     target = x_lin(t)
  m3b  M3 b    x_lin(t), lattice_params = metric-geodesic cell (morph(t) cell)          target = x_lin(t)
  m3c  M3 c    b + candidate SGs (realised common subgroups, morph SG, P-1, P1)         target = x_lin(t)
  m3d  M3 d    c + seeds from morph(t), morph(t +- 1/8) symmetrised per candidate SG    target = x_lin(t)
  m3e  M3 e    projection (m3_project.py; start with the lowest final distance)         target = x_lin(t)
Per row and configuration: decoded (a selected structure exists), failure (lattice_not_recovered / timeout / none),
decoder geometric residual (best_recon_amd), SG (spglib 0.01 / 0.1), P1/P-1 flag, validity (l2_analyse.min_dist_ok),
StructureMatcher match (decoder settings: primitive_cell, scale=False, attempt_supercell) with morph(t) (the M2
image), with A and with B, loose match with morph(t) (ltol 0.3, stol 0.5, angle 10), framework match with A and B,
re-encoded R_ext(decoded) minus target per block (common.block_dev: L-inf raw and L2 standardised), and also the
distance of R_ext(decoded) to x_lin(t) for M2 rows (z_all_xlin). The geometric-best candidate (geobest) is
matched against morph(t) as well. img_is_A / img_is_B: morph(t) itself matches A / B (decoder matcher).
--mace (GPU): MACE-MP-0b3 energies (l2_analyse.mace_energy: single point and FIRE relaxation with cell filter) of
the selected structures of polymorph rows, of morph(t) and of the endpoints; dE = E - ((1 - t) E_A + t E_B) with
relaxed endpoint energies.
Outputs: midpoint/analysis/<cfg>.csv, midpoint/analysis/summary.csv (+ printed).
Run (orb_env): python mid_analyse.py [--cfgs m2p,m2o,...] [--mace --device cuda]
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
import warnings
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "latent")]
import common as C  # noqa: E402

warnings.filterwarnings("ignore")
CFGS = {"m2p": ("m2/res_plain", "img"), "m2o": ("m2/res_orc", "img"), "m3a": ("m3/res_a", "xlin"),
        "m3b": ("m3/res_b", "xlin"), "m3c": ("m3/res_c", "xlin"), "m3d": ("m3/res_d", "xlin"),
        "m3e": ("m3/proj", "xlin"),
        # final decoder (--lattice_fixes --cell_check_either, 2026-11-27), morph images, retrieval
        "m2pf": ("m2/res_plain_final", "img")}
OUT = HERE / "analysis"


def load_decodes(cfg, root):
    """{row: dict(record=..., sel=path or None, geo=path or None)}"""
    from l2_analyse import read_cif  # noqa: F401
    d = {}
    res = root / CFGS[cfg][0]
    if cfg == "m3e":
        fp = res / "proj.jsonl"
        if not fp.exists():
            return d
        pr = pd.DataFrame([json.loads(l) for l in open(fp)])
        for r, g in pr.groupby("row"):
            b = g.sort_values("final_z_all").iloc[0]
            d[int(r)] = dict(record=b.to_dict(), sel=res / "cif" / f"row{int(r)}_{b.start}.cif", geo=None)
        return d
    for fp in res.glob("*/records.jsonl"):
        for line in open(fp):
            if line.strip():
                rec = json.loads(line)
                cdir = fp.parent / "cifs"
                sel, geo = cdir / f"row{rec['row']}_best.cif", cdir / f"row{rec['row']}_geobest.cif"
                d[int(rec["row"])] = dict(record=rec, sel=sel if sel.exists() else None,
                                          geo=geo if geo.exists() else None)
    return d


def main():
    from pymatgen.analysis.structure_matcher import FrameworkComparator, StructureMatcher
    from pymatgen.core import Structure
    from l2_analyse import mace_energy, min_dist_ok, read_cif
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfgs", default=",".join(CFGS))
    ap.add_argument("--root", default=str(HERE), help="midpoint dir (or midpoint/test for the test runs)")
    ap.add_argument("--mace", action="store_true")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out-tag", default="", help="suffix of the summary file (e.g. _final)")
    args = ap.parse_args()
    root = Path(args.root)
    OUT.mkdir(exist_ok=True)
    tag = ("" if root == HERE else "_" + root.name) + args.out_tag
    meta = pd.read_csv(HERE / "m2" / "m2_rows.csv")
    images = {k: Structure.from_dict(v) for k, v in pickle.load(open(HERE / "m2" / "images.pkl", "rb")).items()}
    with h5py.File(HERE / "m2" / "m2_cache.h5", "r") as f:
        x_img = f["r_vector"][:].astype(float)
    x_lin = np.load(HERE / "m3" / "xlin.npy")
    ends = {}
    for _, m in meta.drop_duplicates(["kind", "pair"]).iterrows():
        p = pickle.load(open(HERE / "m1" / "pairs" / f"{m.kind}_{int(m.pair)}.pkl", "rb"))
        ends[(m.kind, int(m.pair))] = (Structure.from_dict(p["images"][0.0]), Structure.from_dict(p["images"][1.0]))
    sm = StructureMatcher(primitive_cell=True, scale=False, attempt_supercell=True)
    sml = StructureMatcher(primitive_cell=True, scale=False, attempt_supercell=True, ltol=0.3, stol=0.5, angle_tol=10)
    fw = StructureMatcher(primitive_cell=True, scale=True, attempt_supercell=True, comparator=FrameworkComparator())

    def safe(fn, *a):
        try:
            return fn(*a)
        except Exception:
            return None

    img_ends = {int(m.row): (bool(safe(sm.fit, ends[(m.kind, int(m.pair))][0], images[int(m.row)])),
                             bool(safe(sm.fit, ends[(m.kind, int(m.pair))][1], images[int(m.row)])))
                for _, m in meta.iterrows()}  # morph(t) itself matches A / B (then match_img is not informative)
    summary = []
    e_ref = None
    for cfg in args.cfgs.split(","):
        dec = load_decodes(cfg, root)
        rows = []
        for _, m in meta.iterrows():
            r = int(m.row)
            A, B = ends[(m.kind, int(m.pair))]
            o = dict(cfg=cfg, row=r, kind=m.kind, pair=int(m.pair), t=m.t, sg_A=m.sg_A, sg_B=m.sg_B,
                     sg_img=m.sg_img_0p1, run=r in dec, img_is_A=img_ends[r][0], img_is_B=img_ends[r][1])
            if r not in dec:
                rows.append(o)
                continue
            rec, sel = dec[r]["record"], dec[r]["sel"]
            o["failure"] = ("lattice_not_recovered" if rec.get("lattice_not_recovered") else
                            "timeout" if rec.get("timeout") else None if sel is not None else "no_structure")
            o["best_recon_amd"] = rec.get("best_recon_amd")
            o["true_pair_in_25"] = rec.get("true_pair_in_25")
            o["decoded"] = sel is not None
            s = safe(read_cif, sel) if sel is not None else None
            if s is None and sel is not None and cfg == "m3e":
                s = safe(Structure.from_file, sel)
            if s is not None:
                o["sg_001"], o["sg_01"] = C.sg_of(s, 0.01), C.sg_of(s, 0.1)
                o["p1"] = o["sg_01"] in (1, 2)
                o["ordered"] = s.is_ordered
                o["valid"] = safe(min_dist_ok, s)
                o["match_img"] = safe(sm.fit, images[r], s)
                o["loose_img"] = safe(sml.fit, images[r], s)
                o["match_A"], o["match_B"] = safe(sm.fit, A, s), safe(sm.fit, B, s)
                o["framework_A"], o["framework_B"] = safe(fw.fit, A, s), safe(fw.fit, B, s)
                xr = safe(C.rvec, s)
                if xr is not None:
                    tgt = x_img[r] if CFGS[cfg][1] == "img" else x_lin[r]
                    o.update(C.block_dev(xr, tgt))
                    o["z_all_xlin"] = C.block_dev(xr, x_lin[r])["z_all"]
                o["_s"] = s
            g = dec[r]["geo"]
            gs = safe(read_cif, g) if g is not None else None
            if gs is not None:
                o["geo_match_img"] = safe(sm.fit, images[r], gs)
                o["geo_framework_img"] = safe(fw.fit, images[r], gs)
            rows.append(o)
        df = pd.DataFrame(rows)
        if args.mace and "_s" in df:
            pol = (df.kind == "polymorph").to_numpy()
            ss = [df["_s"].iloc[i] if pol[i] and isinstance(df["_s"].iloc[i], Structure) else None
                  for i in range(len(df))]
            e = mace_energy(ss, args.device)
            df["E_sp"], df["E_relax"] = [x[0] for x in e], [x[1] for x in e]
            if e_ref is None:
                pm = meta[meta.kind == "polymorph"]
                keys = sorted({(k, int(p)) for k, p in zip(pm.kind, pm.pair)})
                ee = mace_energy([s for k in keys for s in ends[k]], args.device)
                ei = mace_energy([images[int(r)] for r in pm.row], args.device)
                e_ref = {"ends": {k: (ee[2 * j][1], ee[2 * j + 1][1]) for j, k in enumerate(keys)},
                         "img": {int(r): ei[j] for j, r in enumerate(pm.row)}}
            for i, rr in df.iterrows():
                if rr.kind != "polymorph":
                    continue
                ea, eb = e_ref["ends"][(rr.kind, rr.pair)]
                line = (1 - rr.t) * ea + rr.t * eb
                df.loc[i, "E_line"] = line
                df.loc[i, "dE_relax"] = rr.get("E_relax", np.nan) - line
                df.loc[i, "dE_sp"] = rr.get("E_sp", np.nan) - line
                df.loc[i, "img_dE_sp"] = e_ref["img"][rr.row][0] - line
                df.loc[i, "img_dE_relax"] = e_ref["img"][rr.row][1] - line
        df.drop(columns=["_s"], errors="ignore").to_csv(OUT / f"{cfg}{tag}.csv", index=False)
        for (kind, t), g in df.groupby(["kind", "t"]):
            ok = g[g.get("decoded", pd.Series(False, index=g.index)).fillna(False).astype(bool)]
            agg = dict(cfg=cfg, kind=kind, t=t, rows=len(g), run=int(g.run.sum()), decoded=len(ok))
            agg["img_is_endpoint"] = int((g.img_is_A | g.img_is_B).sum())
            for c in ("match_img", "loose_img", "geo_match_img", "match_A", "match_B", "framework_A", "framework_B",
                      "valid", "p1"):
                if c in g:
                    agg[c] = int(g[c].fillna(False).astype(bool).sum())
            for c in ("z_all", "z_geo", "z_chem", "z_lat", "linf_geo", "linf_lat", "best_recon_amd", "dE_sp", "dE_relax", "img_dE_sp",
                      "img_dE_relax"):
                if c in ok and ok[c].notna().any():
                    agg[f"med_{c}"] = float(ok[c].median())
            summary.append(agg)
    sm_df = pd.DataFrame(summary)
    sm_df.to_csv(OUT / f"summary{tag}.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 40):
        print(sm_df.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
