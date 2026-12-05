"""Numbers for the supplementary midpoint section (2026-11-27), into one JSON.

M1 (decoder-independent): morph paths between the 50 interpolation pairs (xtaldist_inv/midpoint/m1/), from
m1_summary.json (median deviations of R_ext(morph(t)) from the linear interpolation x_lin(t), stretch) and m1_dev.csv
(per pair and t: image space group at symprec 0.1, path image nearest to x_lin(t)).
M2 (final decoder, retrieval): decoding of R_ext(morph(t)), analysis/m2pf.csv written by mid_analyse.py
(--cfgs m2pf, job 17180946). Interior rows exclude morph images that the decoder's StructureMatcher matches to an
endpoint (img_is_A / img_is_B), for which a match with morph(t) is not informative.
Run outputs are read from $XTALDIST_INV (default inversion/results/raw, which holds the inputs listed above).
Usage: python scripts/midpoint_summary_20261127.py results/20261127/midpoint_summary.json
"""
import json
import os
import sys
from pathlib import Path

import pandas as pd

INV = Path(os.environ.get("XTALDIST_INV", Path(__file__).resolve().parents[1] / "results" / "raw"))  # run outputs
MID = INV / "midpoint"


def main():
    m1 = json.loads((MID / "m1" / "m1_summary.json").read_text())
    dev = pd.read_csv(MID / "m1" / "m1_dev.csv")
    out = {"M1": {"n_pairs": m1["n_pairs"],
                  "stretch_median": {k: m1["stretch"]["stretch"][k]["50%"] for k in ("polymorph", "substitution")},
                  "rms_disp_median": {k: m1["stretch"]["rms_disp"][k]["50%"] for k in ("polymorph", "substitution")},
                  "z_all_t05": {k: m1["median_dev"][f"{k}|0.5"]["z_all"] for k in ("polymorph", "substitution")},
                  "z_geolat_t05": {k: m1["median_dev"][f"{k}|0.5"]["z_geolat"] for k in ("polymorph", "substitution")}}}
    for k, g in dev.groupby("kind"):
        out["M1"][k] = {"images": len(g), "p1_or_pm1_symprec_0.1": int(g["sg_0.1"].isin([1, 2]).sum()),
                        "nearest_is_A_t025": int(((g.t == 0.25) & (g.s_all == 0.0)).sum()),
                        "nearest_is_B_t075": int(((g.t == 0.75) & (g.s_all == 1.0)).sum()),
                        "nearest_is_endpoint_t05": int(((g.t == 0.5) & g.s_all.isin([0.0, 1.0])).sum()),
                        "nearest_d_t05_median": float(g.loc[g.t == 0.5, "d_all"].median())}
    a = pd.read_csv(MID / "analysis" / "m2pf.csv")
    a["interior"] = ~(a.img_is_A.astype(bool) | a.img_is_B.astype(bool))
    m2 = {}
    for k, g in a.groupby("kind"):
        i = g[g.interior]
        m2[k] = {"rows": len(g), "decoded": int(g.decoded.astype(bool).sum()), "interior": len(i),
                 "interior_match_img": int(i.match_img.astype(bool).sum()),
                 "interior_loose_img": int(i.loose_img.astype(bool).sum()),
                 "interior_match_endpoint": int((i.match_A.astype(bool) | i.match_B.astype(bool)).sum()),
                 "exact_geometry": int((g.best_recon_amd < 1e-3).sum()), "p1_or_pm1": int(g.p1.astype(bool).sum()),
                 "valid": int(g.valid.astype(bool).sum()), "ordered": int(g.ordered.astype(bool).sum())}
    p = a[a.kind == "polymorph"]
    m2["polymorph"].update({"relaxed": int(p.dE_relax.notna().sum()), "dE_relax_median": float(p.dE_relax.median()),
                            "dE_relax_le_0.005": int((p.dE_relax <= 0.005).sum()),
                            "img_dE_sp_median_by_t": {str(t): float(v) for t, v in p.groupby("t").img_dE_sp.median().items()},
                            "img_dE_relax_median": float(p.img_dE_relax.median())})
    out["M2_final"] = m2
    Path(sys.argv[1]).write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
