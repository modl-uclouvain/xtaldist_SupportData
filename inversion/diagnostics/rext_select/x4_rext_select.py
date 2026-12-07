"""X4 (COMPUTE_PLAN_20261121.md, approved 2026-11-24): offline check of selection by distance to the
input R_ext (k = 50, k_lat = 50, MatterVial-PCA40 chemistry, NMF-30 composition, Gaussian block).

For every row of the given runs whose selected structure (row*_best.cif) is not the true Wyckoff
candidate and whose true candidate was chemistry-evaluated (row*_truecand.cif), featurise both CIFs
and compare their distance to the cached input R_ext of that row. Correctness labels come from the
StructureMatcher results stored in the record (best_match, true_candidate_match).
Distances (all on the vector [log s, geo/s, chem, log a_lat, lat/a_lat, comp, gauss]):
  cheb   : L-infinity over all coordinates (R ground cost)
  block  : sqrt(sum over blocks of block L-infinity^2), scale terms with mu = 1
  geo, chem : block L-infinity of the geometric and chemical blocks alone (diagnostic)
Also checks that featurising the true structure reproduces the cached vector.

Run (orb_env, PYTHONPATH=xtaldist-dev/src):  python x4_rext_select.py <cache.h5> <parquet> <out.json> <run_dir>...
"""
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from pymatgen.core import Structure

from xtaldist.embeddings import Embedding
from xtaldist.representation import structure_to_rep_late_fusion

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "failure_modes"))
from failure_modes import category  # noqa: E402

K, KL = 50, 50
BLOCKS = {"geo": slice(1, 1 + K), "chem": slice(1 + K, 1 + 2 * K), "lat": slice(2 + 2 * K, 2 + 2 * K + KL),
          "comp": slice(2 + 2 * K + KL, 2 + 2 * K + KL + 30), "gauss": slice(2 + 2 * K + KL + 30, None)}
SCALES = [0, 1 + 2 * K]


def rvec(s):
    rep = structure_to_rep_late_fusion(
        s, k=K, k_lat=KL, embedding=Embedding("mattervial_pca"), embedding_composition=Embedding("mattervial_nmf"),
        embedding_composition_kwargs={"nmf_dim": 30}, geo_multiplicity_average=True, with_metadata=False,
        chem_sort_by_embedding=False)
    return rep.vector()


def dists(a, b):
    a, b = np.asarray(a, float).copy(), np.asarray(b, float).copy()
    a[SCALES], b[SCALES] = np.log(a[SCALES]), np.log(b[SCALES])
    d = np.abs(a - b)
    blk = {k: float(d[s].max()) for k, s in BLOCKS.items()}
    return {"cheb": float(d.max()),
            "block": float(np.sqrt(sum(v ** 2 for v in blk.values()) + sum(d[i] ** 2 for i in SCALES))),
            "geo": blk["geo"], "chem": blk["chem"]}


def main(cache, parquet, out, *runs):
    if Path(out).exists():
        raise FileExistsError(out)
    f = h5py.File(cache, "r")
    gt_df = pd.read_parquet(parquet, columns=["positions", "cell", "atomic_numbers"])
    gt_df = gt_df[gt_df["atomic_numbers"].apply(len) >= 2].reset_index(drop=True)  # as eval_pipeline_pruned.py
    res = {"runs": runs, "rows": [], "validation": []}
    seen = set()
    for run in runs:
        for rf in sorted(Path(run).glob("N*/records.jsonl")):
            for line in open(rf):
                if not line.strip():
                    continue
                r = json.loads(line)
                cif_b, cif_t = rf.parent / "cifs" / f"row{r['row']}_best.cif", rf.parent / "cifs" / f"row{r['row']}_truecand.cif"
                if r.get("timeout") or not cif_b.exists() or not cif_t.exists():
                    continue
                if not np.isfinite(r.get("true_recon_chem", np.inf)):
                    continue
                target = f["r_vector"][r["row"]]
                if len(res["validation"]) < 5 and r["row"] not in seen:
                    g = gt_df.iloc[r["row"]]
                    s = Structure(np.vstack(g["cell"]), [int(z) for z in g["atomic_numbers"]], np.vstack(g["positions"]),
                                  coords_are_cartesian=True)
                    res["validation"].append({"row": r["row"], **dists(rvec(s), target)})
                seen.add(r["row"])
                db = dists(rvec(Structure.from_file(cif_b)), target)
                dt = dists(rvec(Structure.from_file(cif_t)), target)
                res["rows"].append({
                    "run": str(run), "row": r["row"], "n": r["true_n"], "category": category(r),
                    "best_ok": bool((r.get("best_match") or {}).get("sm_match")),
                    "true_ok": bool((r.get("true_candidate_match") or {}).get("sm_match")),
                    "best_geo_res": r["best_recon_amd"], "true_geo_res": r["true_recon_amd"],
                    "best_chem_loss": r["best_recon_chem"], "true_chem_loss": r["true_recon_chem"],
                    "best": db, "true": dt})
                print(r["row"], category(r), "best", {k: round(v, 4) for k, v in db.items()},
                      "true", {k: round(v, 4) for k, v in dt.items()}, flush=True)
    # summary over rows where exactly one of the two structures matches the reference structure
    summ = {}
    for kind in ("cheb", "block", "geo", "chem"):
        dec = [x for x in res["rows"] if x["best_ok"] != x["true_ok"]]
        right = sum(1 for x in dec if (x["true"][kind] < x["best"][kind]) == x["true_ok"])
        summ[kind] = {"decisive_rows": len(dec), "rext_picks_matching": right}
    res["summary"] = summ
    Path(out).write_text(json.dumps(res, indent=1))
    print(json.dumps({"validation": res["validation"], "summary": summ}, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])
