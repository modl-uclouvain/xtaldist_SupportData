"""Centred 95% half-sample intervals for the N1 null-variant TNovD scores.

b1_nulls_v2.py stored raw 5-95% percentiles of the half-sample replicates; replicates are
computed on n/2 structures and are biased relative to the full-sample value, so the raw range
need not contain it. As in b11b_tnovd_uncertainty_ref.py, the interval here is
point + [2.5, 97.5] percentiles of (replicate - replicate mean).
Reads data/n1_null_scores_v2/{gen}.json (point) and {gen}_boot_*.json (replicates);
writes data/n1_tnovd_nulls_v2_lc_ci95.json.
"""
import json
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parent / "data"
SRC = DATA / "n1_null_scores_v2"
VARIANTS = ["gnn", "comp", "amd"]

out = {"protocol": "half-sampling without replacement (200 replicates, n/2), "
                   "CI = point + centred replicate percentiles [2.5, 97.5]",
       "source": str(SRC.relative_to(DATA.parent)), "generators": {}}
for point_file in sorted(SRC.glob("xtalmet_*.json")):
    if "_boot_" in point_file.name:
        continue
    gen = point_file.stem
    boots = sorted(SRC.glob(f"{gen}_boot_*.json"))
    reps = {v: [] for v in VARIANTS}
    for b in boots:
        part = json.loads(b.read_text())
        for v in VARIANTS:
            reps[v] += part[v]
    point = json.loads(point_file.read_text())
    row = {}
    for v in VARIANTS:
        r = np.asarray(reps[v])
        p = float(point[v]["total"])
        d = r - r.mean()
        row[v] = {"point": p, "n_replicates": int(r.size),
                  "ci95": [p + float(np.percentile(d, 2.5)), p + float(np.percentile(d, 97.5))],
                  "replicate_mean": float(r.mean())}
    out["generators"][gen] = row
(DATA / "n1_tnovd_nulls_v2_lc_ci95.json").write_text(json.dumps(out, indent=2))
for g, row in out["generators"].items():
    print(g, "  ".join(f"{v} {row[v]['point']:.4f} [{row[v]['ci95'][0]:.4f},{row[v]['ci95'][1]:.4f}] "
                          f"n={row[v]['n_replicates']}" for v in VARIANTS))
