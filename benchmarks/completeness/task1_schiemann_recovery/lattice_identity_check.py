"""Score lattice recovery by lattice identity instead of the AMD residual.

For each row of a run_task1.py results CSV, the true and recovered Niggli
parameters are turned into lattices and tested with pymatgen
Lattice.find_mapping (same lattice up to rotation and change of basis) at a
tight and a loose tolerance. Writes <csv stem>_identity.csv and a summary JSON
cross-tabulating identity against the residual and the Niggli-parameter error.

Usage (xtaldist_env):
  python lattice_identity_check.py <task1_results.csv> [--n-jobs 32] [--limit N]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from pymatgen.core import Lattice

TOLS = {"tight": (1e-5, 1e-3), "loose": (1e-2, 0.5)}  # (ltol fractional, angle_tol degrees)
P = ["a", "b", "c", "alpha", "beta", "gamma"]


def identity(row: dict) -> dict:
    out = {"material_id": row["material_id"]}
    try:
        lt = Lattice.from_parameters(*[row[f"true_{p}"] for p in P])
        lr = Lattice.from_parameters(*[row[f"rec_{p}"] for p in P])
        for name, (ltol, atol) in TOLS.items():
            out[f"same_{name}"] = lr.find_mapping(lt, ltol=ltol, atol=atol) is not None
    except Exception as exc:  # noqa: BLE001
        out["error"] = f"{type(exc).__name__}: {exc}"
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", type=Path)
    ap.add_argument("--n-jobs", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    df = pd.read_csv(args.csv).drop_duplicates("material_id")
    if args.limit:
        df = df.head(args.limit)
    ok = df.failure_stage.fillna("").astype(str).eq("")
    rows = df[ok].to_dict("records")
    res = pd.DataFrame(Parallel(n_jobs=args.n_jobs, batch_size=256)(delayed(identity)(r) for r in rows))
    m = df.merge(res, on="material_id", how="left")
    for name in TOLS:
        m[f"same_{name}"] = m[f"same_{name}"].fillna(False).astype(bool)
    m.to_csv(args.csv.with_name(args.csv.stem + "_identity.csv"), index=False)

    def count(mask):
        return int(mask.sum())

    summary = {
        "csv": str(args.csv), "n_rows": len(df), "n_failed_stage": count(~ok),
        "k_seed": sorted(df.k_amd.dropna().unique().astype(int).tolist()),
        "tolerances": {k: {"ltol": v[0], "angle_tol_deg": v[1]} for k, v in TOLS.items()},
        "same_tight": count(m.same_tight), "same_loose": count(m.same_loose),
        "residual_lt_1e-2": count(m.residual < 1e-2), "residual_lt_1e-6": count(m.residual < 1e-6),
        "niggli_err_lt_1e-2": count(m.niggli_error < 1e-2),
        "residual_lt_1e-2_and_not_same_loose": count((m.residual < 1e-2) & ~m.same_loose),
        "same_tight_and_residual_ge_1e-6": count(m.same_tight & ~(m.residual < 1e-6)),
        "same_loose_and_niggli_err_ge_1e-2": count(m.same_loose & ~(m.niggli_error < 1e-2)),
        "not_same_loose_by_system": m[~m.same_loose].crystal_system.value_counts().to_dict(),
        "anisotropy_median_same": float(m[m.same_loose].anisotropy_ratio.median()),
        "anisotropy_median_not_same": float(m[~m.same_loose].anisotropy_ratio.median()) if (~m.same_loose).any() else None,
    }
    out = args.csv.with_name(args.csv.stem + "_identity_summary.json")
    out.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
