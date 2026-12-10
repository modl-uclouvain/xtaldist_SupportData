"""Per-crystal-system summary of a lattice-recovery run scored by lattice identity (2026-12-09).

Input: <run dir>/task1_results_identity.csv (run_task1.py, then lattice_identity_check.py). For each crystal system
and in total: rows, identical (loose; tight), residual < 1e-2, different lattice with residual < 1e-6 ("shares the
stored information": same 50 lattice lengths and, with --volume runs, the same volume), not converged (no failure
stage, not identical, residual >= 1e-6), failed stage, mean and median residual, minimum a_max/a_min of the
different-lattice cells, median time per structure. Writes <run dir>/identity_by_system.json.
Usage (xtaldist_env): python summarise_identity_20261209.py <run dir>
"""
import json
import sys
from pathlib import Path

import pandas as pd

d = Path(sys.argv[1])
df = pd.read_csv(d / "task1_results_identity.csv")
fs = df["failure_stage"].fillna("")
df["shares"] = (fs == "") & ~df["same_loose"] & (df["residual"] < 1e-6)
df["not_converged"] = (fs == "") & ~df["same_loose"] & ~(df["residual"] < 1e-6)
df["failed"] = fs != ""


def block(g):
    return {"rows": len(g), "identical_loose": int(g["same_loose"].sum()), "identical_tight": int(g["same_tight"].sum()),
            "residual_lt_1e-2": int((g["residual"] < 1e-2).sum()), "shares_stored": int(g["shares"].sum()),
            "not_converged": int(g["not_converged"].sum()), "failed_stage": int(g["failed"].sum()),
            "residual_mean": float(g["residual"].mean()), "residual_median": float(g["residual"].median()),
            "shares_anisotropy_min": float(g.loc[g["shares"], "anisotropy_ratio"].min()) if g["shares"].any() else None,
            "time_median_s": float(g["time_s"].median()) if "time_s" in g else None,
            "not_converged_residual_min": float(g.loc[g["not_converged"], "residual"].min()) if g["not_converged"].any() else None,
            "not_converged_residual_max": float(g.loc[g["not_converged"], "residual"].max()) if g["not_converged"].any() else None}


out = {"run": d.name, "by_system": {s: block(g) for s, g in df.groupby("crystal_system")}, "total": block(df)}
out["total"]["identical_loose_pct"] = 100 * out["total"]["identical_loose"] / out["total"]["rows"]
(d / "identity_by_system.json").write_text(json.dumps(out, indent=1))
for s, b in list(out["by_system"].items()) + [("Total", out["total"])]:
    print(f"{s:13s} identical {b['identical_loose']} ({b['identical_tight']})  res<1e-2 {b['residual_lt_1e-2']}  shares "
          f"{b['shares_stored']}  not conv {b['not_converged']}  mean {b['residual_mean']:.1e} median {b['residual_median']:.1e}")
print("time median", out["total"]["time_median_s"], "anisotropy min", out["total"]["shares_anisotropy_min"])
