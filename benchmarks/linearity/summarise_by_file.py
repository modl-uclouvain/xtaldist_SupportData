"""Median linearity deviation at x = 0.5 per raw result file and path family.

Unlike extract_linearity_tables.py, result files are not merged under aliases,
so two runs of the same representation stay distinguishable. E11 is restricted
to scope == "single_element", as in the paper.

Usage (xtaldist_env):
  python summarise_by_file.py <E_linearity dir> [--out linearity_medians_by_file.csv]
Output columns: task, file, rep, family, median_0.5, p95_0.5, delta_col, n_paths, n_parents, mtime
"""

from __future__ import annotations

import argparse
import datetime as dt
from pathlib import Path

import pandas as pd

TASKS = [("E9", "task_e9_strain", "e9_strain"),
         ("E10", "task_e10_displacement", "e10_displacement"),
         ("E11", "task_e11ext_chemistry", "e11ext_chemistry")]
MODE_NAMES = {"hydro": "strain_hydro", "hydrostatic": "strain_hydro",
              "uniaxial": "strain_uniaxial", "shear": "strain_shear"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("base", type=Path)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    out = args.out or args.base / "results" / "linearity_medians_by_file.csv"

    rows = []
    for task, task_dir, prefix in TASKS:
        for f in sorted((args.base / task_dir / "results").glob(f"{prefix}_results*.csv")):
            df = pd.read_csv(f)
            if task == "E11" and "scope" in df.columns:
                df = df[df["scope"] == "single_element"]
            # same rule as extract_linearity_tables._delta_col
            col = "delta_total" if "delta_total" in df.columns else [c for c in df.columns if c.startswith("delta_")][0]
            mid = df[df["x"] == 0.5]
            if task == "E9":
                groups = [(MODE_NAMES.get(m, m), g) for m, g in mid.groupby("mode")]
            else:
                groups = [("displacement" if task == "E10" else "chem_single_element", mid)]
            rep = f.stem.replace(f"{prefix}_results", "").lstrip("_") or "default"
            for family, g in groups:
                rows.append({
                    "task": task, "file": f.name, "rep": rep, "family": family,
                    "median_0.5": g[col].median(), "p95_0.5": g[col].quantile(0.95), "delta_col": col,
                    "n_paths": g["path_id"].nunique(), "n_parents": g["parent_id"].nunique(),
                    "mtime": dt.datetime.fromtimestamp(f.stat().st_mtime).strftime("%Y-%m-%d"),
                })
            print(f"{f.name}: {len(groups)} families", flush=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"wrote {out} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
