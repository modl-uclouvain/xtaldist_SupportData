"""T3 analysis: decoded fraction of the generated crystals, by generator, structure-type status and N.

Reads t3_generated/data/t3_rows.csv (row table of t3_build.py select) and <results>/<gen>_NXX/records.jsonl of the
two recon runs (search = no retrieval, retr = retrieval). Each row gets the failure category of
xtaldist-dev/inversion/diagnostics/failure_modes/failure_modes.py (category()); 'success' = StructureMatcher match of
the best reconstruction with the generated structure. Rows not yet in records.jsonl are counted as 'missing'.
Writes <out>.json and prints tables. Usage (any env with pandas):
  python t3_generated/t3_analyse.py [--data t3_generated/data] [--suffix ''] [--out t3_generated/t3_summary.json]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "xtaldist-dev/inversion/diagnostics/failure_modes"))
from failure_modes import CATS, category  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=HERE / "data")
    ap.add_argument("--suffix", default="", help="'test' for the debug runs")
    ap.add_argument("--out", type=Path, default=HERE / "t3_summary.json")
    args = ap.parse_args()
    rows = pd.read_csv(args.data / "t3_rows.csv")
    out = {}
    for run in ("search", "retr"):
        cat = {}
        for fp in (HERE / f"results_{run}{args.suffix}").glob("*/records.jsonl"):
            for line in open(fp):
                if line.strip():
                    r = json.loads(line)
                    cat[r["row"]] = category(r)
        rows[run] = rows.row.map(cat).fillna("missing")
    rows["Nbin"] = pd.cut(rows.N, [1, 6, 12, 20], labels=["2-6", "7-12", "13-20"])
    done = rows[(rows.search != "missing") & (rows.retr != "missing")]
    print(f"rows {len(rows)}, decoded in both runs {len(done)}")
    for run in ("search", "retr"):
        s = done[run] == "success"
        res = {
            "overall": float(s.mean()),
            "overall_lattice_recovered": float(s[done.lattice_recovered].mean()),
            "by_gen": done.assign(s=s).groupby("gen").s.mean().to_dict(),
            "by_type_seen": done.assign(s=s).groupby("type_seen").s.agg(["mean", "size"]).to_dict(),
            "by_Nbin": done.assign(s=s).groupby("Nbin", observed=True).s.mean().to_dict(),
            "by_gen_type_seen": {f"{g}|{t}": v for (g, t), v in
                                 done.assign(s=s).groupby(["gen", "type_seen"]).s.mean().items()},
            "categories": done[run].value_counts().reindex(CATS + ["missing"], fill_value=0).to_dict(),
        }
        out[run] = res
        print(f"\n== {run}: success {res['overall']:.3f} (lattice recovered only: "
              f"{res['overall_lattice_recovered']:.3f})")
        print(done.assign(s=s).pivot_table(index="gen", columns="type_seen", values="s",
                                           aggfunc=["mean", "size"]).round(3).to_string())
        print(done.assign(s=s).groupby("Nbin", observed=True).s.mean().round(3).to_string())
        print(done[run].value_counts().to_string())
    out["n_rows"], out["n_done"] = len(rows), len(done)
    args.out.write_text(json.dumps(out, indent=1, default=str))
    rows.drop(columns=["Nbin"]).to_csv(args.out.with_suffix(".rows.csv"), index=False)


if __name__ == "__main__":
    main()
