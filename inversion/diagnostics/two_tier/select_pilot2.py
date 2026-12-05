"""Second pilot rows (COMPUTE_PLAN_20261121.md, approved 2026-11-24): the 157 rows of the S1 pilot
plus every timeout row of the k = 50 reference run. Writes per-N index files.

Run:  python select_pilot2.py <ref_run_dir> <pilot_rows.json> <out_dir>
"""
import json
import sys
from pathlib import Path

import numpy as np


def main(ref_dir, rows_json, out_dir):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=False)
    groups = {g: [it["row"] for it in items] for g, items in json.load(open(rows_json))["groups"].items()}
    n_of = {}
    timeouts = []
    for f in sorted(Path(ref_dir).glob("N*/records.jsonl")):
        for line in open(f):
            if line.strip():
                r = json.loads(line)
                n_of[r["row"]] = r["true_n"]
                if r.get("timeout"):
                    timeouts.append(r["row"])
    groups["timeout"] = sorted(timeouts)
    rows = sorted({r for g in groups.values() for r in g})
    for n in sorted({n_of[r] for r in rows}):
        np.save(out / f"test_s1bpilot_N{n:02d}.npy", np.array([r for r in rows if n_of[r] == n], dtype=np.int64))
    json.dump({"ref_run": str(ref_dir), "groups": groups, "n_rows": len(rows)}, open(out / "pilot_rows.json", "w"), indent=1)
    print({g: len(v) for g, v in groups.items()}, "total", len(rows))


if __name__ == "__main__":
    main(*sys.argv[1:])
