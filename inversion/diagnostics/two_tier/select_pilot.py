"""S1 pilot row selection (COMPUTE_PLAN_20261121.md, 2026-11-23, approved).

A row is affected by two-tier stopping when its geometry loop ended on a candidate with residual
in [EXACT, EARLY) (the first fit below EARLY was not exact); every other row runs the same
candidates under S1 (the coordinate search is seeded) and keeps its outcome.
Pilot: all affected "stopped" rows, 40 affected successes (harm control) and 40 affected
coordinate failures, random with seed 0.

Usage: python select_pilot.py <run_dir> <out_dir>
  writes <out_dir>/test_s1pilot_N{NN}.npy (sorted rows per N) and <out_dir>/pilot_rows.json
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "failure_modes"))
from failure_modes import category  # noqa: E402

EXACT, EARLY = 1e-3, 0.06
N_CTRL = 40


def stop_residual(r):
    rec = sorted(r.get("recon") or [], key=lambda x: x["rank"])
    return rec[-1]["amd_error"] if rec else None


def main(run_dir, out_dir):
    run_dir, out_dir = Path(run_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=False)
    rows = []
    for f in sorted(run_dir.glob("N*/records.jsonl")):
        rows += [json.loads(line) for line in open(f) if line.strip()]
    aff = [r for r in rows if (s := stop_residual(r)) is not None and EXACT <= s < EARLY]
    by_cat = {}
    for r in aff:
        by_cat.setdefault(category(r), []).append(r)
    rng = np.random.default_rng(0)
    pick = lambda lst, k: [lst[i] for i in sorted(rng.choice(len(lst), min(k, len(lst)), replace=False))]
    groups = {"stopped": by_cat.get("stopped", []),
              "success_ctrl": pick(by_cat.get("success", []), N_CTRL),
              "coords": pick(by_cat.get("coords", []), N_CTRL)}
    sel = {g: [{"row": r["row"], "n": r["true_n"]} for r in lst] for g, lst in groups.items()}
    per_n = {}
    for lst in sel.values():
        for x in lst:
            per_n.setdefault(x["n"], []).append(x["row"])
    for n, rr in per_n.items():
        np.save(out_dir / f"test_s1pilot_N{n:02d}.npy", np.array(sorted(rr), dtype=np.int64))
    meta = {"run_dir": str(run_dir), "n_rows": len(rows), "n_affected": len(aff),
            "affected_by_category": {k: len(v) for k, v in sorted(by_cat.items())},
            "groups": sel, "n_per_N": {n: len(v) for n, v in sorted(per_n.items())}}
    (out_dir / "pilot_rows.json").write_text(json.dumps(meta, indent=1))
    print({k: meta[k] for k in ("n_rows", "n_affected", "affected_by_category", "n_per_N")},
          {g: len(v) for g, v in sel.items()})


if __name__ == "__main__":
    main(*sys.argv[1:])
