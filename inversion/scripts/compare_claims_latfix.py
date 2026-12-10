"""Evaluate every claim whose data file is one of the inversion summaries on an alternative copy of those files.
Usage: python inversion/scripts/compare_claims_latfix.py <dir with the five summaries> [--all]
Prints claims whose value differs (all claims with --all): id, status, printed, registered value, new value."""
import json, sys, tomllib
from pathlib import Path
REPO = Path(__file__).resolve().parents[2]
FILES = {"inversion/results/20261127/final_inversion_summary.json": "final_inversion_summary.json",
         "inversion/results/20261127/summary_final_search_nodup.json": "summary_final_search_nodup.json",
         "inversion/results/20261127/summary_final_retr_nodup.json": "summary_final_retr_nodup.json",
         "inversion/results/20261127/heldout_summary.json": "heldout_summary.json",
         "inversion/results/20261201/stage2_pipeline_summary.json": "stage2_pipeline_summary.json"}
new_dir = Path(sys.argv[1])
C = tomllib.load(open(REPO / "reproducibility/claims.toml", "rb"))["claim"]
cache, n, diff = {}, 0, []
for c in C:
    if c["data"] not in FILES:
        continue
    n += 1
    for k, p in (("old", REPO / c["data"]), ("new", new_dir / FILES[c["data"]])):
        if p not in cache:
            cache[p] = json.loads(p.read_text())
    try:
        o = eval(c["extract"], {"d": cache[REPO / c["data"]]})
        v = eval(c["extract"], {"d": cache[new_dir / FILES[c["data"]]]})
    except Exception as e:  # noqa: BLE001
        diff.append((c, "ERR", repr(e)[:60])); continue
    if "--all" in sys.argv or o != v:
        diff.append((c, o, v))
print(f"{n} claims on the five summaries, {len(diff)} differ")
for c, o, v in diff:
    f = lambda x: f"{x:.6g}" if isinstance(x, float) else str(x)[:40]
    print(f"{c['id']:42s} {c['status']:12s} printed={c.get('printed',''):>10s}  old={f(o):>12s}  new={f(v):>12s}")
