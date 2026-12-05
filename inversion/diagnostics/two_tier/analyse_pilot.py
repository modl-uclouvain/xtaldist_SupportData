"""S1 pilot analysis (COMPUTE_PLAN_20261121.md): per-row comparison of the S1 pilot against the k = 50
reference run (same rows, same cached stages), by pilot group. Also simulates S1b (extend by K, no
refit) on the geometry trace of the pilot records: a gain is kept by S1b if the exact hit lies within
K ranks of the trigger rank.

Run:  python analyse_pilot.py <ref_run_dir> <pilot_run_dir> <pilot_rows.json> <out.json>
"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "failure_modes"))
from failure_modes import category  # noqa: E402


def load(run):
    out = {}
    for f in sorted(Path(run).glob("N*/records.jsonl")):
        for line in open(f):
            if line.strip():
                r = json.loads(line)
                out[r["row"]] = r
    return out


def main(ref_dir, pilot_dir, rows_json, out):
    if Path(out).exists():
        raise FileExistsError(out)
    ref, pil = load(ref_dir), load(pilot_dir)
    groups = json.load(open(rows_json))["groups"]
    res = {"groups": {}, "rows": []}
    for g, items in groups.items():
        done = [it["row"] for it in items if it["row"] in pil]
        trans = Counter()
        tb, ta, gained, lost = [], [], [], []
        paths = Counter()
        for row in done:
            a, b = category(ref[row]), category(pil[row])
            trans[f"{a}->{b}"] += 1
            tb.append(ref[row].get("wall_s", np.nan)); ta.append(pil[row].get("wall_s", np.nan))
            tt = pil[row].get("two_tier") or {}
            path = ("exact" if tt.get("exact_rank") else "refit" if tt.get("refined_rank")
                    else "deadline" if tt.get("deadline_hit") else "none" if tt else "no_trigger")
            paths[path] += 1
            rec = {"row": row, "n": pil[row]["true_n"], "group": g, "ref": a, "pilot": b,
                   "wall_ref": tb[-1], "wall_pilot": ta[-1], "path": path, "two_tier": tt or None}
            if a != "success" and b == "success":
                gained.append(row)
                rec["s1b_dist"] = (tt.get("exact_rank") - tt.get("trigger_rank")) if tt.get("exact_rank") else None
            if a == "success" and b != "success":
                lost.append(row)
            res["rows"].append(rec)
        tb, ta = np.array(tb, float), np.array(ta, float)
        res["groups"][g] = {"n_planned": len(items), "n_done": len(done), "gained": len(gained),
                            "lost": len(lost), "transitions": dict(trans), "paths": dict(paths),
                            "wall_ref_median": float(np.nanmedian(tb)), "wall_pilot_median": float(np.nanmedian(ta)),
                            "wall_ref_sum_h": float(np.nansum(tb) / 3600), "wall_pilot_sum_h": float(np.nansum(ta) / 3600)}
    gains = [r for r in res["rows"] if r["ref"] != "success" and r["pilot"] == "success"]
    res["gain_paths"] = dict(Counter(r["path"] for r in gains))
    res["s1b_kept_by_K"] = {K: sum(1 for r in gains if r.get("s1b_dist") is not None and r["s1b_dist"] <= K)
                            for K in (1, 2, 3, 5, 10)}
    res["n_gains"] = len(gains)
    Path(out).write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "rows"}, indent=1))
    for r in gains + [r for r in res["rows"] if r["ref"] == "success" and r["pilot"] != "success"]:
        tt = r["two_tier"] or {}
        print(f'{r["group"]:12s} row {r["row"]:6d} N{r["n"]:2d} {r["ref"]:>8s}->{r["pilot"]:8s} '
              f'{r["wall_ref"]:6.0f}->{r["wall_pilot"]:6.0f}s path={r["path"]:8s} trig={tt.get("trigger_rank")} '
              f'exact={tt.get("exact_rank")} refit={tt.get("refined_rank")}')


if __name__ == "__main__":
    main(*sys.argv[1:])
