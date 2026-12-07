"""Effect of the 2026-12-07 lattice recovery (recover_lattice of G.-M. Rignanese, volume from R) on the decoder's
evaluation set (950 rows), for the three reported configurations: search (64.1 %), retrieval (80.2 %) and the stage-2
solver (74.0 %). Each configuration's original records are kept for every row except the rows rerun with the new
cached cell; the rerun records replace them. Control rows (cell unchanged) are rerun under the same setup and must
reproduce their original outcome; the script fails otherwise.

Inputs (relative to $XTALDIST_INV, default inversion/results/raw):
  final_cc/results_eval_{search,retr}, stage2_solver/results_eval_s2          original records
  latfix_20261207/results_eval_{search,retr,s2}                               rerun records
  latfix_20261207/lattice_scored.csv                                          recomputed cells scored against the
                                                                              true primitive lattice (score_and_select.py)
  latfix_20261207/rows/rerun_rows.json                                        {"changed": [...], "control": [...]}
Success and failure categories: diagnostics/failure_modes/failure_modes.py.
Usage (orb_env, CPU): XTALDIST_INV=<run dir> python scripts/latfix_summary_20261207.py --out results/20261207/latfix_summary.json
"""
import argparse
import glob
import json
import os
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parents[1]
INV = Path(os.environ.get("XTALDIST_INV", HERE / "results" / "raw"))
sys.path.insert(0, str(HERE / "diagnostics" / "failure_modes"))
from failure_modes import category  # noqa: E402

CONFIGS = {"search": ("final_cc/results_eval_search", "latfix_20261207/results_eval_search", 609),
           "retr": ("final_cc/results_eval_retr", "latfix_20261207/results_eval_retr", 762),
           "s2": ("stage2_solver/results_eval_s2", "latfix_20261207/results_eval_s2", 703)}


def load(d):
    return {r["row"]: r for f in sorted(glob.glob(str(INV / d / "*" / "records.jsonl")))
            for r in map(json.loads, filter(str.strip, open(f)))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out_p = Path(args.out)
    if out_p.exists():
        raise FileExistsError(out_p)
    sel = json.load(open(INV / "latfix_20261207/rows/rerun_rows.json"))
    changed, control = sel["changed"], sel["control"]
    lat = pd.read_csv(INV / "latfix_20261207/lattice_scored.csv").set_index("row")
    res = {"inputs": {"XTALDIST_INV": str(INV), "configs": CONFIGS, "changed_rows": changed, "control_rows": control},
           "lattice": {"rows": len(lat), "old_recovered": int(lat.old_ok.sum()), "new_recovered": int(lat.new_ok.sum()),
                       "old_true_cell": int(lat.old_true.sum()), "new_true_cell": int(lat.new_true.sum()),
                       "rows_changed": len(changed)}}
    for name, (orig_d, new_d, expect) in CONFIGS.items():
        O, N = load(orig_d), load(new_d)
        assert len(O) == 950, (name, len(O))
        if expect is not None:
            assert sum(category(r) == "success" for r in O.values()) == expect, name
        missing = [k for k in changed + control if k not in N]
        assert not missing, (name, "rows not rerun", missing)
        ctrl = {k: (category(O[k]), category(N[k])) for k in control}
        bad = {k: v for k, v in ctrl.items() if v[0] != v[1]}
        assert not bad, (name, "control rows changed outcome", bad)
        merged = {k: (N[k] if k in set(changed) else O[k]) for k in O}
        before = sum(category(r) == "success" for r in O.values())
        after = sum(category(r) == "success" for r in merged.values())
        res[name] = {"before": {"success": before, "rate": before / 950,
                                "categories": dict(Counter(category(r) for r in O.values()))},
                     "after": {"success": after, "rate": after / 950,
                               "categories": dict(Counter(category(r) for r in merged.values()))},
                     "changed_rows": {str(k): {"before": category(O[k]), "after": category(N[k]),
                                               "c_over_a": float(lat.loc[k, "c_over_a"]),
                                               "new_true_cell": bool(lat.loc[k, "new_true"])} for k in changed},
                     "control_rows_identical": len(ctrl)}
        print(f"{name}: {before}/950 ({100 * before / 950:.1f}%) -> {after}/950 ({100 * after / 950:.1f}%)")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(out_p, "w"), indent=1)


if __name__ == "__main__":
    main()
