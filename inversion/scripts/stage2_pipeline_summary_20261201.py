"""Final decoder with the stage-2 solver (B1 eval, B2 held-out types, B1-long) against the final search run, into one
JSON, with the pre-registered adoption rule (DESIGN_solver.md §6.3, §6.5, §7).

Inputs (relative to $XTALDIST_INV, default inversion/results/raw):
  --b1 stage2_solver/results_eval_s2         B1 records (<cell>/records.jsonl, <cell>/s2_starts.jsonl)
  --ref-eval final_cc/results_eval_search    final search run on the 950 evaluation rows (609/950)
  --b2 stage2_solver/results_heldout_s2      B2 records
  --ref-heldout final_cc/results_heldout_search
  --b1-long stage2_solver/results_eval_s2_long   B1 rows that timed out, rerun with --timeout_s 3600 (optional)
  eval_sets/ht/ht_rows.csv                   unseen / rare groups of the held-out rows
Success and failure categories: diagnostics/failure_modes/failure_modes.py (category == "success").
Reported per run: success rate (Wilson 95 %), by N, by origin (mp- / Alexandria), failure categories, rows gained and
lost against the reference with the exact McNemar test (all rows; rows that time out in neither run; by origin),
wall-clock per row, solver timings and counts per candidate (errors, fallbacks, n_free0 bypasses, species fallbacks,
the effect of the energy tie-break on --exact_stop), and the offline selector comparison on s2_starts.jsonl
(true candidate: fraction whose selected start is an exact fit, L-inf < 1e-3, under R>mace, lowest residual and lowest
energy).
Adoption rule (pre-registered 2026-11-30): adopt only if (1) B1 gains more rows than it loses against the reference on
the 950 evaluation rows with McNemar p < 0.05, and (2) the B2 unseen-type success count is not lower than the
reference's (44/252). Evaluated only when B1 and B2 cover every row of their reference.

Usage (orb_env, CPU):
  XTALDIST_INV=<run dir> python scripts/stage2_pipeline_summary_20261201.py --out results/20261201/stage2_pipeline_summary.json
"""
import argparse
import glob
import json
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
INV = Path(os.environ.get("XTALDIST_INV", HERE / "results" / "raw"))
sys.path.insert(0, str(HERE / "diagnostics" / "failure_modes"))
sys.path.insert(0, str(HERE / "stage2_solver" / "gm_code"))
from failure_modes import CATS, category  # noqa: E402
from ablation_analysis import mcnemar_p  # noqa: E402

N_BINS = [(2, 4), (5, 8), (9, 12), (13, 16), (17, 20)]
EXACT = 1e-3


def wilson(k, n, z=1.96):
    if n == 0:
        return [None, None]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [float(c - h), float(c + h)]


def load(d, name="records.jsonl"):
    out = {}
    for f in sorted(glob.glob(str(INV / d / "*" / name))):
        for l in open(f):
            if l.strip():
                r = json.loads(l)
                out[r["row"]] = r
    return out


def load_lines(d, name):
    out = []
    for f in sorted(glob.glob(str(INV / d / "*" / name))):
        out += [json.loads(l) for l in open(f) if l.strip()]
    return out


def rate(flags):
    k, n = int(sum(flags)), len(flags)
    return {"k": k, "n": n, "rate": k / n if n else None, "ci95": wilson(k, n)}


def n_of(r):
    return int(r.get("true_n") or 0)


def describe(R, rows):
    succ = {k: category(R[k]) == "success" for k in rows}
    out = {"all": rate([succ[k] for k in rows]),
           "categories": dict(Counter(category(R[k]) for k in rows)),
           "by_N": {f"{lo}-{hi}": rate([succ[k] for k in rows if lo <= n_of(R[k]) <= hi]) for lo, hi in N_BINS},
           "by_origin": {o: rate([succ[k] for k in rows if str(R[k].get("material_id", "")).startswith("mp-") == (o == "mp")])
                         for o in ("mp", "alex")},
           "wall_s_mean": float(np.mean([R[k].get("wall_s", 0) for k in rows])) if rows else None,
           "candidates_fitted_mean": float(np.mean([len(R[k].get("recon") or []) for k in rows])) if rows else None}
    return out, succ


def paired(a, b, rows, R1, R0):
    def mc(rs):
        g = sum(1 for k in rs if a[k] and not b[k])
        l = sum(1 for k in rs if b[k] and not a[k])
        return {"rows": len(rs), "new": int(sum(a[k] for k in rs)), "ref": int(sum(b[k] for k in rs)),
                "gained": g, "lost": l, "p": mcnemar_p(g, l)}
    nt = [k for k in rows if not R1[k].get("timeout") and not R0[k].get("timeout")]
    mp_ = [k for k in rows if str(R0[k].get("material_id", "")).startswith("mp-")]
    return {"all": mc(rows), "no_timeout_either": mc(nt), "mp": mc(mp_), "alex": mc([k for k in rows if k not in set(mp_)]),
            "gained_rows": sorted(int(k) for k in rows if a[k] and not b[k]),
            "lost_rows": sorted(int(k) for k in rows if b[k] and not a[k])}


def s2_stats(R, rows, starts):
    cands = [c.get("s2") for k in rows for c in (R[k].get("recon") or []) if c.get("s2") is not None]
    s = {"candidates": len(cands), "errors": sum(bool(c.get("error")) for c in cands),
         "fallback": dict(Counter(c.get("fallback") for c in cands if c.get("fallback"))),
         "n_free0": sum(c.get("s2_skipped") == "n_free0" for c in cands),
         "species_fallback": sum(bool(c.get("species_fallback")) for c in cands),
         "tie_break_lost_exact": sum(1 for c in cands if c.get("min_linf") is not None and c["min_linf"] < EXACT
                                     and (c.get("sel_linf") or 1) >= EXACT),
         "selected_exact": sum(1 for c in cands if c.get("sel_linf") is not None and c["sel_linf"] < EXACT)}
    for t in ("t_starts_s", "t_mace_s", "t_polish_s", "t_compile_s"):
        v = [c.get(t) or 0 for c in cands]
        s[t + "_mean_per_candidate"] = float(np.mean(v)) if v else None
        s[t + "_total"] = float(np.sum(v))
    s["error_examples"] = [c["error"] for c in cands if c.get("error")][:5]
    # offline selector comparison on the true candidate
    tc = [x for x in starts if x.get("is_true")]
    sel = {"R>mace": 0, "lowest_resid": 0, "lowest_e": 0, "any": 0}
    for x in tc:
        st = [y for y in x["starts"] if y.get("resid_l2") is not None]
        if not st:
            continue
        rmin = min(y["resid_l2"] for y in st)
        pick = {"R>mace": min((y for y in st if y["resid_l2"] <= rmin + 1e-3), key=lambda y: y["e"]),
                "lowest_resid": min(st, key=lambda y: y["resid_l2"]), "lowest_e": min(st, key=lambda y: y["e"])}
        for k, y in pick.items():
            sel[k] += int(y["linf"] < EXACT)
        sel["any"] += int(any(y["linf"] < EXACT for y in st))
    s["true_candidate_selectors_exact"] = {"candidates": len(tc), **sel}
    return s


def run(name, new, ref, rows_filter=None):
    R1, R0 = load(new), load(ref)
    rows = sorted(k for k in R0 if (rows_filter is None or k in rows_filter))
    present = [k for k in rows if k in R1]
    d1, s1 = describe(R1, present)
    d0, s0 = describe(R0, present)
    out = {"dir": new, "ref": ref, "rows_ref": len(rows), "rows_present": len(present), "complete": len(present) == len(rows),
           "new": d1, "ref_same_rows": d0, "paired": paired(s1, s0, present, R1, R0),
           "s2": s2_stats(R1, present, [x for x in load_lines(new, "s2_starts.jsonl") if x["row"] in set(present)])}
    return out, R1, R0, s1, s0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--b1", default="stage2_solver/results_eval_s2")
    ap.add_argument("--ref-eval", default="final_cc/results_eval_search")
    ap.add_argument("--b2", default="stage2_solver/results_heldout_s2")
    ap.add_argument("--ref-heldout", default="final_cc/results_heldout_search")
    ap.add_argument("--b1-long", default="stage2_solver/results_eval_s2_long")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    out_p = Path(args.out)
    if out_p.exists() and not args.force:
        raise FileExistsError(out_p)
    res = {"inputs": {**vars(args), "XTALDIST_INV": str(INV)}, "categories": CATS}
    if glob.glob(str(INV / args.b1 / "*" / "records.jsonl")):
        res["B1"], R1, R0, s1, s0 = run("B1", args.b1, args.ref_eval)
        if glob.glob(str(INV / args.b1_long / "*" / "records.jsonl")):
            L = load(args.b1_long)
            merged = {k: (L[k] if k in L else R1[k]) for k in R1}
            sm = {k: category(merged[k]) == "success" for k in R1}
            within = {k: sm[k] and merged[k].get("wall_s", 0) <= 900 for k in R1}
            res["B1_long"] = {"rows_rerun": len(L), "rerun_success": sum(category(L[k]) == "success" for k in L),
                              "merged": rate([sm[k] for k in R1]), "merged_within_900s": rate([within[k] for k in R1]),
                              "paired_vs_ref": paired(sm, s0, sorted(R1), merged, R0)}
    ht = pd.read_csv(INV / "eval_sets/ht/ht_rows.csv").set_index("row")
    if glob.glob(str(INV / args.b2 / "*" / "records.jsonl")):
        res["B2"] = {}
        for g in ("unseen", "rare"):
            rows = set(int(k) for k in ht.index[ht["group"] == g])
            res["B2"][g], *_ = run("B2", args.b2, args.ref_heldout, rows)
    rule = {"condition_1": None, "condition_2": None, "adopt": None, "evaluable": False}
    if "B1" in res and "B2" in res and res["B1"]["complete"] and res["B2"]["unseen"]["complete"]:
        p = res["B1"]["paired"]["all"]
        u = res["B2"]["unseen"]
        rule.update(evaluable=True, condition_1=bool(p["gained"] > p["lost"] and p["p"] < 0.05),
                    condition_2=bool(u["new"]["all"]["k"] >= u["ref_same_rows"]["all"]["k"]),
                    b1=p, b2_unseen_new=u["new"]["all"], b2_unseen_ref=u["ref_same_rows"]["all"])
        rule["adopt"] = rule["condition_1"] and rule["condition_2"]
    res["adoption_rule"] = rule
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=1, default=float))
    print(f"wrote {out_p}")
    for k in ("B1",):
        if k in res:
            x = res[k]
            print(f"{k}: {x['new']['all']['k']}/{x['rows_present']} (ref {x['ref_same_rows']['all']['k']}), "
                  f"+{x['paired']['all']['gained']}/-{x['paired']['all']['lost']} p={x['paired']['all']['p']:.3g}, "
                  f"s2 errors {x['s2']['errors']}, complete {x['complete']}")
    if "B2" in res:
        for g, x in res["B2"].items():
            print(f"B2 {g}: {x['new']['all']['k']}/{x['rows_present']} (ref {x['ref_same_rows']['all']['k']}), "
                  f"s2 errors {x['s2']['errors']}")
    print("adoption rule:", {k: v for k, v in rule.items() if k in ("evaluable", "condition_1", "condition_2", "adopt")})


if __name__ == "__main__":
    main()
