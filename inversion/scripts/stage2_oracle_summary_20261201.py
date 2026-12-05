"""Oracle comparison of the stage-2 solver (G.-M. Rignanese) and our coordinate search, into one JSON
(DESIGN_solver.md §6.1, §6.2, §7). True space group and Wyckoff assignment are given in every configuration.

Inputs (<root> = $XTALDIST_INV/stage2_solver, default inversion/results/raw/stage2_solver; tag = test suffix):
  rows/<set><rows_tag>.csv                 row sets (rows.py): origin (mp- / Alexandria), N, free coordinates
  oracle/<set>_<config>_ours<tag>.jsonl    our fit, O-A1..3 (u252) and O-C1..2 (g304) (oracle_ours.py)
  oracle/<set>_<config><tag>.jsonl         solver, S-A1..4 (u252) and S-C0..2 (g304) (oracle_polish.py)
  gm_code/heldout_ablation.jsonl           his shipped results (port check of S-C0)
Definitions.
  Matchers  default = ours (ltol 0.2, stol 0.3, angle 5, attempt_supercell); strict = his MATCH (0.05, 0.1, 2);
            *_fw = framework (species ignored). Ground truth first.
  Ours      wide = decoder budget, x10 = ten times; sel = lowest-MSE minimum (the decoder's choice), any = any minimum;
            exact = polish from the true free parameters in the decoder cell (O-A1).
  Solver    variants Wr (our Wyckoff-space polish against R_ext), P1g (his all-coordinate polish against his geo_R of
            the true structure), relax (MACE-relaxed start, no polish). Rules are his selectors (ablation_analysis.py,
            vendored, unchanged) on a per-variant view of the starts (rfit = rfit_rext for Wr, rfit_geo for P1g;
            rfit_polish = Wr resid_l2 or P1g residual, or the relaxed start's residual for "relax"; iso = match of the
            variant; iso_stage2 = match of the relaxed start). Full matches of Wr with transport species are taken after the decoder's chemistry stage. Rows with
            no free parameter take the match of the fixed geometry for every rule; rows with no valid start count as
            failures. Primary rule R>mace (tie 1e-3).
  Free coordinates  u252 = free parameters of our Wyckoff database for the true assignment (n_free); g304 = his
            free_dof (heldout_cells.csv). Bins are his BINS (<=4, 5-6, 7-8, 9-10, 11-14, >=15); N bins his N_BINS.
  Statistics  Wilson 95 % intervals, exact two-sided McNemar on discordant rows (his mcnemar_p).

Usage (orb_env, CPU):
  XTALDIST_INV=<run dir> python scripts/stage2_oracle_summary_20261201.py --out results/20261201/stage2_oracle_summary.json
  [--tag _t3 --rows-tag ""]  (tests: --tag selects the output files, --rows-tag the row csv)
"""
import argparse
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
INV = Path(os.environ.get("XTALDIST_INV", HERE / "results" / "raw"))
GM = HERE / "stage2_solver" / "gm_code"
sys.path.insert(0, str(GM))
import ablation_analysis as AA  # noqa: E402  (his selectors, mcnemar_p, BINS; vendored verbatim)

N_BINS = [(2, 4), (5, 8), (9, 12), (13, 16), (17, 20)]
MATCHERS = ("default", "strict", "default_fw", "strict_fw")
RULES = ("oracle", "mace", "mace1.2", "maceE0.05", "R", "R-all", "R>mace", "mace>R")
BIN_RULES = ("oracle", "mace1.2", "R", "R>mace")
SOLVER = {"u252": {"S-A1": "transport", "S-A2": "true", "S-A3": "true", "S-A4": "transport"},
          "g304": {"S-C0": "gm", "S-C1": "true", "S-C2": "true"}}
OURS = {"u252": ("O-A1", "O-A2", "O-A3"), "g304": ("O-C1", "O-C2")}
OURS_KEYS = {"default": "sm", "strict": "sm_strict", "default_fw": "fw", "strict_fw": "fw_strict"}
EXACT_KEYS = {"default": "polish_sm_match", "strict": "polish_sm_match_strict", "default_fw": "polish_fw",
              "strict_fw": "polish_fw_strict"}


def wilson(k, n, z=1.96):
    if n == 0:
        return [None, None]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [float(c - h), float(c + h)]


def stats(flags):
    k, n = int(sum(flags)), len(flags)
    return {"k": k, "n": n, "rate": k / n if n else None, "ci95": wilson(k, n)}


def bin_of(v, bins):
    for lo, hi in bins:
        if lo <= v <= hi:
            return f"{lo}-{hi}" if hi < 999 else f">={lo}"
    return None


def split_stats(rows, flags, meta):
    """Overall, by N, by free coordinates, by origin."""
    out = {"all": stats([flags.get(r, 0) for r in rows])}
    for name, key, bins in (("by_N", "N", N_BINS), ("by_dof", "dof", [(lo, hi) for lo, hi, _ in AA.BINS])):
        d = {}
        for r in rows:
            b = bin_of(meta[r][key], bins)
            d.setdefault(b, []).append(flags.get(r, 0))
        out[name] = {b: stats(v) for b, v in d.items()}
    out["by_origin"] = {o: stats([flags.get(r, 0) for r in rows if meta[r]["origin"] == o]) for o in ("mp", "alex")}
    return out


def mcnemar(a, b, rows):
    # a row without a record (input error, no valid start) counts as a failure for that method
    a = {r: a.get(r, 0) for r in rows}
    b = {r: b.get(r, 0) for r in rows}
    g = sum(1 for r in rows if a[r] and not b[r])
    l = sum(1 for r in rows if b[r] and not a[r])
    return {"rows": len(rows), "a": int(sum(a[r] for r in rows)), "b": int(sum(b[r] for r in rows)),
            "a_only": g, "b_only": l, "p": AA.mcnemar_p(g, l)}


def paired(a, b, rows, meta):
    out = {"all": mcnemar(a, b, rows)}
    out["by_origin"] = {o: mcnemar(a, b, [r for r in rows if meta[r]["origin"] == o]) for o in ("mp", "alex")}
    bins = [(lo, hi) for lo, hi, _ in AA.BINS]
    out["by_dof"] = {}
    for r in rows:
        out["by_dof"].setdefault(bin_of(meta[r]["dof"], bins), []).append(r)
    out["by_dof"] = {k: mcnemar(a, b, v) for k, v in out["by_dof"].items()}
    out["dof_le4"] = mcnemar(a, b, [r for r in rows if meta[r]["dof"] <= 4])
    out["dof_gt4"] = mcnemar(a, b, [r for r in rows if meta[r]["dof"] > 4])
    return out


def load(p):
    out = {}
    if p.exists():
        for l in open(p):
            if l.strip():
                r = json.loads(l)
                out[int(r["row"])] = r
    return out


def start_flag(s, variant, m, species):
    if variant == "relax":
        return int((s.get("match_relax") or {}).get(m, 0))
    v = s.get(variant)
    if not v:
        return 0
    if variant == "Wr" and species == "transport" and not m.endswith("_fw"):
        return int((v.get("chem_match") or {}).get(m, 0))
    return int((v.get("match") or {}).get(m, 0))


def view(rec, variant, m, species):
    out = []
    for s in rec["starts"]:
        if not s.get("valid") or s.get("e") is None:
            out.append({"valid": 0, "e": None, "rfit_polish": None})
            continue
        v = s.get(variant) or {}
        rfit = s.get("rfit_geo" if variant == "P1g" or species == "gm" else "rfit_rext", s.get("rfit"))
        if variant == "relax":  # no polish: the residual of the relaxed start takes the place of the polish residual
            resid = rfit
        else:
            resid = v.get("rfit_polish") if variant == "P1g" else v.get("resid_l2")
        if rfit is None:
            resid = None
        out.append({"valid": 1, "e": s["e"], "dmin": s.get("dmin"), "rfit": rfit, "rfit_polish": resid,
                    "iso": start_flag(s, variant, m, species), "iso_stage2": start_flag(s, "relax", m, species)})
    return out


def solver_flags(rec, variant, m, species, tie=None):
    """{rule: 0/1} of one row-config."""
    if rec is None:
        return {k: 0 for k in RULES}
    if rec.get("s2_skipped") == "n_free0":
        fx = rec.get("fixed") or {}
        key = "chem_match" if species == "transport" and not m.endswith("_fw") else "match"
        f = int((fx.get(key) or {}).get(m, 0))
        return {k: f for k in RULES}
    if species == "gm" and m == "his":
        st = rec["starts"]
    else:
        st = view(rec, variant, m, species)
    old = AA.TIE
    if tie is not None:
        AA.TIE = tie
    try:
        sel = AA.selectors({"starts": st, "e_true": rec.get("e_true")})
    finally:
        AA.TIE = old
    return {k: int((sel or {}).get(k, 0)) for k in RULES}


def ours_flag(rec, budget, kind, m):
    if rec is None:
        return 0
    if budget == "exact":
        return int(bool((rec.get("exact") or {}).get(EXACT_KEYS[m])))
    return int(bool((rec.get(budget) or {}).get(f"{kind}_{OURS_KEYS[m]}")))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--root", default=str(INV / "stage2_solver"))
    ap.add_argument("--tag", default="")
    ap.add_argument("--rows-tag", default="")
    ap.add_argument("--force", action="store_true", help="overwrite --out")
    args = ap.parse_args()
    out_p = Path(args.out)
    if out_p.exists() and not args.force:
        raise FileExistsError(out_p)
    root = Path(args.root)
    gm_dof = {int(r["row_id"]): int(r["free_dof"]) for r in csv.DictReader(open(GM / "heldout_cells.csv"))}
    res = {"inputs": {"root": str(root), "tag": args.tag, "rows_tag": args.rows_tag}, "rows": {}, "ours": {},
           "solver": {}, "comparisons": {}, "tie_sensitivity": {}, "counts": {}, "compute": {}}
    F = {}  # (config, method key, matcher) -> {row: flag}
    META = {}
    for st in ("u252", "g304"):
        p = root / "rows" / f"{st}{args.rows_tag}.csv"
        if not p.exists():
            continue
        meta = {}
        for r in csv.DictReader(open(p)):
            row = int(r["row"])
            if r.get("error"):  # kept in the denominator as a failure (rows with an input error), 2026-12-01
                dof = gm_dof.get(row, int(r["free_dof"] or 0)) if st == "g304" else int(r["n_free"] or 0)
                meta[row] = {"N": int(r["N"] or 0), "dof": dof,
                             "origin": r["origin"], "sg_ok": r["sg_ok"], "error": True}
                continue
            dof = gm_dof.get(row, int(r["free_dof"])) if st == "g304" else int(r["n_free"])
            meta[row] = {"N": int(r["N"]), "dof": dof, "origin": r["origin"], "sg_ok": r["sg_ok"]}
        META[st] = meta
        res["rows"][st] = {"n": len(meta), "origin_mp": sum(m["origin"] == "mp" for m in meta.values()),
                           "dof_le4": sum(m["dof"] <= 4 for m in meta.values()),
                           "sg_flagged": sum(m["sg_ok"] not in ("1", "") for m in meta.values()),
                           "input_errors": sorted(r for r, m in meta.items() if m.get("error"))}
        for c in OURS[st]:
            R = load(root / "oracle" / f"{st}_{c}_ours{args.tag}.jsonl")
            rows = [r for r in meta if r in R]
            if not rows:
                continue
            res["ours"][c] = {"rows_present": len(rows), "errors": sum("error" in R[r] for r in rows)}
            budgets = [("wide", "sel"), ("wide", "any"), ("x10", "sel"), ("x10", "any")]
            if c == "O-A1":
                budgets.append(("exact", ""))
            for b, kind in budgets:
                name = f"{b}_{kind}" if kind else b
                res["ours"][c][name] = {}
                for m in MATCHERS:
                    f = {r: ours_flag(R.get(r), b, kind, m) for r in meta}
                    F[(c, name, m)] = f
                    res["ours"][c][name][m] = split_stats(list(meta), f, meta)
            res["compute"][c] = {f"{b}_cpu_s_per_row": float(np.mean([R[r].get(b, {}).get("t_total_s", 0) for r in rows]))
                                 for b in ("wide", "x10")}
        for c, species in SOLVER[st].items():
            R = load(root / "oracle" / f"{st}_{c}{args.tag}.jsonl")
            rows = [r for r in meta if r in R]
            if not rows:
                continue
            variants = ("P1g",) if c == "S-C0" else (("Wr",) if c == "S-A4" else ("Wr", "P1g"))
            res["solver"][c] = {"rows_present": len(rows)}
            for v in variants + ("relax",):
                res["solver"][c][v] = {}
                ms = MATCHERS + (("his",) if c == "S-C0" and v == "P1g" else ())
                for m in ms:
                    fl = {r: solver_flags(R.get(r), v, m, species) for r in meta}
                    res["solver"][c][v][m] = {}
                    for rule in RULES:
                        f = {r: fl[r][rule] for r in meta}
                        F[(c, f"{v}:{rule}", m)] = f
                        res["solver"][c][v][m][rule] = (split_stats(list(meta), f, meta) if rule in BIN_RULES
                                                        else {"all": stats([f[r] for r in meta])})
            res["tie_sensitivity"][c] = {v: {str(t): stats([solver_flags(R.get(r), v, "default", species, tie=t)["R>mace"]
                                                             for r in meta]) for t in (1e-4, 1e-3, 1e-2)}
                                         for v in variants}
            starts = [s for r in rows for s in R[r]["starts"]]
            res["counts"][c] = {
                "starts": len(starts), "valid": sum(bool(s.get("valid")) for s in starts),
                "fp_ok": sum(bool(s.get("fp_ok")) for s in starts),
                "fp_method": {k: sum(s.get("fp_method") == k for s in starts) for k in ("direct", "extract")},
                "rows_species_fallback": sum(bool(R[r].get("species_fallback")) for r in rows),
                "rows_n_free0": sum(R[r].get("s2_skipped") == "n_free0" for r in rows),
                "rows_no_valid_start": sum(R[r].get("s2_skipped") is None and not any(s.get("valid") for s in R[r]["starts"])
                                           for r in rows),
                "start_errors": sum(bool(s.get("error") or s.get("P1g_error")) for s in starts)}
            res["compute"][c] = {
                "relax_gpu_s_per_row": float(np.mean([R[r]["secs"].get("relax_gpu") or 0 for r in rows])),
                "polish_cpu_s_per_row": float(np.mean([R[r]["secs"].get("polish_cpu") or 0 for r in rows])),
                "wr_cpu_s_per_row": float(np.mean([sum((s.get("Wr") or {}).get("t_s", 0) for s in R[r]["starts"]) for r in rows])),
                "p1g_cpu_s_per_row": float(np.mean([sum((s.get("P1g") or {}).get("t_s", 0) for s in R[r]["starts"]) for r in rows]))}

    def cmp(name, a, b, st, matchers=MATCHERS):
        if st not in META or not all((a[0], a[1], m) in F and (b[0], b[1], m) in F for m in matchers):
            return
        rows = [r for r in META[st]]
        res["comparisons"][name] = {"a": list(a), "b": list(b),
                                    **{m: paired(F[(a[0], a[1], m)], F[(b[0], b[1], m)], rows, META[st]) for m in matchers}}

    for v in ("Wr", "P1g"):
        for s_c, o_c in (("S-A1", "O-A1"), ("S-A2", "O-A2"), ("S-A3", "O-A3"), ("S-C1", "O-C1"), ("S-C2", "O-C2")):
            st = "u252" if s_c.startswith("S-A") else "g304"
            for budget in ("wide_sel", "x10_sel"):
                cmp(f"{s_c}_{v}_R>mace_vs_{o_c}_{budget}", (s_c, f"{v}:R>mace"), (o_c, budget), st)
        for c in ("S-A1", "S-A2", "S-A3", "S-C1", "S-C2"):
            st = "u252" if c.startswith("S-A") else "g304"
            for alt in ("mace1.2", "maceE0.05", "R"):
                cmp(f"{c}_{v}_R>mace_vs_{alt}", (c, f"{v}:R>mace"), (c, f"{v}:{alt}"), st)
    cmp("S-C0_P1g_R>mace_vs_O-C1_wide_sel", ("S-C0", "P1g:R>mace"), ("O-C1", "wide_sel"), "g304")
    for c in ("S-A1", "S-A2", "S-A3", "S-C1", "S-C2"):
        st = "u252" if c.startswith("S-A") else "g304"
        cmp(f"{c}_P1g_vs_Wr_R>mace", (c, "P1g:R>mace"), (c, "Wr:R>mace"), st)
    cmp("S-A1_vs_S-A4_Wr_R>mace", ("S-A1", "Wr:R>mace"), ("S-A4", "Wr:R>mace"), "u252")
    cmp("S-C0_vs_S-C1_P1g_R>mace", ("S-C0", "P1g:R>mace"), ("S-C1", "P1g:R>mace"), "g304")
    for a, b in (("S-A2", "S-A3"), ("S-A3", "S-A1"), ("S-C1", "S-C2")):
        st = "u252" if a.startswith("S-A") else "g304"
        cmp(f"{a}_vs_{b}_Wr_R>mace", (a, "Wr:R>mace"), (b, "Wr:R>mace"), st)
    for a, b in (("O-A2", "O-A3"), ("O-A3", "O-A1"), ("O-C1", "O-C2")):
        st = "u252" if a.startswith("O-A") else "g304"
        cmp(f"{a}_vs_{b}_wide_sel", (a, "wide_sel"), (b, "wide_sel"), st)

    # port check: S-C0 against his shipped heldout_ablation.jsonl (his matcher and argument order)
    his = {int(json.loads(l)["row_id"]): json.loads(l) for l in open(GM / "heldout_ablation.jsonl") if l.strip()}
    if ("S-C0", "P1g:R>mace", "his") in F and "g304" in META:
        rows = [r for r in META["g304"] if r in his]
        mine = F[("S-C0", "P1g:R>mace", "his")]
        hf = {r: int((AA.selectors(his[r]) or {}).get("R>mace", 0)) for r in rows}
        res["port_check"] = {"cells": len(rows), "agreement": sum(mine[r] == hf[r] for r in rows),
                             "ours": split_stats(rows, mine, META["g304"]), "his": split_stats(rows, hf, META["g304"]),
                             "mcnemar": mcnemar(mine, hf, rows)}
        pc = res["port_check"]
        pc["passed"] = bool(pc["cells"] == 304 and pc["agreement"] >= 0.95 * pc["cells"] and pc["mcnemar"]["p"] > 0.05)

    def rate(c, key, m="default"):
        try:
            if c.startswith("O-"):
                return res["ours"][c][key][m]["all"]
            v, rule = key.split(":")
            return res["solver"][c][v][m][rule]["all"]
        except KeyError:
            return None

    res["headline"] = {
        "u252_solver_Wr_Rmace": {m: rate("S-A1", "Wr:R>mace", m) for m in MATCHERS},
        "u252_solver_P1g_Rmace": {m: rate("S-A1", "P1g:R>mace", m) for m in MATCHERS},
        "u252_ours_wide": {m: rate("O-A1", "wide_sel", m) for m in MATCHERS},
        "u252_ours_x10": {m: rate("O-A1", "x10_sel", m) for m in MATCHERS},
        "u252_ours_exact_polish": {m: rate("O-A1", "exact", m) for m in MATCHERS},
        "g304_solver_his_port": rate("S-C0", "P1g:R>mace", "his"),
        "g304_solver_truecell_Wr": {m: rate("S-C1", "Wr:R>mace", m) for m in MATCHERS},
        "g304_solver_truecell_P1g": {m: rate("S-C1", "P1g:R>mace", m) for m in MATCHERS},
        "g304_solver_deccell_Wr": {m: rate("S-C2", "Wr:R>mace", m) for m in MATCHERS},
        "g304_ours_truecell_wide": {m: rate("O-C1", "wide_sel", m) for m in MATCHERS},
        "g304_ours_deccell_wide": {m: rate("O-C2", "wide_sel", m) for m in MATCHERS}}
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=1))
    print(f"wrote {out_p}")
    for k, v in res["headline"].items():
        d = v.get("default") if isinstance(v, dict) and "default" in v else v
        if d:
            print(f"  {k}: {d['k']}/{d['n']} ({100 * d['rate']:.1f} %)")
    if "port_check" in res:
        pc = res["port_check"]
        print(f"  port check S-C0: agreement {pc['agreement']}/{pc['cells']}, McNemar p {pc['mcnemar']['p']:.3g}, "
              f"passed {pc['passed']}")


if __name__ == "__main__":
    main()
