#!/usr/bin/env python3
"""SI table data for the learned element spaces (DESIGN_element_spaces.md section 8).

Collects the outputs of the element-space jobs into one JSON for the rewrite agent and the claims
register. Missing inputs are listed under "missing" and their sections are left out, so the script
can be run on partial or debug outputs.

Sections
  formulations   per mask (primary, no_kr_xe): one row per form with the relabelling AUC, the three
                 copy AUCs (95 % bootstrap intervals), the closest-5 % different-formula fraction,
                 the fixed-triplet hierarchy pass rates and the length of the d-dependent part of
                 the vector; paired differences to F1 and F0
  equal_dimension  per d and mask: paired differences G-P, G-S, Gc-P, Gc-S, C-P, C-S, G-Gc for every
                 AUC and the hierarchy pass rate (G/C: GM spaces; P/S: MatterVial and substitution
                 PCA at the same d), and RX-F9
  e8             self-consistent hierarchy (late fusion), pass rate at every lambda per channel
  task3c         composition recovery rows
  rq             RQ1-RQ4 on 84 elements
  e4             antistructure resolution with a GM Gaussian block, against the registered Pettifor
                 run (e4_degeneracy_smtol1e-5.json)

Usage
  python summarize_element_spaces.py [--out results/si_element_spaces.json] [input overrides]
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
ND_DATA = REPO / "benchmarks" / "novelty_distance" / "data"
E8_LABELS = ("G4", "G8", "G12", "G8c", "C8", "P8", "S8", "G8_raw")
E4_LABELS = ("G4", "G8", "G4c", "G8c")
DIMS = (4, 8, 12)
METRICS = ("auc_relabel", "copy_auc_nn_any", "copy_auc_same_formula", "copy_auc_same_formula_filtered")
EQ_PAIRS = ("G{d}-P{d}", "G{d}-S{d}", "G{d}c-P{d}", "G{d}c-S{d}", "C{d}-P{d}", "C{d}-S{d}", "G{d}-G{d}c")


def md5(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def load_json(p, sources, missing):
    p = Path(p)
    if not p.exists():
        missing.append(str(p))
        return None
    sources[str(p.relative_to(REPO) if p.is_relative_to(REPO) else p)] = md5(p)
    return json.loads(p.read_text())


def point(fr, m):
    return fr["relabel"]["auc_relabel_vs_noise003"] if m == "auc_relabel" else fr.get(m)


def formulations(F, H):
    out = {}
    hforms = H["forms"] if H else {}
    for mname, blk in F["masks"].items():
        rows = []
        for form, fr in blk["forms"].items():
            row = {"form": form, "n_queries": fr["n_queries"], "n_relabel": fr["relabel"]["n"],
                   "n_noise": fr["relabel"]["n_noise"],
                   "d_dependent_length": F["config"]["d_dependent_length"][form]}
            for m in METRICS:
                lo, hi = fr["ci95"][m]
                row[m] = {"value": point(fr, m), "lo": lo, "hi": hi}
            row["closest5pct_frac_different_formula"] = fr.get("closest5pct", {}).get("frac_different_formula")
            if form in hforms:
                row["hierarchy"] = hforms[form]
            rows.append(row)
        paired = {k: dict(v) for k, v in blk["paired"].items()}
        if H:
            for k, v in H["paired"].items():
                paired.setdefault(k, {})["hierarchy_all"] = v["all"]
        eq = {}
        for d in DIMS:
            for pat in EQ_PAIRS + ("RX{d}-F9",):
                key = pat.format(d=d)
                if key in paired:
                    eq.setdefault(str(d), {})[key] = paired[key]
        out[mname] = {"n_rows": blk["n_rows"], "rows": rows,
                      "paired_to_baselines": {k: v for k, v in paired.items() if k.endswith(("-F1", "-F0"))},
                      "equal_dimension": eq}
    if {"primary", "no_kr_xe"} <= set(F["masks"]):  # Kr/Xe sensitivity: |primary - no_kr_xe| per form
        sens = {}
        for form, fr in F["masks"]["primary"]["forms"].items():
            fk = F["masks"]["no_kr_xe"]["forms"][form]
            sens[form] = {m: abs(point(fr, m) - point(fk, m)) if point(fr, m) is not None
                          and point(fk, m) is not None else None for m in METRICS}
        vals = [v for d in sens.values() for v in d.values() if v is not None]
        out["kr_xe_sensitivity"] = {"by_form": sens, "max_abs_diff": max(vals) if vals else None}
    return out


def e8_section(e8_dir, sources, missing):
    out = {}
    for lab in E8_LABELS:
        r = load_json(Path(e8_dir) / f"e8_hierarchy_gm_{lab}.json", sources, missing)
        if r is None:
            continue
        ch = {"pairwise": r["overall_by_lambda"], "gaussian": r["gaussian_channel"]["overall_by_lambda"],
              "combined": r["combined_channel"]["overall_by_lambda"]}
        out[lab] = {"config": {k: r["config"].get(k) for k in ("embedding", "emb_kwargs", "n_families_requested",
                                                                 "normalise_site_embeddings", "element_pool_size")},
                    "n_families_ok": r["n_families_ok"], "n_triplets": r["n_triplets"],
                    "overall_by_lambda": {c: {lam: {"pass_rate": v["pass_rate"], "lo": v.get("ci95_low"),
                                                    "hi": v.get("ci95_high")} for lam, v in d.items()}
                                          for c, d in ch.items()}}
    return out


def task3c_section(p, sources, missing):
    p = Path(p)
    if not p.exists():
        missing.append(str(p))
        return None
    sources[str(p.relative_to(REPO) if p.is_relative_to(REPO) else p)] = md5(p)
    keep = ("embedding", "method", "dim", "formula_source", "n_formulas", "n_dropped_excluded_elements",
            "n_candidates", "exact_recovery_rate", "mean_max_abs_error", "min_separation",
            "n_descriptor_collisions", "exact_rate_by_n_elements", "binary_exact_rate",
            "ternary_exact_rate", "quaternary_exact_rate")
    with open(p) as f:
        return [{k: r.get(k) for k in keep} for r in csv.DictReader(f)]


def rq_section(R):
    out = {}
    for name in R["config"]["embeddings"]:
        r1 = R["rq1"][name]
        r3 = R["rq3"].get(name, {})
        out[name] = {"rq1": r1, "rq1_mean": float(np.nanmean(list(r1.values()))),
                     "rq2": R["rq2"][name], "rq2_mean": R["rq2_mean_over_properties"][name],
                     "rq3_trustworthiness_k5": (r3.get("trustworthiness") or [None])[0],
                     "rq4_top1": R["rq4"][name]["top1_accuracy"], "rq4_answered": R["rq4"][name]["answered"]}
    return {"n_elements": R["config"]["n_elements"], "rq4_dropped": R["rq4_dropped_analogies"],
            "rows": out}


def e4_row(r):
    s5 = r["sigma_ablation"]["5"] if "5" in r["sigma_ablation"] else list(r["sigma_ablation"].values())[-1]
    md = np.asarray(r["margins_raw"]["distinct"], float)
    return {"n_pairs": r["n_pairs"], "n_errors": r["n_errors"],
            "n_distinct": r["classification"]["n_distinct"], "n_isometric": r["classification"]["n_isometric"],
            "degenerate_without_gaussian": r["degeneracy_without_gaussian"]["n_exactly_degenerate"],
            "resolution_rate_distinct": s5["resolution_rate_distinct"],
            "false_positive_rate_isometric": s5["false_positive_rate_isometric"],
            "margin_distinct_median": float(np.median(md)) if len(md) else None,
            "margin_distinct_p05": float(np.percentile(md, 5)) if len(md) else None,
            "gauss_embedding": r["config"].get("gauss_embedding", "pettifor"),
            "gauss_emb_kwargs": r["config"].get("gauss_emb_kwargs", {})}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--formulations", type=Path, default=ND_DATA / "n15g_formulations.json")
    ap.add_argument("--hierarchy", type=Path, default=ND_DATA / "n15g_hierarchy.json")
    ap.add_argument("--e8-dir", type=Path, default=HERE / "results")
    ap.add_argument("--e4-dir", type=Path, default=HERE / "results")
    ap.add_argument("--e4-reference", type=Path,
                    default=REPO / "benchmarks" / "metric_properties" / "figures" / "e4_degeneracy_smtol1e-5.json")
    ap.add_argument("--task3c", type=Path, default=REPO / "benchmarks" / "completeness" / "results" / "task3c_gm_rows.csv")
    ap.add_argument("--rq", type=Path, default=REPO / "benchmarks" / "elemental_embeddings_benchmarking"
                    / "elemental_embeddings" / "phase10_gm_rq.json")
    ap.add_argument("--out", type=Path, default=HERE / "results" / "si_element_spaces.json")
    args = ap.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    sources, missing = {}, []
    res = {}
    F = load_json(args.formulations, sources, missing)
    H = load_json(args.hierarchy, sources, missing)
    if F:
        res["formulations_config"] = {k: F["config"][k] for k in ("forms", "lim", "n_boot", "labels")}
        res["excluded"] = F["excluded"]
        res["formulations"] = formulations(F, H)
    elif H:
        res["hierarchy"] = H
    res["e8"] = e8_section(args.e8_dir, sources, missing)
    res["task3c"] = task3c_section(args.task3c, sources, missing)
    R = load_json(args.rq, sources, missing)
    if R:
        res["rq"] = rq_section(R)
    e4 = {}
    ref = load_json(args.e4_reference, sources, missing)
    if ref:
        e4["pettifor_registered"] = e4_row(ref)
    for lab in E4_LABELS:
        r = load_json(Path(args.e4_dir) / f"e4_degeneracy_gm_{lab}.json", sources, missing)
        if r:
            e4[lab] = e4_row(r)
    res["e4"] = e4
    res = {"sources_md5": sources, "missing": missing, **res}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=1))
    print(f"wrote {args.out}; {len(sources)} inputs, {len(missing)} missing")
    for m in missing:
        print("  missing", m)


if __name__ == "__main__":
    main()
