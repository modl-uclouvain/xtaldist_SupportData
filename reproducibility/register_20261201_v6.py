"""Claims for paper_v6 (2026-12-01): new printed numbers and the per-claim v6 location tag.

ADD: numbers printed for the first time in Paper/paper_v6.tex (search-configuration latent rates, Table 4 lower
block, failure breakdown, retrieval baseline at one decimal, our rows of Table 5), appended under a dated header.
Refuses if a value extracted from the data differs from the printed one by more than the tolerance; ids that
already exist are skipped.

TAG: every claim gets a field v6 = "main" | "si" | "cut" | "none".  For status = "match" the location is where the
normalised printed value is found (paper_v6.tex first, then supplementary_v6.tex, else "cut"); claims that are not
printed get "none".  paper_line keeps its v5 meaning.  The tag is recomputed on every run, and the script prints
the claims whose v5 section was a main-text section but whose value now sits in the SI or is cut.
No claim value, printed string or status is changed.

Run from XTALDIST/: python reproducibility/register_20261201_v6.py [--dry-run]
"""
import json
import re
import sys
import tomllib
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_claims import norm, tex_parts  # noqa: E402

R = Path(__file__).resolve().parents[1]
EXT = R.parent
TOML = R / "reproducibility" / "claims.toml"
HEADER = "# ───────── 2026-12-01: paper_v6 (search-configuration rates, Table 4 lower block, Table 5 own rows) ─────────"

ADD = []


def add(id_, sec, q, printed, data, ex, tol, script, run, env="orb_env", job="", ext=False):
    ADD.append(dict(id=id_, section=sec, quantity=q, printed=printed, data=data, extract=ex, tol=tol, script=script,
                    run=run, env=env, job=job, external=ext))


# latent space, coordinate search alone (Section "R_ext as a decodable latent space", Fig. 3c)
LS = "inversion/results/20261127/latent_sampling_summary_660.json"
SLS = "inversion/scripts/latent_sampling_summary_20261127.py"
RLS = ("python scripts/latent_sampling_summary_20261127.py results/20261127/latent_sampling_summary_660.json "
       "gauss660 local660 flow_t0.4 (+ flow_t0.4_s1 pooled)")
lat = "Inversion / latent space, search configuration (v6)"
FP = "flow_t0.4+flow_t0.4_s1"
for s, tag in ((FP, "flow"), ("local660", "local"), ("gauss660", "gauss")):
    b = f"d['{s}']['search']"
    add(f"v6_{tag}_search_rate", lat, f"{tag}: per-vector rate, search (%)", {"flow": "18.7", "local": "7.1", "gauss": "1.5"}[tag],
        LS, f"100*{b}['per_vector_nuv_ordered_ehull_below_0.1']", 0.051, SLS, RLS)
    lo, hi = {"flow": ("16.7", "20.8"), "local": ("5.3", "9.2"), "gauss": ("0.6", "2.4")}[tag]
    add(f"v6_{tag}_search_rate_lo", lat, f"{tag}: per-vector rate, search, 95% lower (%)", lo, LS,
        f"100*{b}['per_vector_ci95'][0]", 0.051, SLS, RLS)
    add(f"v6_{tag}_search_rate_hi", lat, f"{tag}: per-vector rate, search, 95% upper (%)", hi, LS,
        f"100*{b}['per_vector_ci95'][1]", 0.051, SLS, RLS)
for tag, s, k, p in (("flow", FP, "decoded", "1,110"), ("flow", FP, "returns_training_structure", "180"),
                     ("flow", FP, "novel_unique_valid", "899"), ("flow", FP, "novel_unique_valid_ordered", "437"),
                     ("flow", FP, "nuv_ordered_ehull_below_0.1", "247"), ("local", "local660", "decoded", "588"),
                     ("local", "local660", "returns_training_structure", "281"), ("gauss", "gauss660", "decoded", "232")):
    add(f"v6_{tag}_search_{k}", lat, f"{tag}: {k}, search", p, LS, f"d['{s}']['search']['{k}']", 0.5, SLS, RLS)
add("v6_flow_retr_rate", lat, "flow: per-vector rate, retrieval (%)", "18.3", LS,
    f"100*d['{FP}']['retr']['per_vector_nuv_ordered_ehull_below_0.1']", 0.051, SLS, RLS)

# Table 4 lower block and the failure breakdown (final decoder)
HS = "inversion/results/20261127/heldout_summary.json"
SHS = "inversion/scripts/heldout_summary_20261126.py"
RHS = "python scripts/heldout_summary_20261126.py results/20261127/heldout_summary.json (arguments as in ho_unseen_search)"
JHS = "held-out 17175455-59; oracle t1_fit.py --final-cell 17180914"
t4 = "Inversion / Table 4 lower block (v6)"
for g in ("unseen", "rare"):
    for c in ("search", "retr"):
        v = {"unseen": {"search": "0.175", "retr": "0.187"}, "rare": {"search": "0.421", "retr": "0.460"}}[g][c]
        add(f"v6_t4_{g}_{c}", t4, f"{g} types, {c}, success fraction", v, HS, f"d['decoder']['{c}']['{g}']['rate']",
            0.0005, SHS, RHS, job=JHS)
    for k, v in (("wide_selected_full_rate", {"unseen": "0.528", "rare": "0.579"}[g]),
                 ("x10_selected_full_rate", {"unseen": "0.567", "rare": "0.647"}[g])):
        add(f"v6_t4_{g}_{k}", t4, f"{g} types, true G and Wyckoff, {k}", v, HS, f"d['oracle']['{g}']['{k}']", 0.0005,
            SHS, RHS, job=JHS)
add("v6_unseen_oracle_wide_pct", t4, "unseen, true G and Wyckoff, search (%)", "52.8", HS,
    "100*d['oracle']['unseen']['wide_selected_full_rate']", 0.051, SHS, RHS, job=JHS)
add("v6_unseen_oracle_any_pct", t4, "unseen, best minimum of the search matches (%)", "56.3", HS,
    "100*d['oracle']['unseen']['wide_any_full_rate']", 0.051, SHS, RHS, job=JHS)
add("v6_unseen_oracle_sel_ceiling", t4, "unseen, any minus selected (points)", "3.6", HS,
    "100*(d['oracle']['unseen']['wide_any_full_rate']-d['oracle']['unseen']['wide_selected_full_rate'])", 0.051,
    SHS, RHS, job=JHS)
FS = "inversion/results/20261127/final_inversion_summary.json"
SFS = "inversion/scripts/final_summary_20261127.py"
RFS = "python scripts/final_summary_20261127.py results/20261127/final_inversion_summary.json"
JFS = "eval 17175450-54, T3 17176152-56 (xtaldist_inv/final_cc)"
for c, p in (("search", "0.276"), ("retr", "0.280")):
    add(f"v6_t4_t3_{c}", t4, f"generated (T3), {c}, success fraction", p, FS,
        f"d['T3']['{c}']['categories']['success']/450", 0.0005, SFS, RFS, job=JFS)
TO = "inversion/results/20261127/t3_oracle_summary.json"
for k, p in (("wide_selected_full", "0.331"), ("x10_selected_full", "0.362")):
    add(f"v6_t4_t3_{k}", t4, f"generated (T3), true N, G and Wyckoff, {k}", p, TO, f"d['all']['{k}']/d['all']['rows']",
        0.0005, "inversion/scripts/t3_oracle_summary_20261127.py", "python scripts/t3_oracle_summary_20261127.py results/20261127/t3_oracle_summary.json", job="t3o_fit.py --final-cell 17180915")
fl = "Inversion / failure breakdown (v6)"
add("v6_search_failures", fl, "failures without retrieval (of 950)", "341", FS,
    "950-d['categories']['search']['success']", 0.5, SFS, RFS, job=JFS)
add("v6_search_fail_coordstage", fl, "coordinate-stage failures without retrieval (coords+timeout+stopped)", "259",
    FS, "sum(d['categories']['search'][k] for k in ('coords','timeout','stopped'))", 0.5, SFS, RFS, job=JFS)
add("v6_retr_fail_coordstage", fl, "coordinate-stage failures with retrieval (coords+timeout+stopped)", "118",
    FS, "sum(d['categories']['retr'][k] for k in ('coords','timeout','stopped'))", 0.5, SFS, RFS, job=JFS)
CB = "inversion/results/20261127/retrieval_baseline_k50.json"
SCB = "inversion/diagnostics/retrieval/inv_retrieval_overlap.py"
RCB = "python inv_retrieval_overlap.py --k50 --n-jobs 32 (inversion/diagnostics/retrieval)"
for k, p in (("sg_match", "94.5"), ("wyckoff_match", "85.5")):
    add(f"v6_ctl_k50_{k}", "Inversion / controls", f"Nearest training structure (k = 50), {k} (% of 950), one decimal",
        p, CB, f"100*d['sets']['strat']['overall']['{k}']", 0.051, SCB, RCB, job="17185554")

# Table 5, our rows (full data; the published rows are placeholders until generator_comparison.json exists)
GC = "xtaldist_inv/latent/l3/gen_test/generator_comparison_test.json"
SGC = "inversion/scripts/generator_comparison_summary_20261201.py"
RGC = ("python inversion/scripts/generator_comparison_summary_20261201.py <gen_test>/generator_comparison_test.json "
       "--gen-dir ../xtaldist_inv/latent/l3/gen_test --test (our rows use the full data; repoint to "
       "inversion/results/20261201/generator_comparison.json after job G5)")
t5 = "Generation / published generators (v6, Table 5)"
for g, vals in (("flow_search", (("valid_ordered_frac", "47.3"), ("new_own_frac", "70.5"), ("rate_union", "18.3"),
                                 ("rate_union_ci_lo", "16.2"), ("rate_union_ci_hi", "20.5"), ("rate_bal", "18.3"))),
                ("flow_retr", (("valid_ordered_frac", "47.5"), ("new_own_frac", "70.1"), ("rate_union", "18.0"),
                               ("rate_union_ci_lo", "15.9"), ("rate_union_ci_hi", "20.1"), ("rate_bal", "18.0")))):
    for k, p in vals:
        ex = {"rate_union_ci_lo": "d['%s']['rate_union_ci'][0]", "rate_union_ci_hi": "d['%s']['rate_union_ci'][1]"}.get(
            k, "d['%s']['" + k + "']") % g
        add(f"gen_{g}_{k}", t5, f"{g}: {k} (%)", p, GC, f"100*{ex}", 0.051, SGC, RGC, env="xtaldist_env",
            job="login-node test run (STATUS_generators.md)", ext=True)
add("gen_flow_search_hits_alex_not_union", t5, "flow search: hits matching MP-20 train but not Alex-MP-20 train", "5",
    GC, "d['flow_search']['funnel']['hits_alex_not_union']", 0.5, SGC, RGC, env="xtaldist_env", ext=True)
add("gen_flow_search_hits_alex", t5, "flow search: hits, Alex-MP-20 novelty", "247",
    GC, "d['flow_search']['funnel']['hits_alex']", 0.5, SGC, RGC, env="xtaldist_env", ext=True)

MAIN_SECTIONS = ("Abstract", "The AAMD framework", "Completeness and degeneracies", "Polymorph energetics",
                 "Interpretability", "Per-structure evaluation / copy detection", "Evaluation of generated crystals",
                 "Inversion", "Discussion", "Generation")


def value(data, ex, external=False):
    p = (EXT if external else R) / data
    ctx = {"np": np, "pd": pd}
    if p.suffix == ".json":
        ctx["d"] = json.loads(p.read_text())
    else:
        ctx["df"] = pd.read_csv(p)
    return float(eval(ex, ctx))  # noqa: S307


def num(s):
    return float(s.replace(",", ""))


def tex_text(f):
    raw = (R / f).read_text()
    return norm("\n".join(re.sub(r"(?<!\\)%.*", "", line) for line in raw.splitlines()))


def main():
    dry = "--dry-run" in sys.argv
    text = TOML.read_text()
    existing = set(re.findall(r'^id = "([^"]+)"', text, flags=re.M))
    out, bad = "", []
    for c in ADD:
        if c["id"] in existing:
            continue
        v = value(c["data"], c["extract"], c["external"])
        if abs(v - num(c["printed"])) > c["tol"]:
            bad.append((c["id"], v, c["printed"]))
        out += (f'\n[[claim]]\nid = "{c["id"]}"\nsection = "{c["section"]}"\nquantity = \'{c["quantity"]}\'\n'
                f'printed = "{c["printed"]}"\nvalue = "{c["printed"]}"\nstatus = "match"\ndata = "{c["data"]}"\n'
                f'key = {json.dumps(c["extract"])}\nextract = {json.dumps(c["extract"])}\ncheck = "approx"\nexpected = {v!r}\n'
                f'tol = {c["tol"]}\nscript = "{c["script"]}"\nrun = {json.dumps(c["run"])}\nenv = "{c["env"]}"\n'
                + (f'job = {json.dumps(c["job"])}\n' if c["job"] else "") + ("external = true\n" if c["external"] else ""))
    if bad:
        raise SystemExit("printed values differ from data:\n" + "\n".join(map(str, bad)))
    if out:
        if HEADER not in text:
            text = text.rstrip("\n") + "\n\n" + HEADER + "\n"
        text = text.rstrip("\n") + "\n" + out

    printed_of = {c["id"]: c.get("printed", "") for c in tomllib.loads(text)["claim"]}
    main_t, si_t = tex_text("Paper/paper_v6.tex"), tex_text("Paper/supplementary_v6.tex")
    blocks = text.split("\n[[claim]]\n")
    tally, moved = Counter(), []
    for i, b in enumerate(blocks):
        m = re.search(r'^id = "([^"]+)"', b, flags=re.M)
        if not m:
            continue
        status = re.search(r'^status = "([^"]+)"', b, flags=re.M).group(1)
        sec = re.search(r'^section = "([^"]*)"', b, flags=re.M).group(1)
        printed = printed_of[m.group(1)]
        if status != "match":
            loc = "none"
        else:
            parts = [norm(p) for p in tex_parts({"printed": printed})]
            loc = "main" if all(p in main_t for p in parts) else "si" if all(p in si_t for p in parts) else "cut"
            if sec.startswith(MAIN_SECTIONS) and loc != "main":
                moved.append((m.group(1), sec, loc, printed))
        tally[loc] += 1
        b = re.sub(r'^v6 = .*\n', "", b, flags=re.M)
        b = re.sub(r'^(section = .*)$', lambda mm: mm.group(1) + f'\nv6 = "{loc}"', b, count=1, flags=re.M)
        blocks[i] = b
    new = "\n[[claim]]\n".join(blocks)
    new = new.replace("#   paper_line  approximate line in Paper/paper_v5.tex\n",
                      "#   paper_line  approximate line in Paper/paper_v5.tex (v5 meaning, kept)\n"
                      "#   v6          where the printed value lives in v6: main (paper_v6.tex incl. Methods), si\n"
                      "#               (supplementary_v6.tex), cut (no longer printed), none (not printed);\n"
                      "#               set by register_20261201_v6.py, checked by check_claims.py --tex\n", 1)
    new = new.replace("# Headline numbers of paper_v5.tex:", "# Headline numbers of paper_v6.tex (registered for v5, extended for v6):", 1)
    new = new.replace("# Table:         python reproducibility/make_provenance_table.py   (writes Paper/supp_provenance.tex)",
                      "# Text check:    python reproducibility/check_claims.py --tex\n"
                      "# Table:         python reproducibility/make_provenance_table.py   (writes Paper/supp_provenance.tex)", 1)
    print(f"added {out.count('[[claim]]')} claims; v6 tags {dict(tally)}")
    print(f"main-text v5 sections now in SI or cut: {len(moved)}")
    for x in moved:
        print("  ", *x)
    if not dry:
        TOML.write_text(new)


if __name__ == "__main__":
    main()
