"""Summarise t3o_fit.jsonl (T3 oracle decomposition). Run: python t3o_analyse.py [t3o_fit.jsonl]

Same tables as heldout/oracle/t1_analyse.py, split by generator, structure-type status (type_seen), N band, cell
source, SG 1/2 vs SG > 2, and symmetry stability of the generated structure (SG at symprec 0.01 equal to the cache SG,
which is the symprec 0.1 one), plus the oracle full-match rate against the decoder's own outcome category.
Duplicate rows (resubmissions) are deduplicated by row, keeping the last record.
"""
import collections
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "xtaldist-dev" / "inversion" / "diagnostics" / "failure_modes"))
from failure_modes import category  # noqa: E402

recs = {}
for l in open(sys.argv[1] if len(sys.argv) > 1 else HERE / "t3o_fit.jsonl"):
    if l.strip():
        r = json.loads(l)
        recs[r["row"]] = r
meta = pd.read_csv(HERE.parent / "data" / "t3_rows.csv").set_index("row")
pipe = {}
for res in ("search", "retr"):
    for fp in glob.glob(str(HERE.parent / f"results_{res}" / "*" / "records.jsonl")):
        for l in open(fp):
            if l.strip():
                r = json.loads(l)
                pipe.setdefault(r["row"], {})[res] = category(r)
recs = list(recs.values())
for r in recs:
    m = meta.loc[r["row"]]
    r["type_seen"] = bool(m.type_seen)
    r["Nband"] = "2-6" if r["n"] <= 6 else ("7-12" if r["n"] <= 12 else "13-20")
    r["sg_le2"] = r.get("sg", m.sg) <= 2
    r["sym_stable"] = r.get("sg_symprec_0.01") == r.get("sg", m.sg)
    r["dec_search"] = pipe.get(r["row"], {}).get("search", "?")
    r["dec_retr"] = pipe.get(r["row"], {}).get("retr", "?")


def pct(a, n):
    return f"{a}/{n} ({100 * a / max(n, 1):.1f} %)"


def block(rs, title):
    n = len(rs)
    print(f"\n== {title}: {n} rows")
    if not n:
        return
    err = [r for r in rs if "error" in r]
    if err:
        print("  errors:", len(err), err[0]["error"][:150])
    print("  cell source:", dict(collections.Counter(r.get("lattice_source") for r in rs)))
    print(f"  decoder success: search {pct(sum(r['dec_search'] == 'success' for r in rs), n)},"
          f" retr {pct(sum(r['dec_retr'] == 'success' for r in rs), n)}")
    print(f"  SG at symprec 0.01 = cache SG (0.1): {pct(sum(r['sym_stable'] for r in rs), n)}")
    print(f"  R_ext-recovered primitive lattice = generated lattice (ltol 0.02, 1 deg):"
          f" {pct(sum(bool(r.get('rec_lattice_match')) for r in rs), n)}")
    ex = np.array([r.get("exact", {}).get("linf_true_at_true_cell", np.nan) for r in rs], float)
    exd = np.array([r.get("exact", {}).get("linf_true_at_dec_cell", np.nan) for r in rs], float)
    if np.isfinite(ex).any():
        print(f"  symmetrised true params at true cell L-inf: median {np.nanmedian(ex):.2e}, >1e-3:"
              f" {int(np.sum(ex > 1e-3))}, not extracted: {sum('exact' in r and 'error' in r['exact'] for r in rs)}; symmetrised structure fw-matches"
              f" generated: {sum(bool(r.get('exact', {}).get('true_sym_fw')) for r in rs)}")
    if np.isfinite(exd).any():
        print(f"  true params at decoder cell L-inf: median {np.nanmedian(exd):.2e}, <1e-3: {int(np.sum(exd < 1e-3))}")
    pol = [r.get("exact", {}) for r in rs]
    print("  polish from true params at decoder cell: framework", pct(sum(bool(p.get("polish_fw")) for p in pol), n),
          " full", pct(sum(bool(p.get("polish_sm_match")) for p in pol), n))
    for s in ("wide", "x10"):
        ok = [r for r in rs if s in r]
        print(f"  {s:4s} (fitted {len(ok)}): selected fw {pct(sum(r[s]['sel_fw'] for r in ok), n)}, "
              f"selected full {pct(sum(r[s]['sel_sm'] for r in ok), n)}, "
              f"any fw {pct(sum(r[s]['any_fw'] for r in ok), n)}, any full {pct(sum(r[s]['any_sm'] for r in ok), n)}")


block(recs, "all")
for key, vals in (("gen", ("mattergen", "diffcsp", "chemeleon")), ("type_seen", (True, False)),
                  ("Nband", ("2-6", "7-12", "13-20")), ("sg_le2", (True, False)), ("sym_stable", (True, False)),
                  ("lattice_source", ("recovered", "recovered_triclinic", "fit_cached", "fit", "none"))):
    for v in vals:
        block([r for r in recs if r.get(key) == v], f"{key} = {v}")
for v in ("2-6", "7-12", "13-20"):
    for le2 in (True, False):
        block([r for r in recs if r["Nband"] == v and r["sg_le2"] == le2], f"N {v}, SG<=2 {le2}")
for run in ("search", "retr"):
    print(f"\n== oracle (wide / x10, selected full match) by decoder outcome category ({run} run)")
    tab = collections.defaultdict(lambda: [0, 0, 0])
    for r in recs:
        c = r[f"dec_{run}"]
        tab[c][0] += int(bool(r.get("wide", {}).get("sel_sm")))
        tab[c][1] += int(bool(r.get("x10", {}).get("sel_sm")))
        tab[c][2] += 1
    for c, (a, b, n) in sorted(tab.items()):
        print(f"  {c:12s} wide {pct(a, n)}  x10 {pct(b, n)}")
t = [r.get("wide", {}).get("t_total_s", 0) + r.get("x10", {}).get("t_total_s", 0) for r in recs]
print(f"\nfit time per row (wide + x10): median {np.median(t):.0f} s, max {np.max(t):.0f} s, "
      f"sum {np.sum(t) / 3600:.1f} core-h")
