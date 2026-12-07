"""Summarise t1_fit.jsonl (T1 oracle decomposition). Run: python t1_analyse.py [t1_fit.jsonl]

Prints, per group (unseen / rare) and overall:
  - cell source for the true space group (recovered / fit / none) and the sanity residuals of the true parameters
  - success of the oracle fit: selected minimum (lowest MSE, as the decoder) and best of all minima,
    framework match and full match, at the decoder's budget (wide) and at 10x
  - the same split by cell source, and against the decoder's own outcome category (results_search)
"""
import collections
import glob
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "xtaldist-dev" / "inversion" / "diagnostics" / "failure_modes"))
from failure_modes import category  # noqa: E402

recs = [json.loads(l) for l in open(sys.argv[1] if len(sys.argv) > 1 else HERE / "t1_fit.jsonl") if l.strip()]
pipe = {}
for res in ("search", "retr"):
    for fp in glob.glob(str(HERE.parent / f"results_{res}" / "*" / "records.jsonl")):
        for l in open(fp):
            if l.strip():
                r = json.loads(l)
                pipe.setdefault(r["row"], {})[res] = category(r)


def pct(a, n):
    return f"{a}/{n} ({100 * a / max(n, 1):.1f} %)"


def block(rs, title):
    n = len(rs)
    print(f"\n== {title}: {n} rows")
    err = [r for r in rs if "error" in r]
    if err:
        print("  errors:", len(err), err[0]["error"][:150])
    print("  cell source:", dict(collections.Counter(r.get("lattice_source") for r in rs)))
    ex = np.array([r.get("exact", {}).get("linf_true_at_true_cell", np.nan) for r in rs], float)
    exd = np.array([r.get("exact", {}).get("linf_true_at_dec_cell", np.nan) for r in rs], float)
    print(f"  true params at true cell  L-inf: median {np.nanmedian(ex):.2e}, >1e-3: {int(np.sum(ex > 1e-3))},"
          f" not extracted: {int(np.isnan(ex).sum())}")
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


groups = {"all": recs, "unseen": [r for r in recs if r["group"] == "unseen"],
          "rare": [r for r in recs if r["group"] == "rare"]}
for g, rs in groups.items():
    block(rs, g)
for g in ("unseen", "rare"):
    for src in ("recovered", "fit_cached", "fit", "none"):
        rs = [r for r in groups[g] if r.get("lattice_source") == src]
        if rs:
            block(rs, f"{g}, cell source {src}")
print("\n== oracle (wide, selected full match) by decoder outcome category (search run)")
tab = collections.defaultdict(lambda: [0, 0])
for r in recs:
    c = pipe.get(r["row"], {}).get("search", "?")
    tab[(r["group"], c)][0] += int(bool(r.get("wide", {}).get("sel_sm")))
    tab[(r["group"], c)][1] += 1
for (g, c), (a, n) in sorted(tab.items()):
    print(f"  {g:6s} {c:9s} {pct(a, n)}")
