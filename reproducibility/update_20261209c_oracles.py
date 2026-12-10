"""Adopt the oracle refits of 2026-12-09 (held-out t1_fit, T3 t3o_fit, solver oracle u252) in the claims registry.

The refits use the lattice-recovery rerun cells and transport (session register SESSION_repos_latfix_20261207.md
section 15) and were merged into the overlay by xtaldist_inv/latfix_20261207/overlay_oracles.py; summaries in
inversion/results/20261209c/ (run_inversion_summaries.sh, t3_oracle_summary_20261127.py,
stage2_oracle_summary_20261201.py). Every claim on one of these summaries (older dated copies) is repointed to
20261209c, and its value / printed / expected updated when it changed (printed at the previous precision; p-values
set in MANUAL). t3o_with_cell becomes not_printed (every generated crystal now has a cell; the text says 441 of 450).
Then the SI solver-oracle values that were printed but not registered are added (v7 = "si").
Run from the repository root: python reproducibility/update_20261209c_oracles.py
"""
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from update_20261208_latfix import fmt  # noqa: E402

R = Path(__file__).resolve().parents[1]
TOML = R / "reproducibility" / "claims.toml"
NEWD = "inversion/results/20261209c"
NAMES = {p.name for p in (R / NEWD).glob("*.json")}
MANUAL = {"v6s2_oracle_mcnemar": ("7.0e-5", "p=7.0\\times10^{-5}")}
NOT_PRINTED = {"t3o_with_cell"}
blocks = TOML.read_text().split("\n[[claim]]\n")
cache, st, changed = {}, {"repointed": 0, "updated": 0, "not_printed": 0, "skipped_error": 0}, []
for i, b in enumerate(blocks):
    m = re.search(r'\ndata = "([^"]+)"', "\n" + b)
    if not m:
        continue
    p = Path(m.group(1))
    if p.name not in NAMES or not str(p).startswith("inversion/results/2026") or str(p.parent) == NEWD:
        continue
    cid = re.search(r'id = "([^"]+)"', b).group(1)
    ext = re.search(r'\nextract = "((?:[^"\\]|\\.)*)"', "\n" + b).group(1).encode().decode("unicode_escape")
    printed = re.search(r'\nprinted = "((?:[^"\\]|\\.)*)"', "\n" + b).group(1)
    newp = f"{NEWD}/{p.name}"
    for q in (str(p), newp):
        cache.setdefault(q, json.loads((R / q).read_text()))
    try:
        old, new = eval(ext, {"d": cache[str(p)]}), eval(ext, {"d": cache[newp]})
    except Exception:  # noqa: BLE001
        if cid in NOT_PRINTED:
            b = re.sub(r'\nstatus = "[^"]*"', '\nstatus = "not_printed"', b)
            b += '\nnote_v7 = "2026-12-09: every generated crystal now has a recovered cell (441 of 450 agree)"'
            blocks[i] = b; st["not_printed"] += 1
        else:
            st["skipped_error"] += 1  # categories already not_printed (no_lattice)
        continue
    b = b.replace(f'data = "{p}"', f'data = "{newp}"')
    if old != new:
        if cid in MANUAL:
            pr, ptex = MANUAL[cid]
            b = re.sub(r'\nprinted_tex = "[^"\n]*"', "\nprinted_tex = " + json.dumps(ptex), b)
        else:
            pr = fmt(printed, float(new)) if printed else str(new)
        if 'status = "not_printed"' not in b:
            b = re.sub(r'\nprinted = "[^"\n]*"', f'\nprinted = "{pr}"', b)
        b = re.sub(r'\nvalue = "[^"\n]*"', f'\nvalue = "{pr}"', b)
        b = re.sub(r"\nexpected = [^\n]*", f"\nexpected = {float(new)!r}", b)
        st["updated"] += 1; changed.append((cid, printed, pr))
    else:
        st["repointed"] += 1
    blocks[i] = b
text = "\n[[claim]]\n".join(blocks)

# SI solver-oracle values printed but not yet registered
S = f"{NEWD}/stage2_oracle_summary.json"
d = json.loads((R / S).read_text())
c1, c3 = "d['comparisons']['S-A1_Wr_R>mace_vs_O-A1_wide_sel']", "d['comparisons']['S-A3_Wr_R>mace_vs_O-A3_wide_sel'][\'default\']"
c3 = "d['comparisons']['S-A3_Wr_R>mace_vs_O-A3_wide_sel']"
NEW = [
    ("v7s2o_solver_k", "Solver successes, recovered cell, transported species (default)", f"{c1}['default']['all']['a']"),
    ("v7s2o_search_k", "Search successes, recovered cell, transported species (default)", f"{c1}['default']['all']['b']"),
    ("v7s2o_gained", "Gained by the solver (default)", f"{c1}['default']['all']['a_only']"),
    ("v7s2o_lost", "Lost by the solver (default)", f"{c1}['default']['all']['b_only']"),
    ("v7s2o_gained_strict", "Gained by the solver (strict)", f"{c1}['strict']['all']['a_only']"),
    ("v7s2o_lost_strict", "Lost by the solver (strict)", f"{c1}['strict']['all']['b_only']"),
    ("v7s2o_p_strict", "McNemar p, solver vs search (strict)", f"{c1}['strict']['all']['p']"),
    ("v7s2o_dofgt4_solver", "Solver successes, more than four free coordinates", f"{c1}['default']['dof_gt4']['a']"),
    ("v7s2o_dofgt4_search", "Search successes, more than four free coordinates", f"{c1}['default']['dof_gt4']['b']"),
    ("v7s2o_dofgt4_p", "McNemar p, more than four free coordinates", f"{c1}['default']['dof_gt4']['p']"),
    ("v7s2o_dofle4_search", "Search successes, at most four free coordinates", f"{c1}['default']['dof_le4']['b']"),
    ("v7s2o_dofle4_solver", "Solver successes, at most four free coordinates", f"{c1}['default']['dof_le4']['a']"),
    ("v7s2o_dofle4_p", "McNemar p, at most four free coordinates", f"{c1}['default']['dof_le4']['p']"),
    ("v7s2o_mp_solver", "Solver successes, Materials Project rows", f"{c1}['default']['by_origin']['mp']['a']"),
    ("v7s2o_mp_search", "Search successes, Materials Project rows", f"{c1}['default']['by_origin']['mp']['b']"),
    ("v7s2o_mp_p", "McNemar p, Materials Project rows", f"{c1}['default']['by_origin']['mp']['p']"),
    ("v7s2o_alex_solver", "Solver successes, Alexandria rows", f"{c1}['default']['by_origin']['alex']['a']"),
    ("v7s2o_alex_search", "Search successes, Alexandria rows", f"{c1}['default']['by_origin']['alex']['b']"),
    ("v7s2o_alex_p", "McNemar p, Alexandria rows", f"{c1}['default']['by_origin']['alex']['p']"),
    ("v7s2o_truesp_solver_k", "Solver successes, recovered cell, true species (default)", f"{c3}['default']['all']['a']"),
    ("v7s2o_truesp_search_k", "Search successes, recovered cell, true species (default)", f"{c3}['default']['all']['b']"),
    ("v7s2o_truesp_solver_strict_k", "Solver successes, recovered cell, true species (strict)", f"{c3}['strict']['all']['a']"),
    ("v7s2o_truesp_search_strict_k", "Search successes, recovered cell, true species (strict)", f"{c3}['strict']['all']['b']"),
    ("v7s2o_truesp_p", "McNemar p, recovered cell, true species (default)", f"{c3}['default']['all']['p']"),
    ("v7s2o_truesp_p_strict", "McNemar p, recovered cell, true species (strict)", f"{c3}['strict']['all']['p']"),
    ("v7s2o_search_x10_pct", "Search selected minima at ten times the budget (%)", "100*d['ours']['O-A1']['x10_sel']['default']['all']['rate']"),
    ("v7s2o_search_any_pct", "Best minimum at the decoder budget (%)", "100*d['ours']['O-A1']['wide_any']['default']['all']['rate']"),
    ("v7s2o_exact_pct", "Refinement from the true free coordinates (%)", "100*d['ours']['O-A1']['exact']['default']['all']['rate']"),
]


def show(v, ex):
    if ex.endswith("['p']"):
        return f"{v:.2g}" if v >= 0.01 else f"{v:.1e}"
    return f"{v:.1f}" if isinstance(v, float) else str(v)


add = []
for id_, q, ex in NEW:
    if f'id = "{id_}"' in text:
        continue
    v = eval(ex, {"d": d})
    pr = show(v, ex)
    chk, tol = ("approx", max(1e-12, 0.05 * abs(v))) if ex.endswith("['p']") else (("approx", 0.051) if isinstance(v, float) else ("eq", 0))
    add.append("\n".join(["[[claim]]", f'id = "{id_}"', 'section = "Inversion / solver oracle, recovered cell (v7 SI, 2026-12-09)"',
                          'v6 = "none"', 'v7 = "si"', f"quantity = '{q}'", f'printed = "{pr}"', f'value = "{pr}"',
                          'status = "match"' if not ex.endswith("['p']") else 'status = "match"', f'data = "{S}"',
                          f'key = "{ex}"', f'extract = "{ex}"', f'check = "{chk}"', f"expected = {float(v)!r}",
                          f"tol = {tol!r}", 'script = "inversion/scripts/stage2_oracle_summary_20261201.py"',
                          'run = "XTALDIST_INV=<merged_inv> python scripts/stage2_oracle_summary_20261201.py --root <merged_inv>/stage2_solver --out results/20261209c/stage2_oracle_summary.json"',
                          'env = "orb_env"']) + ("\nprinted_tex = \"\"" if False else "") + "\n")
if add:
    text += "\n# ───────── 2026-12-09: solver oracle on the rerun cells (v7 SI) ─────────\n\n" + "\n".join(add)
TOML.write_text(text)
print(st, f"{len(add)} new")
for c in changed:
    print("  ", *c)
