"""Adopt the flow / sampler lattice-recovery rerun (2026-12-10) in the claims registry.

Summaries regenerated on the flow overlay by inversion/latfix_20261207/run_flow_summaries.sh MODE=new ->
inversion/results/20261210/ (the same driver on the original run directory reproduces 215 of 217 registered claims
exactly; the other two are the MatterGen Alex-MP-20 bootstrap interval, equal at the printed precision). Every claim
on latent_sampling_summary_660.json (20261127) or on generator_comparison / table5_criteria / generator_reward_signals
/ generator_conditional_breakdown / generator_reward_signals_amd (20261201) is repointed to 20261210 and its value,
printed form (previous precision) and expected value updated. Claims whose category disappears (no cell: 0) become
not_printed. The solid-solution row of Table 5 (printed but not registered before) is registered.
Run from the repository root: python reproducibility/update_20261210_flow.py
"""
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from update_20261208_latfix import fmt  # noqa: E402

R = Path(__file__).resolve().parents[1]
TOML = R / "reproducibility" / "claims.toml"
NEW = "inversion/results/20261210"
OLD = {"inversion/results/20261127/latent_sampling_summary_660.json", "inversion/results/20261201/generator_comparison.json",
       "inversion/results/20261201/table5_criteria.json", "inversion/results/20261201/generator_reward_signals.json",
       "inversion/results/20261201/generator_conditional_breakdown.json",
       "inversion/results/20261201/generator_reward_signals_amd.json"}
NOT_PRINTED = {"l3_gauss_no_cell", "l3_flow_no_cell"}
blocks = TOML.read_text().split("\n[[claim]]\n")
cache, st, changed = {}, {"repointed": 0, "updated": 0, "not_printed": 0}, []
for i, b in enumerate(blocks):
    m = re.search(r'\ndata = "([^"]+)"', "\n" + b)
    if not m or m.group(1) not in OLD:
        continue
    p = m.group(1); newp = f"{NEW}/{Path(p).name}"
    cid = re.search(r'id = "([^"]+)"', b).group(1)
    ext = re.search(r'\nextract = "((?:[^"\\]|\\.)*)"', "\n" + b).group(1).encode().decode("unicode_escape")
    printed = re.search(r'\nprinted = "((?:[^"\\]|\\.)*)"', "\n" + b).group(1)
    for q in (p, newp):
        cache.setdefault(q, json.loads((R / q).read_text()))
    old, new = eval(ext, {"d": cache[p]}), eval(ext, {"d": cache[newp]})
    b = b.replace(f'data = "{p}"', f'data = "{newp}"')
    if old != new:
        b = re.sub(r"\nexpected = [^\n]*", lambda _: f"\nexpected = {json.dumps(new) if isinstance(new, list) else float(new)!r}" if not isinstance(new, list) else f"\nexpected = {json.dumps(new)}", b)
        if cid in NOT_PRINTED:
            b = re.sub(r'\nstatus = "[^"]*"', lambda _: '\nstatus = "not_printed"', b)
            b += '\nnote_v7 = "2026-12-10: 0 after the lattice-recovery rerun (every sampled vector has a cell)"'
            st["not_printed"] += 1
        elif printed and not isinstance(new, (list, dict)) and fmt(printed, float(new)) is not None:
            pr = fmt(printed, float(new))
            b = re.sub(r'\nprinted = "[^"\n]*"', lambda _: f'\nprinted = "{pr}"', b)
            b = re.sub(r'\nvalue = "[^"\n]*"', lambda _: f'\nvalue = "{pr}"', b)
            changed.append((cid, printed, pr))
        else:
            changed.append((cid, printed, "MANUAL " + str(new)[:30]))
        st["updated"] += 1
    else:
        st["repointed"] += 1
    blocks[i] = b
text = "\n[[claim]]\n".join(blocks)
# solid-solution row of Table 5
D = f"{NEW}/generator_comparison.json"; T = f"{NEW}/table5_criteria.json"
g, t = json.loads((R / D).read_text()), json.loads((R / T).read_text())
ss = "d['flow_search']['solid_solution']['residual']"
ROW = [("v7t5_ss_vo", "Table 5 solid-solution row: valid, ordered (%)", D, f"100*{ss}['valid_ordered_frac']"),
       ("v7t5_ss_newown", "Table 5 solid-solution row: new vs own training (%)", D, f"100*{ss}['new_own_frac']"),
       ("v7t5_ss_rate", "Table 5 solid-solution row: rate per sampled vector (%)", D, f"100*{ss}['rate_union']"),
       ("v7t5_ss_cond", "Table 5 solid-solution row: rate among valid, ordered decodes (%)", D, f"100*{ss}['conditional']['rate_union']")]
add = []
for id_, q, data, ex in ROW:
    if f'id = "{id_}"' in text:
        continue
    v = eval(ex, {"d": g})
    add.append("\n".join(["[[claim]]", f'id = "{id_}"', 'section = "Inversion / generation comparison (v7, 2026-12-10)"',
                          'v6 = "none"', 'v7 = "main"', f"quantity = '{q}'", f'printed = "{v:.1f}"', f'value = "{v:.1f}"',
                          'status = "match"', f'data = "{data}"', f'key = "{ex}"', f'extract = "{ex}"', 'check = "approx"',
                          f"expected = {v!r}", "tol = 0.051", 'script = "inversion/latfix_20261207/run_flow_summaries.sh"',
                          'run = "MODE=new bash inversion/latfix_20261207/run_flow_summaries.sh"', 'env = "orb_env"']) + "\n")
if add:
    text += "\n# ───────── 2026-12-10: Table 5 solid-solution row ─────────\n\n" + "\n".join(add)
TOML.write_text(text)
print(st, len(add), "new")
for c in changed:
    if c[2].startswith("MANUAL"):
        print("  ", *c)
