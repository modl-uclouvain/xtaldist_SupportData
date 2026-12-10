"""Adopt the noise-test (L1) lattice-recovery rerun (2026-12-09) in the claims registry.

Summaries regenerated on the overlay with eval, held-out, T3 and L1 substituted (build_merged.py, 2026-12-09) ->
inversion/results/20261209b/. Claims on the five 20261209 summaries are repointed to 20261209b (only the L1 values
change; the oracle claims stay on their previous files). The no-cell counts of the noise test are 0 at every noise
level after the rerun; that sentence and table row are removed from the text, so these claims become not_printed.
Run from the repository root: python reproducibility/update_20261209b_l1.py [--dry-run]
"""
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from update_20261208_latfix import fmt  # noqa: E402

R = Path(__file__).resolve().parents[1]
TOML = R / "reproducibility" / "claims.toml"
NAMES = {"final_inversion_summary.json", "summary_final_search_nodup.json", "summary_final_retr_nodup.json",
         "heldout_summary.json", "stage2_pipeline_summary.json"}
OLD, NEW = "inversion/results/20261209", "inversion/results/20261209b"
NOT_PRINTED = {"l1f_nocell_0.0", "l1f_nocell_0.01", "l1f_nocell_0.03", "l1f_nocell_0.1"}

blocks = TOML.read_text().split("\n[[claim]]\n")
cache, st, changed = {}, {"repointed": 0, "updated": 0, "not_printed": 0}, []
for bi, b in enumerate(blocks):
    m = re.search(r'\ndata = "([^"]+)"', "\n" + b)
    if not m or Path(m.group(1)).name not in NAMES or str(Path(m.group(1)).parent) != OLD:
        continue
    p, newp = m.group(1), f"{NEW}/{Path(m.group(1)).name}"
    cid = re.search(r'id = "([^"]+)"', b).group(1)
    ext = re.search(r'\nextract = "((?:[^"\\]|\\.)*)"', "\n" + b).group(1).encode().decode("unicode_escape")
    printed = re.search(r'\nprinted = "((?:[^"\\]|\\.)*)"', "\n" + b).group(1)
    for q in (p, newp):
        cache.setdefault(q, json.loads((R / q).read_text()))
    old, new = eval(ext, {"d": cache[p]}), eval(ext, {"d": cache[newp]})
    b = b.replace(f'data = "{p}"', f'data = "{newp}"')
    if old != new:
        b = re.sub(r"\nexpected = [^\n]*", f"\nexpected = {float(new)!r}", b)
        if cid in NOT_PRINTED:
            b = re.sub(r'\nstatus = "[^"]*"', '\nstatus = "not_printed"', b)
            b = re.sub(r'\nprinted = "[^"\n]*"', f'\nprinted = ""', b)
            b = re.sub(r'\nvalue = "[^"\n]*"', f'\nvalue = "{new}"', b)
            b += '\nnote_v7 = "2026-12-09: 0 after the noise-test lattice-recovery rerun; row removed from the text"'
            st["not_printed"] += 1
        else:
            pr = fmt(printed, float(new))
            b = re.sub(r'\nprinted = "[^"\n]*"', f'\nprinted = "{pr}"', b)
            b = re.sub(r'\nvalue = "[^"\n]*"', f'\nvalue = "{pr}"', b)
            st["updated"] += 1
            changed.append((cid, printed, pr))
    else:
        st["repointed"] += 1
    blocks[bi] = b
print(st)
for c in changed:
    print("  ", *c)
if "--dry-run" not in sys.argv:
    TOML.write_text("\n[[claim]]\n".join(blocks))
