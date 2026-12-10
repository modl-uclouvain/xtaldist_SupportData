"""Adopt the graded-recovery rerun on the lattice-fix overlay (2026-12-09) in the claims registry.

graded_recovery.py --runs final with GRADED_OUT=out_final_latfix on xtaldist_inv/latfix_20261207/merged_inv (relax stage
redone for the entries lost while the overlay was rebuilt; session register section 16). Every claim on
out_final/graded_summary.json is repointed to out_final_latfix/graded_summary.json and updated at its printed precision;
all are printed in the SI near-miss paragraph (v7 = "si"). gr_eval_controls_min is the minimum over the two evaluation
runs (49, with retrieval; the text gives 49 with retrieval and 50 without). New: gr_eval_search_strict (64.9).
Run from the repository root: python reproducibility/update_20261209d_graded.py
"""
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from update_20261208_latfix import fmt  # noqa: E402

R = Path(__file__).resolve().parents[1]
TOML = R / "reproducibility" / "claims.toml"
OLD = "inversion/diagnostics/graded_recovery/out_final/graded_summary.json"
NEW = "inversion/diagnostics/graded_recovery/out_final_latfix/graded_summary.json"
do, dn = json.loads((R / OLD).read_text()), json.loads((R / NEW).read_text())
blocks = TOML.read_text().split("\n[[claim]]\n")
st = {"updated": 0, "repointed": 0}
for i, b in enumerate(blocks):
    if f'data = "{OLD}"' not in b:
        continue
    ext = re.search(r'\nextract = "((?:[^"\\]|\\.)*)"', "\n" + b).group(1).encode().decode("unicode_escape")
    printed = re.search(r'\nprinted = "((?:[^"\\]|\\.)*)"', "\n" + b).group(1)
    a, v = eval(ext, {"d": do}), eval(ext, {"d": dn})
    b = b.replace(f'data = "{OLD}"', f'data = "{NEW}"')
    b = re.sub(r'\nv7 = "[^"]*"', '\nv7 = "si"', b) if 'v7 = "' in b else re.sub(r'(\nv6 = "[^"]*")', r'\1\nv7 = "si"', "\n" + b, count=1)[1:]
    if a != v:
        pr = fmt(printed, float(v))
        b = re.sub(r'\nprinted = "[^"\n]*"', lambda _: f'\nprinted = "{pr}"', b)
        b = re.sub(r'\nvalue = "[^"\n]*"', lambda _: f'\nvalue = "{pr}"', b)
        b = re.sub(r"\nexpected = [^\n]*", lambda _: f"\nexpected = {float(v)!r}", b)
        st["updated"] += 1
    else:
        st["repointed"] += 1
    blocks[i] = b
text = "\n[[claim]]\n".join(blocks)
if 'id = "gr_eval_search_strict"' not in text:
    v = 100 * dn["runs"]["eval_search"]["match_curve"][0]
    text += "\n" + "\n".join(["[[claim]]", 'id = "gr_eval_search_strict"', 'section = "Inversion / near misses (v7 SI)"',
                              'v6 = "none"', 'v7 = "si"', "quantity = 'Near misses: search, default tolerances (%)'",
                              f'printed = "{v:.1f}"', f'value = "{v:.1f}"', 'status = "match"', f'data = "{NEW}"',
                              "key = \"100*d['runs']['eval_search']['match_curve'][0]\"",
                              "extract = \"100*d['runs']['eval_search']['match_curve'][0]\"", 'check = "approx"',
                              f"expected = {v!r}", "tol = 0.051",
                              'script = "inversion/diagnostics/graded_recovery/graded_recovery.py"',
                              'run = "GRADED_OUT=out_final_latfix graded_recovery.py --runs final (index/sweep/relax/final)"',
                              'env = "orb_env"']) + "\n"
TOML.write_text(text)
print(st)
