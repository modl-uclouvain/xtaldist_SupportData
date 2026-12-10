"""Register the values printed in the v7 generation paragraph (iteration 8, 2026-12-08).

New: novelty, uniqueness and stable fraction among valid, ordered samples for the MP-20 flow model (T = 0.6), MatterGen
trained on MP-20 (xtalmet samples) and the solid-solution orderings of the Alex-MP-20 flow decodes, from
inversion/results/20261201/table5_criteria.json (inversion/scripts/table5_criteria_20261205.py).
Printed in v7 (v7 = "main"); check_claims --tex reads v6, so the text check skips them and the data check runs.
Also sets the v6amd_* AUCs now printed in v7 from not_printed to match.
Run from the repository root: python reproducibility/register_20261208_v7gen.py [--dry-run]
"""
import json
import re
import sys
from pathlib import Path

R = Path(__file__).resolve().parents[1]
TOML = R / "reproducibility" / "claims.toml"
DATA = "inversion/results/20261201/table5_criteria.json"
SCRIPT = "inversion/scripts/table5_criteria_20261205.py"
RUN = "XTALDIST_INV=<xtaldist_inv> python scripts/table5_criteria_20261205.py"
SEC = "Inversion / generation comparison (v7 paragraph, 2026-12-08)"
HEADER = "# ───────── 2026-12-08: v7 generation paragraph, criteria among valid ordered samples (iteration 8) ─────────"
d = json.load(open(R / DATA))
rows = (("mp20flow", "Ours MP-20 T0.6, raw", "MP-20 flow model (T = 0.6, search)",
         (("novel_union", "novelty"), ("unique", "uniqueness"))),
        ("mattergen_mp20", "MatterGen (MP-20)", "MatterGen trained on MP-20 (xtalmet samples)",
         (("novel_union", "novelty"), ("unique", "uniqueness"), ("stable", "stable"))),
        ("ss", "Ours Alex-MP-20, solid solution", "Alex-MP-20 flow, solid-solution orderings",
         (("novel_union", "novelty"), ("unique", "uniqueness"), ("stable", "stable"))))
text = TOML.read_text()
out = []
for tag, row, lab, crits in rows:
    for k, name in crits:
        id_ = f"v7gen_{tag}_vo_{name}"
        if f'id = "{id_}"' in text:
            continue
        v = d[row]["vo"][k]
        ex = f"d['{row}']['vo']['{k}']"
        out.append("\n".join([
            "[[claim]]", f'id = "{id_}"', f'section = "{SEC}"', 'v6 = "none"', 'v7 = "main"',
            f"quantity = '{lab}: {name} among valid ordered samples (%)'", f'printed = "{v:.1f}"',
            f'value = "{v:.1f}"', 'status = "match"', f'data = "{DATA}"', f'key = "{ex}"', f'extract = "{ex}"',
            'check = "approx"', f"expected = {v!r}", "tol = 0.051", f'script = "{SCRIPT}"', f'run = "{RUN}"',
            'env = "orb_env"']) + "\n")
# v6amd values printed in v7 (Alex-MP-20 flow)
printed = {"v6amd_alex_d_nn": "0.77", "v6amd_alex_d_nn_amd": "0.69", "v6amd_alex_R_formula": "0.984",
           "v6amd_alex_AMD_formula": "0.963", "v6amd_alex_after_p": "<0.001"}
n_upd = 0
for id_, pr in printed.items():
    pat = re.compile(r'(id = "' + re.escape(id_) + r'"\n(?:(?!\[\[claim\]\]).*\n)*?)printed = ""\n((?:(?!\[\[claim\]\]).*\n)*?)status = "not_printed"')
    text, n = pat.subn(lambda m: m.group(1) + f'printed = "{pr}"\nv7 = "main"\n' + m.group(2) + 'status = "match"', text)
    assert n == 1, id_
    n_upd += n
print(f"{len(out)} new claims, {n_upd} statuses set to match")
if "--dry-run" not in sys.argv:
    if out:
        text = text + "\n" + HEADER + "\n\n" + "\n".join(out)
    TOML.write_text(text)
