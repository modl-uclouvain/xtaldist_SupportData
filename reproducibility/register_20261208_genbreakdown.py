"""Register the conditional breakdown printed in the v6 generation paragraph (paper_v6.tex, "among these the rate is
38.8%, with novelty ... uniqueness ... stable fraction ..."), verified 2026-12-08 on a Devin handoff
(reports/v6/CLAUDE_verify_flow_conditional_breakdown_20261207.md).
Source: inversion/results/20261201/generator_conditional_breakdown.json.
Run from the repository root: python reproducibility/register_20261208_genbreakdown.py [--dry-run]
"""
import json
import sys
from pathlib import Path

R = Path(__file__).resolve().parents[1]
TOML = R / "reproducibility" / "claims.toml"
HEADER = "# ───────── 2026-12-08: novelty, uniqueness, stable fraction among valid ordered decodes (generation paragraph) ─────────"
DATA = "inversion/results/20261201/generator_conditional_breakdown.json"
SCRIPT = "inversion/scripts/generator_conditional_breakdown_20261207.py"
RUN = "XTALDIST_INV=<xtaldist_inv> python scripts/generator_conditional_breakdown_20261207.py results/20261201/generator_conditional_breakdown.json"
SEC = "Inversion / generation comparison (v6 paragraph)"
d = json.load(open(R / DATA))
entries = []
for row, tag, label in (("flow_search", "flow", "flow model (search)"), ("ext_mattergen_alex", "mattergen_alex", "MatterGen, Alex-MP-20")):
    for f, q in (("novelty_union_frac", "novelty"), ("uniqueness_frac", "uniqueness"), ("stable_frac", "stable fraction")):
        v = 100 * d[row][f]
        entries.append((f"v6gen_{tag}_vo_{f.replace('_frac', '')}", f"{label}: {q} among valid ordered decodes (%)",
                        f"{v:.1f}", f"100*d['{row}']['{f}']", v))
existing = TOML.read_text()
out = []
for id_, q, pr, ex, exp in entries:
    if f'id = "{id_}"' in existing:
        continue
    out.append("\n".join(["[[claim]]", f'id = "{id_}"', f'section = "{SEC}"', 'v6 = "main"', f"quantity = '{q}'",
                          f'printed = "{pr}"', f'value = "{pr}"', 'status = "match"', f'data = "{DATA}"', f'key = "{ex}"',
                          f'extract = "{ex}"', 'check = "approx"', f"expected = {exp!r}", "tol = 0.051",
                          f'script = "{SCRIPT}"', f'run = "{RUN}"', 'env = "orb_env"']) + "\n")
print(f"{len(out)} new claims")
if "--dry-run" not in sys.argv and out:
    with TOML.open("a") as fh:
        fh.write("\n" + HEADER + "\n\n" + "\n".join(out))
