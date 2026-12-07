"""Register the lattice-fix rerun values (2026-12-07) as not yet printed in the paper.

Source: inversion/results/20261207/latfix_summary.json (inversion/scripts/latfix_summary_20261207.py).
Run from the repository root: python reproducibility/register_20261207_latfix.py [--dry-run]
"""
import json
import sys
from pathlib import Path

R = Path(__file__).resolve().parents[1]
TOML = R / "reproducibility" / "claims.toml"
HEADER = "# ───────── 2026-12-07: decoder evaluation with the revised lattice recovery (not printed) ─────────"
DATA = "inversion/results/20261207/latfix_summary.json"
SCRIPT = "inversion/scripts/latfix_summary_20261207.py"
RUN = "python scripts/latfix_summary_20261207.py --out results/20261207/latfix_summary.json"
JOB = "latfix chain 17302432-37, 17302793 (xtaldist_inv/latfix_20261207)"
SEC = "Inversion / lattice recovery rerun (v6, 2026-12-07)"
d = json.load(open(R / DATA))

entries = []  # (id, quantity, value string, extract, tol, expected)
for c, name in (("search", "search only"), ("retr", "with retrieval"), ("s2", "stage-2 solver")):
    for when in ("before", "after"):
        rate = d[c][when]["rate"]
        entries.append((f"latfix_{c}_{when}_rate", f"{name}, success on 950 rows, {when} the rerun (%)",
                        f"{100 * rate:.1f}", f"100*d['{c}']['{when}']['rate']", 0.051, 100 * rate))
        entries.append((f"latfix_{c}_{when}_success", f"{name}, successes on 950 rows, {when} the rerun",
                        str(d[c][when]["success"]), f"d['{c}']['{when}']['success']", 0, d[c][when]["success"]))
for k in ("old_recovered", "new_recovered", "old_true_cell", "new_true_cell", "rows_changed"):
    entries.append((f"latfix_lattice_{k}", f"evaluation cells: {k.replace('_', ' ')} (of 950)", str(d["lattice"][k]),
                    f"d['lattice']['{k}']", 0, d["lattice"][k]))

existing = TOML.read_text()
out = []
for id_, q, val, ex, tol, exp in entries:
    if f'id = "{id_}"' in existing:
        continue
    out.append("\n".join([
        "[[claim]]", f'id = "{id_}"', f'section = "{SEC}"', 'v6 = "none"', "paper_line = 0", f"quantity = '{q}'",
        'printed = ""', f'value = "{val}"', 'status = "not_printed"', f'data = "{DATA}"', f'key = "{ex}"',
        f'extract = "{ex}"', 'check = "approx"', f"expected = {exp!r}", f"tol = {tol!r}", f'script = "{SCRIPT}"',
        f'run = "{RUN}"', 'env = "orb_env"', f'job = "{JOB}"']) + "\n")
print(f"{len(out)} new claims")
if "--dry-run" not in sys.argv and out:
    with TOML.open("a") as fh:
        fh.write("\n" + HEADER + "\n\n" + "\n".join(out))
