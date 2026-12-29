"""Register the confidence interval of the Table 5 solid-solution row (decision 2 of
reports/v6/DECISIONS_GM_review_20261211.md). Run from the repository root:
python reproducibility/register_20261211_gm_review.py
"""
import json
from pathlib import Path

R = Path(__file__).resolve().parents[1]
TOML = R / "reproducibility" / "claims.toml"
D = "inversion/results/20261210/generator_comparison.json"
d = json.loads((R / D).read_text())
text = TOML.read_text()
add = []
for i, (cid, q) in enumerate([("v7t5_ss_rate_lo", "lower"), ("v7t5_ss_rate_hi", "upper")]):
    if f'id = "{cid}"' in text:
        continue
    ex = f"100*d['flow_search']['solid_solution']['residual']['rate_union_ci'][{i}]"
    v = eval(ex, {"d": d})
    add.append("\n".join([
        "[[claim]]", f'id = "{cid}"', 'section = "Inversion / generation comparison (v7, 2026-12-11)"', 'v6 = "none"',
        'v7 = "main"', f"quantity = 'Table 5 solid-solution row: rate per sampled vector, 95% CI {q} bound (%)'",
        f'printed = "{v:.1f}"', f'value = "{v:.1f}"', 'status = "match"', f'data = "{D}"', f'key = "{ex}"',
        f'extract = "{ex}"', 'check = "approx"', f"expected = {v!r}", "tol = 0.051",
        'script = "inversion/latfix_20261207/run_flow_summaries.sh"',
        'run = "MODE=new bash inversion/latfix_20261207/run_flow_summaries.sh"', 'env = "orb_env"']) + "\n")
if add:
    TOML.write_text(text + "\n# ───────── 2026-12-11: GM review, Table 5 solid-solution interval ─────────\n\n" + "\n".join(add))
print(f"registered {len(add)}")
