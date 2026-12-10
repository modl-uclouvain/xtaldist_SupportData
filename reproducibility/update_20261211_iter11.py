"""Claims for paper v7 revision iteration 11 (2026-12-11, review of iteration 10 with Devin).

- Chemical residual dropped from the paper (author ruling): its claims become v7 = "cut".
- Gaussian distance ratio printed as 2.86 in the SI as in the main text.
- LeMat sentence of the SI: the fraction of the 308 structures that match no LeMat entry (82 %) replaces the
  per-vector rate (19.2 %); new claim lemat_pool_absent_frac_pct.
- SI baselines paragraph prints the interpolation and Gaussian rates per vector (search): their claims become v7 "si".
Run from the repository root: python reproducibility/update_20261211_iter11.py
"""
import json
import re
from pathlib import Path

R = Path(__file__).resolve().parents[1]
TOML = R / "reproducibility" / "claims.toml"
NOTE = {"v6rs_reschem_vo_auc": "2026-12-11: chemical residual dropped from the paper (author ruling, iteration 11)",
        "v6rs_reschem_besthalf_sun": "2026-12-11: chemical residual dropped from the paper (author ruling, iteration 11)",
        "lemat_pool_mace01_absent_pct": "2026-12-11: replaced in the SI by lemat_pool_absent_frac_pct (82 %)"}
LOC = {**{k: "cut" for k in NOTE},
       **{k: "si" for k in ("v6_local_search_rate", "v6_local_search_rate_lo", "v6_local_search_rate_hi",
                            "v6_gauss_search_rate", "v6_gauss_search_rate_lo", "v6_gauss_search_rate_hi")}}
PRINTED = {"l3_gauss_dnn_ratio": ("2.86", 0.006)}

blocks = TOML.read_text().split("\n[[claim]]\n")
seen = set()
for i, b in enumerate(blocks):
    m = re.search(r'id = "([^"]+)"', b)
    if not m:
        continue
    cid = m.group(1)
    if cid in LOC:
        if re.search(r'\nv7 = "', "\n" + b):
            b = re.sub(r'\nv7 = "[^"]*"', lambda _: f'\nv7 = "{LOC[cid]}"', b)
        else:
            b = re.sub(r'(\nv6 = "[^"]*")', lambda mm: mm.group(1) + f'\nv7 = "{LOC[cid]}"', b, count=1)
        if cid in NOTE:
            b += f'\nnote_v7 = "{NOTE[cid]}"'
        seen.add(cid)
    if cid in PRINTED:
        pr, tol = PRINTED[cid]
        b = re.sub(r'\nprinted = "[^"]*"', lambda _: f'\nprinted = "{pr}"', b)
        b = re.sub(r'\nvalue = "[^"]*"', lambda _: f'\nvalue = "{pr}"', b)
        b = re.sub(r"\ntol = [^\n]*", lambda _: f"\ntol = {tol}", b)
        seen.add(cid)
    blocks[i] = b
missing = (set(LOC) | set(PRINTED)) - seen
assert not missing, missing
text = "\n[[claim]]\n".join(blocks)

D = "inversion/results/20261210_uma/summary.json"
s = "d['sets']['flow_t0.4+flow_t0.4_s1']"
ex = f"100*({s}['mace_below_0.1']-{s}['mace_below_0.1_in_lemat'])/{s}['mace_below_0.1']"
v = eval(ex, {"d": json.loads((R / D).read_text())})
if 'id = "lemat_pool_absent_frac_pct"' not in text:
    text += "\n".join([
        "\n# ───────── 2026-12-11: iteration 11 ─────────\n", "[[claim]]", 'id = "lemat_pool_absent_frac_pct"',
        'section = "Inversion / latent space, UMA and LeMat"', 'v6 = "none"', 'v7 = "si"',
        "quantity = 'share of the new (Alex-MP-20 train), unique, valid, ordered retrieval decodes within 0.1 eV/atom "
        "of the MACE hull that match no LeMat-Bulk entry (%)'",
        f'printed = "{v:.0f}"', f'value = "{v:.0f}"', 'status = "match"', f'data = "{D}"', f'key = "{ex}"',
        f'extract = "{ex}"', 'check = "approx"', f"expected = {v!r}", "tol = 0.51",
        'script = "inversion/latent/uma_lemat.py"',
        'run = "latfix_20261207/seed_uma.py; uma_lemat.py collect/novelty/refs (xtaldist_env), relax (uma_env, '
        'latfix_20261207/uma_relax_node.sh), hull on the flow overlay -> results/20261210_uma/summary.json"',
        'env = "uma_env"', 'job = "prep 17332526, relax 17332527_0-3 + 17337791 + 17337792, hull 17332528"']) + "\n"
TOML.write_text(text)
print(f"locations {len(LOC)}, printed {len(PRINTED)}, lemat_pool_absent_frac_pct = {v:.2f}")
