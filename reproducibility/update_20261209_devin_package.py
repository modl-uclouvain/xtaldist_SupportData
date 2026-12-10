"""Claims bookkeeping for the Devin rewrite package applied to v7 (2026-12-09).

1. Units convention (prose percentages): copy fractions and the ADiT StructureMatcher match fractions are printed as
   percentages; `printed` becomes the percentage form (data and expected unchanged, they stay fractions).
2. Table tab:recon_by_n moved to the SI: every fin_table_* claim gets v7 = "si".
3. Other claims missing from the main text after the rewrite: v7 = "si" if the printed value is in supplementary_v7,
   else "cut" (values the previous main text contained only by coincidence or in text that was removed).
4. New registrations: Gaussian-sampler distance ratio at the main-text precision (2.86), ADiT near-and-relaxed share
   in percent (31%), the 916 duplicate-free evaluation structures, xtalmet set size (10,000) and MP-20 test split size
   (9,046) from benchmarks/novelty_distance/data/eval_set_sizes.json (eval_set_sizes_20261209.py).
Run from the repository root: python reproducibility/update_20261209_devin_package.py
"""
import json
import re
import subprocess
import sys
from pathlib import Path

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R / "reproducibility"))
import check_claims as K  # noqa: E402

TOML = R / "reproducibility" / "claims.toml"
PCT = ["eval_adit_sm_before_sm", "eval_adit_sm_after_sm"] + [f"copy_fraction_{g}" for g in (
    "gen_adit", "gen_chemeleon", "gen_diffcsppp", "gen_diffcsp", "gen_mattergen", "gen_cdvae", "test")]
C = {c["id"]: c for c in K.load_claims()}
blocks = TOML.read_text().split("\n[[claim]]\n")


def setfield(b, key, val):
    if re.search(rf'\n{key} = "[^"]*"', "\n" + b):
        return re.sub(rf'(\n){key} = "[^"]*"', rf'\1{key} = "{val}"', "\n" + b, count=1)[1:]
    return re.sub(r'(\nv6 = "[^"]*")', rf'\1\n{key} = "{val}"', "\n" + b, count=1)[1:]


si = K.norm("\n".join(re.sub(r"(?<!\\)%.*", "", l) for l in (R / "Paper/supplementary_v7.tex").read_text().splitlines()))
out = subprocess.run([sys.executable, str(R / "reproducibility/check_claims.py"), "--tex"], capture_output=True,
                     text=True, cwd=R).stdout
missing = {l.split()[1] for l in out.splitlines() if l.startswith("NOTINTEX")}
st = {"pct": 0, "fin_table_si": 0, "si": 0, "cut": 0}
for i, b in enumerate(blocks):
    m = re.search(r'id = "([^"]+)"', b)
    if not m:
        continue
    cid = m.group(1)
    if cid in PCT:
        v = K.extract(C[cid])
        b = setfield(b, "printed", f"{round(100 * float(v))}%"); st["pct"] += 1
    elif cid.startswith("fin_table_") and C[cid]["status"] == "match":
        b = setfield(b, "v7", "si"); st["fin_table_si"] += 1
    elif cid in missing:
        parts = K.tex_parts(C[cid])
        loc = "si" if all(K.norm(p) in si for p in parts) else "cut"
        b = setfield(b, "v7", loc); st[loc] += 1
    blocks[i] = b
text = "\n[[claim]]\n".join(blocks)

# new registrations
sizes = json.load(open(R / "benchmarks/novelty_distance/data/eval_set_sizes.json"))
NEW = [
    ("v7_gauss_dnn_ratio_main", "Gaussian sampler: median distance to nearest training vector / unseen test crystals",
     "2.86", C["l3_gauss_dnn_ratio"]["data"], C["l3_gauss_dnn_ratio"]["extract"], "approx", 0.005,
     C["l3_gauss_dnn_ratio"].get("script", ""), C["l3_gauss_dnn_ratio"].get("run", ""), "main"),
    ("v7_two_axis_adit_near_relaxed_pct", "ADiT share close to training and already relaxed (t = 0.03), percent",
     "31%", C["tab_two_axis_gen_adit_near_relaxed"]["data"], C["tab_two_axis_gen_adit_near_relaxed"]["extract"],
     "approx", 0.005, C["tab_two_axis_gen_adit_near_relaxed"].get("script", ""),
     C["tab_two_axis_gen_adit_near_relaxed"].get("run", ""), "main"),
    ("v7_nodup_eval_n", "Evaluation structures without a StructureMatcher duplicate in the training split", "916",
     "inversion/results/20261209b/summary_final_retr_nodup.json", "d['overall_without_train_duplicates']['n']", "eq",
     0, "inversion/scripts/recon_summary.py", "inversion/scripts/run_inversion_summaries.sh", "main"),
    ("v7_xtalmet_set_size", "Structures per generator in the xtalmet release", "10{,}000",
     "benchmarks/novelty_distance/data/eval_set_sizes.json", "min(d['xtalmet'].values())", "eq", 0,
     "benchmarks/novelty_distance/eval_set_sizes_20261209.py", "python benchmarks/novelty_distance/eval_set_sizes_20261209.py", "methods"),
    ("v7_mp20_test_size", "MP-20 test split size", "9{,}046", "benchmarks/novelty_distance/data/eval_set_sizes.json",
     "d['mp20']['test']", "eq", 0, "benchmarks/novelty_distance/eval_set_sizes_20261209.py",
     "python benchmarks/novelty_distance/eval_set_sizes_20261209.py", "methods"),
]
assert max(sizes["xtalmet"].values()) == min(sizes["xtalmet"].values()) == 10000
add = []
for id_, q, pr, data, ex, chk, tol, scr, run, loc in NEW:
    if f'id = "{id_}"' in text:
        continue
    v = eval(ex, {"d": json.load(open(R / data))}) if data.endswith(".json") else None
    exp = float(v) if chk == "approx" else int(v)
    add.append("\n".join(["[[claim]]", f'id = "{id_}"', 'section = "v7 rewrite package (2026-12-09)"', 'v6 = "none"',
                          f'v7 = "{loc}"', f"quantity = '{q}'", f'printed = "{pr}"', f'value = "{pr}"',
                          'status = "match"', f'data = "{data}"', f'key = "{ex}"', f'extract = "{ex}"',
                          f'check = "{chk}"', f"expected = {exp!r}", f"tol = {tol}", f'script = "{scr}"',
                          f'run = "{run}"']) + "\n")
if add:
    text += "\n# ───────── 2026-12-09: numbers new in the v7 rewrite package ─────────\n\n" + "\n".join(add)
TOML.write_text(text)
print(st, f"{len(add)} new claims")
