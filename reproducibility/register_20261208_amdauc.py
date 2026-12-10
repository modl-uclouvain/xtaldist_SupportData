"""Register the R-versus-AMD novelty-signal comparison (2026-12-08) as not yet printed in the paper.

Source: inversion/results/20261201/generator_reward_signals_amd.json
(inversion/scripts/generator_reward_signals_amd_20261208.py). For both flow models: AUC of novelty after decoding for
the R distance and the AMD distance before decoding and after decoding (same reduced formula, the setting of the
Chemeleon2 novelty reward), the formula-only baseline, and the paired bootstrap differences with p-values.
Run from the repository root: python reproducibility/register_20261208_amdauc.py [--dry-run]
"""
import json
import sys
from pathlib import Path

R = Path(__file__).resolve().parents[1]
TOML = R / "reproducibility" / "claims.toml"
HEADER = "# ───────── 2026-12-08: novelty signals of R against the AMD on decoded flow samples (not printed) ─────────"
DATA = "inversion/results/20261201/generator_reward_signals_amd.json"
SCRIPT = "inversion/scripts/generator_reward_signals_amd_20261208.py"
RUN = ("XTALDIST_INV=<xtaldist_inv> python scripts/generator_reward_signals_amd_20261208.py "
       "results/20261201/generator_reward_signals_amd.json --n-jobs 32")
SEC = "Inversion / reward signals, R against AMD (v6, 2026-12-08)"
d = json.load(open(R / DATA))

entries = []  # (id, quantity, printed, extract, expected, tol)
for kind, lab in (("alex", "Alex-MP-20 flow"), ("mp20_t0.6", "MP-20 flow, T = 0.6")):
    tag = "alex" if kind == "alex" else "mp20"
    for stage, sig, q in (("before_decoding", "d_nn", "AUC novelty, R_ext distance before decoding"),
                          ("before_decoding", "d_nn_amd", "AUC novelty, geometric AMD block distance before decoding"),
                          ("after_decoding", "R_formula", "AUC novelty, same-formula R distance after decoding"),
                          ("after_decoding", "AMD_formula", "AUC novelty, same-formula AMD distance after decoding"),
                          ("after_decoding", "formula_only", "AUC novelty, no same-formula training structure")):
        v = d[kind][stage][sig]["auc"]
        entries.append((f"v6amd_{tag}_{sig}", f"{lab}: {q}", f"{v:.3f}", f"d['{kind}']['{stage}']['{sig}']['auc']",
                        v, 0.0005))
    for stage, key, q in (("before_decoding", "paired_d_nn_minus_d_nn_amd", "before decoding, R minus AMD"),
                          ("after_decoding", "paired_R_minus_AMD", "after decoding, R minus AMD")):
        pv = d[kind][stage][key]
        st = "before" if stage.startswith("before") else "after"
        entries.append((f"v6amd_{tag}_{st}_diff", f"{lab}: paired AUC difference, {q}", f"{pv['diff']:.3f}",
                        f"d['{kind}']['{stage}']['{key}']['diff']", pv["diff"], 0.0005))
        for i, side in ((0, "lo"), (1, "hi")):
            entries.append((f"v6amd_{tag}_{st}_diff_{side}", f"{lab}: paired AUC difference {side} 95 %, {q}",
                            f"{pv['ci95'][i]:.3f}", f"d['{kind}']['{stage}']['{key}']['ci95'][{i}]", pv["ci95"][i],
                            0.0005))
        p = pv["p_two_sided"]
        entries.append((f"v6amd_{tag}_{st}_p", f"{lab}: paired bootstrap p (two-sided; floor 1/n_boot = no resample with the AMD ahead), {q}", f"{p:.2g}",
                        f"d['{kind}']['{stage}']['{key}']['p_two_sided']", p, max(1e-12, 0.05 * abs(p))))

existing = TOML.read_text()
out = []
for id_, q, pr, ex, exp, tol in entries:
    if f'id = "{id_}"' in existing:
        continue
    out.append("\n".join([
        "[[claim]]", f'id = "{id_}"', f'section = "{SEC}"', 'v6 = "none"', "paper_line = 0", f"quantity = '{q}'",
        'printed = ""', f'value = "{pr}"', 'status = "not_printed"', f'data = "{DATA}"', f'key = "{ex}"',
        f'extract = "{ex}"', 'check = "approx"', f"expected = {exp!r}", f"tol = {tol!r}", f'script = "{SCRIPT}"',
        f'run = "{RUN}"', 'env = "novelty_env"']) + "\n")
print(f"{len(out)} new claims")
if "--dry-run" not in sys.argv and out:
    with TOML.open("a") as fh:
        fh.write("\n" + HEADER + "\n\n" + "\n".join(out))
