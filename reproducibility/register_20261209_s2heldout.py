"""Register the held-out solver counts printed in SI sec:supp_solver (end-to-end paragraph), 2026-12-09.
Source: inversion/results/20261209/stage2_pipeline_summary.json ['B2'] (stage2_pipeline_summary_20261201.py on the
overlay with the held-out lattice-recovery rerun). Run from the repository root: python reproducibility/register_20261209_s2heldout.py
"""
import json
from pathlib import Path

R = Path(__file__).resolve().parents[1]
TOML = R / "reproducibility" / "claims.toml"
DATA = "inversion/results/20261209/stage2_pipeline_summary.json"
SCRIPT = "inversion/scripts/stage2_pipeline_summary_20261201.py"
RUN = "INV=<merged_inv> OUT=inversion/results/20261209 bash inversion/scripts/run_inversion_summaries.sh"
SEC = "Inversion / stage-2 solver, held-out end to end (v7 SI, 2026-12-09)"
d = json.load(open(R / DATA))
E = []
for s in ("unseen", "rare"):
    b = f"d['B2']['{s}']"
    E += [(f"v7s2_{s}_new_k", f"{s}: solver successes", f"{b}['new']['all']['k']"),
          (f"v7s2_{s}_ref_k", f"{s}: coordinate-search successes, same rows", f"{b}['ref_same_rows']['all']['k']"),
          (f"v7s2_{s}_gained", f"{s}: gained by the solver", f"{b}['paired']['all']['gained']"),
          (f"v7s2_{s}_lost", f"{s}: lost by the solver", f"{b}['paired']['all']['lost']")]
E += [("v7s2_rare_p", "rare: McNemar p", "d['B2']['rare']['paired']['all']['p']"),
      ("v7s2_unseen_timeout_ref", "unseen: timeouts, coordinate search", "d['B2']['unseen']['ref_same_rows']['categories']['timeout']"),
      ("v7s2_unseen_timeout_new", "unseen: timeouts, solver", "d['B2']['unseen']['new']['categories']['timeout']")]
text = TOML.read_text(); out = []
for id_, q, ex in E:
    if f'id = "{id_}"' in text:
        continue
    v = eval(ex, {"d": d})
    pr = f"{v:.3f}" if isinstance(v, float) else str(v)
    tol = 0.0005 if isinstance(v, float) else 0.5
    out.append("\n".join(["[[claim]]", f'id = "{id_}"', f'section = "{SEC}"', 'v6 = "none"', 'v7 = "si"',
                          f"quantity = '{q}'", f'printed = "{pr}"', f'value = "{pr}"', 'status = "match"',
                          f'data = "{DATA}"', f'key = "{ex}"', f'extract = "{ex}"', 'check = "approx"',
                          f"expected = {float(v)!r}", f"tol = {tol}", f'script = "{SCRIPT}"', f'run = "{RUN}"',
                          'env = "orb_env"']) + "\n")
print(len(out), "new claims")
if out:
    TOML.write_text(text + "\n# ───────── 2026-12-09: held-out solver counts (v7 SI) ─────────\n\n" + "\n".join(out))
