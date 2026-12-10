"""Register the completeness test with the 400 shortest lattice vectors and the cell volume (2026-12-10).
run_task1.py --k 50 --k-seed 400 --n-random 40 --volume (70,000 Alexandria structures; jobs 17329319, 17329569),
lattice_identity_check.py, summarise_identity_20261209.py -> results_kseed400_vol/identity_by_system.json.
Printed in the main-text completeness paragraph and the SI paragraph on cells not determined by the stored data.
Run from the repository root: python reproducibility/register_20261210_e5k400.py"""
import json
from pathlib import Path

R = Path(__file__).resolve().parents[1]
TOML = R / "reproducibility" / "claims.toml"
DATA = "benchmarks/completeness/task1_schiemann_recovery/results_kseed400_vol/identity_by_system.json"
d = json.loads((R / DATA).read_text())
E = [("e5v400_identical", "identical lattices (loose), 400 lengths and volume", "70{,}000", "d['total']['identical_loose']", "eq", 0, "main"),
     ("e5v400_identical_tight", "identical lattices (tight), 400 lengths and volume", "69{,}994", "d['total']['identical_tight']", "eq", 0, "si"),
     ("e5v400_time_median", "median recovery time (s), 400 lengths", "1.45", "d['total']['time_median_s']", "approx", 0.005, "si")]
text = TOML.read_text(); out = []
for id_, q, pr, ex, chk, tol, loc in E:
    if f'id = "{id_}"' in text:
        continue
    v = eval(ex, {"d": d})
    out.append("\n".join(["[[claim]]", f'id = "{id_}"', 'section = "Completeness / lattice recovery with the cell volume (v7, 2026-12-10)"',
                          'v6 = "none"', f'v7 = "{loc}"', f"quantity = '{q}'", f'printed = "{pr}"', f'value = "{pr}"',
                          'status = "match"', f'data = "{DATA}"', f'key = "{ex}"', f'extract = "{ex}"', f'check = "{chk}"',
                          f"expected = {float(v)!r}", f"tol = {tol}",
                          'script = "benchmarks/completeness/task1_schiemann_recovery/summarise_identity_20261209.py"',
                          'run = "run_task1.py --n-per-system 10000 --k 50 --k-seed 400 --n-random 40 --volume; lattice_identity_check.py; summarise_identity_20261209.py results_kseed400_vol"',
                          'env = "xtaldist_env"']) + "\n")
if out:
    TOML.write_text(text + "\n# ───────── 2026-12-10: lattice recovery with 400 lengths and the volume ─────────\n\n" + "\n".join(out))
print(len(out), "new claims")
