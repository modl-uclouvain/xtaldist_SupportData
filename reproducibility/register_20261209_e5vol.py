"""Register the lattice-recovery completeness test rerun with the revised recover_lattice and the cell volume
(2026-12-09) and retire the claims of the previous runs.

Run: benchmarks/completeness/task1_schiemann_recovery/run_task1.py --k 50 --k-seed 50 --n-random 40 --volume
(70,000 Alexandria structures), lattice_identity_check.py, summarise_identity_20261209.py ->
results_kseed50_vol/identity_by_system.json. Claims printed in the main text (completeness paragraph) and the SI
(Lattice recovery, Table supp_schiemann, Cells not determined by the stored lattice data).
Retired (v7 = "cut"): e5_lattice_identity_k50, e5_lattice_recovery, e5_lattice_exceptions (previous recovery
function; the text no longer prints them). e5_lattice_identity_k400 stays until the 400-vector rerun replaces it.
Run from the repository root: python reproducibility/register_20261209_e5vol.py
"""
import json
import re
from pathlib import Path

R = Path(__file__).resolve().parents[1]
TOML = R / "reproducibility" / "claims.toml"
DATA = "benchmarks/completeness/task1_schiemann_recovery/results_kseed50_vol/identity_by_system.json"
SCRIPT = "benchmarks/completeness/task1_schiemann_recovery/summarise_identity_20261209.py"
RUN = ("run_task1.py --n-per-system 10000 --k 50 --k-seed 50 --n-random 40 --volume; lattice_identity_check.py; "
       "summarise_identity_20261209.py results_kseed50_vol")
SEC = "Completeness / lattice recovery with the cell volume (v7, 2026-12-09)"
d = json.loads((R / DATA).read_text())
SYS = ["cubic", "hexagonal", "monoclinic", "orthorhombic", "tetragonal", "triclinic", "trigonal"]


def thou(v):
    return f"{v:,}".replace(",", "{,}")


def sci(v):
    m, e = f"{v:.1e}".split("e")
    return f"{m}\\times10^{{{int(e)}}}"


E = []  # id, quantity, printed, printed_tex or None, extract, check, tol, location
T = "d['total']"
E += [("e5v_identical", "identical lattices (loose), total", thou(d["total"]["identical_loose"]), None,
       f"{T}['identical_loose']", "eq", 0, "main"),
      ("e5v_identical_pct", "identical lattices (loose), percent", f"{d['total']['identical_loose_pct']:.1f}", None,
       f"{T}['identical_loose_pct']", "approx", 0.051, "main"),
      ("e5v_shares", "different lattice reproducing the 50 lengths and the volume", str(d["total"]["shares_stored"]),
       None, f"{T}['shares_stored']", "eq", 0, "main"),
      ("e5v_anisotropy_min", "minimum a_max/a_min of those cells (printed as > 3.5)", "3.5", None,
       f"{T}['shares_anisotropy_min']", "approx", 0.05, "main"),
      ("e5v_not_converged", "cells not recovered without a stored-data match", str(d["total"]["not_converged"]), None,
       f"{T}['not_converged']", "eq", 0, "si"),
      ("e5v_not_converged_orth", "of which orthorhombic", str(d["by_system"]["orthorhombic"]["not_converged"]), None,
       "d['by_system']['orthorhombic']['not_converged']", "eq", 0, "si"),
      ("e5v_nc_res_min", "residual min of those cells", "1.5e-4", sci(d["total"]["not_converged_residual_min"]),
       f"{T}['not_converged_residual_min']", "approx", 5e-6, "si"),
      ("e5v_nc_res_max", "residual max of those cells", "1.9e-2", sci(d["total"]["not_converged_residual_max"]),
       f"{T}['not_converged_residual_max']", "approx", 5e-4, "si"),
      ("e5v_time_median", "median recovery time per structure (s)", f"{d['total']['time_median_s']:.2f}", None,
       f"{T}['time_median_s']", "approx", 0.005, "si"),
      ("e5v_identical_tight", "identical lattices (tight), total", thou(d["total"]["identical_tight"]), None,
       f"{T}['identical_tight']", "eq", 0, "si"),
      ("e5v_res_lt_1e-2", "residual below 1e-2, total", thou(d["total"]["residual_lt_1e-2"]), None,
       f"{T}['residual_lt_1e-2']", "eq", 0, "si")]
for s in SYS:
    b, B = d["by_system"][s], f"d['by_system']['{s}']"
    E += [(f"e5v_{s}_identical", f"{s}: identical (loose)", thou(b["identical_loose"]), None, f"{B}['identical_loose']", "eq", 0, "si"),
          (f"e5v_{s}_identical_tight", f"{s}: identical (tight)", thou(b["identical_tight"]), None, f"{B}['identical_tight']", "eq", 0, "si"),
          (f"e5v_{s}_res_lt_1e-2", f"{s}: residual below 1e-2", thou(b["residual_lt_1e-2"]), None, f"{B}['residual_lt_1e-2']", "eq", 0, "si"),
          (f"e5v_{s}_shares", f"{s}: shares the stored data", str(b["shares_stored"]), None, f"{B}['shares_stored']", "eq", 0, "si"),
          (f"e5v_{s}_res_mean", f"{s}: mean residual", f"{b['residual_mean']:.1e}", sci(b["residual_mean"]), f"{B}['residual_mean']", "approx", 0.051 * b["residual_mean"], "si"),
          (f"e5v_{s}_res_median", f"{s}: median residual", f"{b['residual_median']:.1e}", sci(b["residual_median"]), f"{B}['residual_median']", "approx", 0.051 * b["residual_median"], "si")]
text = TOML.read_text()
blocks = text.split("\n[[claim]]\n")
for i, b in enumerate(blocks):
    m = re.search(r'id = "([^"]+)"', b)
    if m and m.group(1) in ("e5_lattice_identity_k50", "e5_lattice_recovery", "e5_lattice_exceptions"):
        b = re.sub(r'\nv7 = "[^"]*"', lambda _: '\nv7 = "cut"', b) if 'v7 = "' in b else \
            re.sub(r'(\nv6 = "[^"]*")', lambda q: q.group(1) + '\nv7 = "cut"', "\n" + b, count=1)[1:]
        if "note_v7" not in b:
            b += '\nnote_v7 = "2026-12-09: previous recovery function; superseded by the e5v_* claims"'
        blocks[i] = b
text = "\n[[claim]]\n".join(blocks)
out = []
for id_, q, pr, ptex, ex, chk, tol, loc in E:
    if f'id = "{id_}"' in text:
        continue
    v = eval(ex, {"d": d})
    lines = ["[[claim]]", f'id = "{id_}"', f'section = "{SEC}"', 'v6 = "none"', f'v7 = "{loc}"', f"quantity = '{q}'",
             f'printed = "{pr}"', f'value = "{pr}"']
    if ptex:
        lines.append("printed_tex = " + json.dumps(ptex))
    lines += ['status = "match"', f'data = "{DATA}"', f'key = "{ex}"', f'extract = "{ex}"', f'check = "{chk}"',
              f"expected = {float(v)!r}", f"tol = {tol!r}", f'script = "{SCRIPT}"', f'run = "{RUN}"',
              'env = "xtaldist_env"']
    out.append("\n".join(lines) + "\n")
if out:
    text += "\n# ───────── 2026-12-09: lattice recovery with the cell volume (completeness test) ─────────\n\n" + "\n".join(out)
TOML.write_text(text)
print(len(out), "new claims")
