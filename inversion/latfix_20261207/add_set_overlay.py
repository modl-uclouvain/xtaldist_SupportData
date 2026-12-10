"""Add one more rerun set to the flow overlay (2026-12-09; gauss660): as build_flow_overlay.py for decodes
final_<cfg> (search, retr; rerun results_alex_<cfg>), l3/<set> as a real dir (inputs linked, l3_rows.csv with the
revised lat_residual, analysis outputs not linked). Refuses to touch an existing real dir or merged decode dir.
Usage (from xtaldist_inv): python latfix_20261207/add_set_overlay.py SET"""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, "latfix_20261207")
INV = Path(".").resolve()
L = INV / "latfix_20261207"
OV = L / "flow_inv" / "latent"
s = sys.argv[1]
changed = set(json.load(open(L / "flow" / s / "rows" / "rerun_rows.json"))["changed"])
for c in ("search", "retr"):
    name = f"results_{s}_final_{c}"
    dst, src, rerun = OV / name, INV / "latent" / name, L / "flow" / s / f"results_alex_{c}"
    if dst.is_symlink():
        dst.unlink()
    assert not dst.exists(), dst
    dst.mkdir()
    for cell in sorted(src.iterdir()):
        if not cell.is_dir():
            (dst / cell.name).symlink_to(cell)
            continue
        (dst / cell.name).mkdir()
        for e in cell.iterdir():
            if e.name == "records.jsonl":
                (dst / cell.name / e.name).write_text("".join(
                    l for l in open(e) if l.strip() and json.loads(l)["row"] not in changed))
            elif e.name == "cifs" and e.is_dir():
                (dst / cell.name / "cifs").mkdir()
                for f in e.iterdir():
                    if int(f.name.split("_")[0][3:]) not in changed:
                        (dst / cell.name / "cifs" / f.name).symlink_to(f)
            else:
                (dst / cell.name / e.name).symlink_to(e)
    z = dst / "zz_latfix"
    (z / "cifs").mkdir(parents=True)
    new = [l for f in rerun.glob("*/records.jsonl") for l in open(f) if l.strip() and json.loads(l)["row"] in changed]
    got = {json.loads(l)["row"] for l in new}
    assert got == changed, (name, len(changed - got))
    (z / "records.jsonl").write_text("".join(new))
    for f in rerun.glob("*/cifs/row*"):
        if int(f.name.split("_")[0][3:]) in changed:
            (z / "cifs" / f.name).symlink_to(f)
    print(name, "rerun records", len(new))
d = OV / "l3" / s
if d.is_symlink():
    d.unlink()
if not d.exists():
    d.mkdir()
    for e in (INV / "latent" / "l3" / s).iterdir():
        if e.name.startswith(("l3_analysis", "l3_summary")) or e.name == "l3_rows.csv":
            continue
        (d / e.name).symlink_to(e)
    m = pd.read_csv(INV / "latent" / "l3" / s / "l3_rows.csv")
    n = pd.read_csv(L / "flow" / "lat_residual" / f"{s}.csv").set_index("row")
    m["lat_residual_previous"] = m["lat_residual"]
    m["lat_residual"] = n.loc[m["row"], "lat_residual"].to_numpy()
    m.to_csv(d / "l3_rows.csv", index=False)
    print("l3 dir ready; lat_residual median", m["lat_residual_previous"].median(), "->", m["lat_residual"].median())
