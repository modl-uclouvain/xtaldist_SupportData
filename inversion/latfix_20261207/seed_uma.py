"""UMA / LeMat-Bulk stage of the flow overlay (2026-12-10): make flow_inv/latent/l3/uma_lemat a real directory (it was a
link to the original), copy control.json (LeMat coverage of 300 training structures, independent of the candidates),
and seed relax/chunk_XXX_of_016.pkl with the original UMA relaxations, minus the candidate entries of the rows rerun
with the revised lattice recovery (latfix_20261207/flow/<set>/rows/rerun_rows.json). Reference phases are keyed by
their LeMat id and kept. latent/uma_lemat.py relax then relaxes only new candidates and new reference phases.
Usage (from xtaldist_inv): python latfix_20261207/seed_uma.py"""
import json
import pickle
import shutil
from pathlib import Path

SETS = ["flow_t0.4", "local660", "gauss660", "flow_t0.4_s1"]
ORIG = Path("latent/l3/uma_lemat")
OV = Path("latfix_20261207/flow_inv/latent/l3/uma_lemat")
if OV.is_symlink():
    OV.unlink()
assert not OV.exists(), OV
(OV / "relax").mkdir(parents=True)
shutil.copy2(ORIG / "control.json", OV / "control.json")
changed = {s: set(json.load(open(f"latfix_20261207/flow/{s}/rows/rerun_rows.json"))["changed"]) for s in SETS}
kept = dropped = 0
for f in sorted((ORIG / "relax").glob("chunk_*.pkl")):
    d = pickle.load(open(f, "rb"))
    out = {}
    for (kind, key), v in d.items():
        if kind == "cand":
            s, row = key.rsplit(":", 1)
            if int(row) in changed.get(s, set()):
                dropped += 1
                continue
        out[(kind, key)] = v
        kept += 1
    pickle.dump(out, open(OV / "relax" / f.name, "wb"))
print(f"relaxations kept {kept}, candidate entries of rerun rows dropped {dropped}")
