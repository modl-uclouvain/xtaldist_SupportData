"""Put the oracle refits of 2026-12-09 into the overlay merged_inv (after build_merged.py).

For each oracle file, the overlay gets a merged copy: the original records with the rows refitted on the
lattice-recovery rerun cells replaced by the refit records (every refit row must be present). Directories on the
path become real directories whose other entries link to the originals, so the summary scripts run unchanged with
XTALDIST_INV=merged_inv.
  heldout/oracle/t1_fit_final.jsonl          <- heldout/oracle/t1_fit_final_latfix_rows.jsonl   (16 rows)
  t3_generated/oracle/t3o_fit_final.jsonl    <- t3_generated/oracle/t3o_fit_final_latfix_rows.jsonl (37 rows)
  stage2_solver/oracle/u252_<cfg>[_ours].jsonl <- ..._latfixrows.jsonl (6 rows; O-A1..3, S-A1..4)
Usage (from xtaldist_inv): python latfix_20261207/overlay_oracles.py
"""
import json
from pathlib import Path

INV = Path(".").resolve()
OUT = INV / "latfix_20261207" / "merged_inv"
HO = json.load(open(INV / "latfix_20261207/heldout/rows/rerun_rows.json"))["changed"]
T3 = json.load(open(INV / "latfix_20261207/t3/rows/rerun_rows.json"))["changed"]
U6 = [995, 1034, 1158, 2063, 4305, 26653]
JOBS = [("heldout/oracle/t1_fit_final.jsonl", "heldout/oracle/t1_fit_final_latfix_rows.jsonl", HO),
        ("t3_generated/oracle/t3o_fit_final.jsonl", "t3_generated/oracle/t3o_fit_final_latfix_rows.jsonl", T3)]
JOBS += [(f"stage2_solver/oracle/u252_{c}_ours.jsonl", f"stage2_solver/oracle/u252_{c}_ours_latfixrows.jsonl", U6)
         for c in ("O-A1", "O-A2", "O-A3")]
JOBS += [(f"stage2_solver/oracle/u252_{c}.jsonl", f"stage2_solver/oracle/u252_{c}_latfixrows.jsonl", U6)
         for c in ("S-A1", "S-A2", "S-A3", "S-A4")]


def realize(rel: Path):
    """Make OUT/rel a real directory (parents first); its entries link to INV/rel."""
    if rel == Path("."):
        return
    realize(rel.parent)
    d = OUT / rel
    if d.is_symlink():
        d.unlink()
    if not d.exists():
        d.mkdir()
        for e in (INV / rel).iterdir():
            (d / e.name).symlink_to(e)


def read(p):
    return [json.loads(l) for l in open(p) if l.strip()]


for orig, new, rows in JOBS:
    realize(Path(orig).parent)
    old = read(INV / orig)
    upd = {r["row"]: r for r in read(INV / new)}
    rows_old = {r["row"] for r in old}
    expect = set(rows) & rows_old  # rows absent from the original (input errors) stay absent
    miss = sorted(expect - set(upd))
    assert not miss, (new, miss)
    out = [json.dumps(upd[r["row"]]) if r["row"] in expect else json.dumps(r) for r in old]
    dst = OUT / orig
    if dst.is_symlink():
        dst.unlink()
    dst.write_text("\n".join(out) + "\n")
    errs = sum("error" in upd[r] for r in expect)
    print(f"{orig}: {len(expect)} of {len(old)} records replaced ({errs} refit errors)")
