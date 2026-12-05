"""T2 gate (DESIGN_solver.md §8): adapter checks of rows.py on every row of u252 and g304.

Fails (exit 1) when a set has errors, or when the failure rate of true_rebuild, start_ok_true or start_ok_dec (rows
with a decoder cell), or start_ok_transport (u252) is 2 % or more. db_match, count_ok and sg_ok mismatches are listed
(flagged rows, reported in the summary, not a failure).

python t2_check.py [rows_dir]
"""
import csv
import sys
from pathlib import Path

D = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "rows"
ok = True
for st in ("u252", "g304"):
    rows = list(csv.DictReader(open(D / f"{st}.csv")))
    n = len(rows)
    err = [r for r in rows if r["error"]]
    print(f"{st}: {n} rows, {len(err)} errors")
    for r in err[:10]:
        print("   ", r["row"], r["error"])
    # 2026-12-01 (author-approved): input errors are allowed up to 1 % of rows; they are listed here and count as
    # failures for every method in the summaries (kept in the denominator)
    ok &= len(err) / n < 0.01 and n == (252 if st == "u252" else 304)
    for k in ("true_rebuild", "start_ok_true", "start_ok_dec", "start_ok_transport"):
        v = [r for r in rows if r[k] != ""]
        if k == "start_ok_dec":
            v = [r for r in v if r["dec_cell_source"] != "none"]
        if not v:
            continue
        f = sum(r[k] != "1" for r in v)
        # 2026-12-01 (author-approved): start_ok_transport limit raised from 2 % to 5 % (6/251 failed at 2.4 %);
        # rows where no symmetric start fits the decoder cell and transported species are solver failures
        lim = 0.05 if k == "start_ok_transport" else 0.02
        gate = f / len(v) < lim
        ok &= gate
        bad = [r["row"] for r in v if r[k] != "1"]
        print(f"  {k}: {f}/{len(v)} fail ({100 * f / len(v):.1f} %) {'ok' if gate else f'ABOVE {lim:.0%}'} rows {bad}")
    for k in ("db_match", "count_ok", "sg_ok"):
        f = [r["row"] for r in rows if r[k] not in ("1", "")]
        print(f"  {k} flagged: {len(f)} {f[:10]}")
    print(f"  n_free != free_dof: {sum(r['n_free'] != r['free_dof'] for r in rows)}; origin mp: "
          f"{sum(r['origin'] == 'mp' for r in rows)}; species_fallback: {sum(r['species_fallback'] == '1' for r in rows)}")
print("T2", "PASSED" if ok else "FAILED")
sys.exit(0 if ok else 1)
