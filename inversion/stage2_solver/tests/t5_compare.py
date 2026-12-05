"""T5 (DESIGN_solver.md §8): with --stage2_solver absent the decoder writes the records of the final run.

Compares every row of <new>/<cell>/records.jsonl with the same row of <ref>/<cell>/records.jsonl, ignoring timing fields
(keys starting with "t_" or "time_", ending with "_s", and wall_s). Every non-float field must be equal; floats must be
equal to a relative 1e-9 (absolute 1e-12): a control on the login node (2026-12-01) showed that the unmodified decoder
file reproduces the final run's chemistry losses only to the last bits on another node and thread count, and that the
modified file with the solver off is bitwise identical to the unmodified one on the same node. Rows that are bitwise
identical are counted separately. Exit status 1 on any difference beyond the tolerance.

python t5_compare.py <new_root> <ref_root> <cell> [<cell> ...]
"""
import json
import sys
from pathlib import Path


TOL = True


def timing(k):
    return k.startswith(("t_", "time_")) or k.endswith("_s") or k == "wall_s"


def strip(x):
    if isinstance(x, dict):
        return {k: strip(v) for k, v in x.items() if not timing(k)}
    if isinstance(x, list):
        return [strip(v) for v in x]
    return x


def diff(a, b, path=""):
    if isinstance(a, dict) and isinstance(b, dict):
        out = [f"{path}/{k}: only in one" for k in set(a) ^ set(b)]
        for k in set(a) & set(b):
            out += diff(a[k], b[k], f"{path}/{k}")
        return out
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        return [d for i, (x, y) in enumerate(zip(a, b)) for d in diff(x, y, f"{path}[{i}]")]
    if a == b:
        return []
    if TOL and isinstance(a, float) and isinstance(b, float) and abs(a - b) <= max(1e-12, 1e-9 * max(abs(a), abs(b))):
        return []
    return [f"{path}: {a!r} != {b!r}"[:300]]


def main():
    new, ref, cells = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:]
    global TOL
    n = bad = exact = 0
    for c in cells:
        rr = {json.loads(l)["row"]: json.loads(l) for l in open(ref / c / "records.jsonl") if l.strip()}
        for l in open(new / c / "records.jsonl"):
            if not l.strip():
                continue
            r = json.loads(l)
            TOL = False
            exact += not diff(strip(r), strip(rr[r["row"]]))
            TOL = True
            d = diff(strip(r), strip(rr[r["row"]]))
            n += 1
            bad += bool(d)
            print(f"{c} row {r['row']}: {'identical' if not d else 'DIFFERENT'}"
                  f" (recon candidates {len(r.get('recon', []))}, match {(r.get('best_match') or {}).get('sm_match')})")
            for x in d[:10]:
                print("   ", x)
    print(f"T5: {n - bad}/{n} rows identical except timings and float rounding (relative 1e-9); "
          f"{exact}/{n} bitwise identical")
    sys.exit(1 if bad or not n else 0)


if __name__ == "__main__":
    main()
