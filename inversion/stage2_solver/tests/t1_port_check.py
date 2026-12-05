"""T1 port check (DESIGN_solver.md §8, critic item 6) of S-C0 against his heldout_ablation.jsonl.

--pick      prints the 10 test cells (his DB row ids): the 8 lowest-DOF cells in his ALLPOL_LIMIT order (rows sorted by
            -free_dof, stable, then reversed) and the first 2 cells of heldout_cells.csv with n 10 to 12.
--pre       before MACE: per-start pyxtal validity against his "valid" (a start valid before MACE can be invalid in his
            record only if its relaxation raised), and the start coordinates regenerated twice from the seed must be
            identical (they are with random_state = seed; his own starts are not, since pyxtal 1.1.1 ignores `seed`,
            so start coordinates cannot be compared with his run). Pass: coordinates reproducible for every cell,
            validity equal on at least 95 % of the starts.
--post F    after MACE and polish (oracle S-C0 records F): the cell-level R>mace outcome (his selectors) equal on at
            least 9 of the 10 cells. The per-start agreement of iso_stage2 and iso is printed for information only:
            his starts are not regenerable from his seeds (see --pre), so start i of the two runs is a different
            random start and the design's 90 % per-start criterion does not apply.
--full F    the full S-C0 run (304 cells): per-cell R>mace agreement at least 95 % and exact McNemar p > 0.05.
Exit 1 when a criterion fails.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE), str(HERE / "gm_code")]
GM = HERE / "gm_code"


def his():
    return {int(json.loads(l)["row_id"]): json.loads(l) for l in open(GM / "heldout_ablation.jsonl") if l.strip()}


def pick():
    recs = list(csv.DictReader(open(GM / "heldout_cells.csv")))
    order = sorted(recs, key=lambda r: -int(r["free_dof"]))[::-1]
    ids = [int(r["row_id"]) for r in order[:8]]
    ids += [int(r["row_id"]) for r in recs if 10 <= int(r["n"]) <= 12 and int(r["row_id"]) not in ids][:2]
    return ids


def pre():
    import adapters as A
    import gm_port
    H = his()
    tot = same = 0
    repro = True
    for rid in pick():
        prim = gm_port.db_prim(A.DB, rid)
        a = gm_port.start_valid_flags(prim, rid)
        b = gm_port.start_valid_flags(prim, rid)
        repro &= all(x[0] == y[0] and (x[1] is None or np.array_equal(x[1], y[1])) for x, y in zip(a, b))
        hv = [s["valid"] for s in H[rid]["starts"]]
        eq = sum(int(x[0]) == v for x, v in zip(a, hv))
        tot += len(hv)
        same += eq
        print(f"cell {rid}: pre-MACE valid {sum(x[0] for x in a)}/{len(a)}, his valid {sum(hv)}, equal {eq}/{len(hv)}")
    ok = repro and same >= 0.95 * tot
    print(f"T1 pre: starts reproducible {repro}; validity equal {same}/{tot} -> {'PASSED' if ok else 'FAILED'}")
    return ok


def post(path):
    from ablation_analysis import selectors
    H = his()
    ours = {int(r["gm_row_id"]): r for r in map(json.loads, open(path)) if r["config"] == "S-C0"}
    n = eq = cells = cell_eq = 0
    for rid, r in sorted(ours.items()):
        h = H[rid]
        for s, t in zip(r["starts"], h["starts"]):
            if s.get("valid") and t["valid"]:
                n += 1
                eq += int(s.get("iso_stage2", 0) == t["iso_stage2"] and s.get("iso", 0) == t["iso"])
        so = selectors({"starts": r["starts"], "e_true": r.get("e_true")})
        sh = selectors(h)
        a, b = (so or {}).get("R>mace"), (sh or {}).get("R>mace")
        cells += 1
        cell_eq += int(a == b)
        print(f"cell {rid}: R>mace ours {a} his {b}; valid {sum(s.get('valid', 0) for s in r['starts'])}"
              f"/{sum(t['valid'] for t in h['starts'])}")
    ok = cells > 0 and cell_eq >= cells - 1
    print(f"T1 post: per-start flags equal {eq}/{n} (information); cell R>mace equal {cell_eq}/{cells} -> {'PASSED' if ok else 'FAILED'}")
    return ok


def full(path):
    from ablation_analysis import mcnemar_p, selectors
    H = his()
    ours = {int(r["gm_row_id"]): r for r in map(json.loads, open(path)) if r["config"] == "S-C0"}
    a = [(selectors({"starts": r["starts"], "e_true": r.get("e_true")}) or {}).get("R>mace", 0) for _, r in sorted(ours.items())]
    b = [(selectors(H[rid]) or {}).get("R>mace", 0) for rid, _ in sorted(ours.items())]
    g = sum(x and not y for x, y in zip(a, b))
    l = sum(y and not x for x, y in zip(a, b))
    agree = sum(x == y for x, y in zip(a, b))
    p = mcnemar_p(g, l)
    ok = len(a) == 304 and agree >= 0.95 * len(a) and p > 0.05
    print(f"S-C0 full: {len(a)} cells, R>mace ours {sum(a)} his {sum(b)}, agreement {agree}/{len(a)}, "
          f"discordant +{g}/-{l}, McNemar p = {p:.3g} -> {'PASSED' if ok else 'FAILED'}")
    return ok


if __name__ == "__main__":
    if sys.argv[1] == "--pick":
        print(" ".join(map(str, pick())))
        sys.exit(0)
    ok = {"--pre": lambda: pre(), "--post": lambda: post(sys.argv[2]), "--full": lambda: full(sys.argv[2])}[sys.argv[1]]()
    sys.exit(0 if ok else 1)
