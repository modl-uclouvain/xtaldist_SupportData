"""
Step 16 analysis: the Step 15 selectors on the held-out set (heldout_ablation.jsonl), split by free
DOF, by n, and by whether the cell's prototype occurs in the development set (in_dev).

The rule under test is R>mace (lowest polish residual, near-ties broken by MACE energy), fixed on the
development set in Step 15. Paired McNemar against the realistic MACE-only rule (contact >= 1.2 A)
and the idealized one (holes removed with the true energy). Cell-level 95% intervals are Wilson; with
one cell per prototype, cells are not repeats of one structure type.

python heldout_analysis.py [heldout_ablation.jsonl] [heldout_cells.csv]
"""
import sys, csv, json
import numpy as np
from ablation_analysis import selectors, mcnemar_p, BINS

IN = sys.argv[1] if len(sys.argv) > 1 else "heldout_ablation.jsonl"
CELLS = sys.argv[2] if len(sys.argv) > 2 else "heldout_cells.csv"
NAMES = ["oracle", "mace1.2", "maceE0.05", "R", "R>mace"]
N_BINS = [(2, 4), (5, 8), (9, 12), (13, 16), (17, 20)]


def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def table(res, key, bins, label):
    print(f"\n{label:>9} {'cells':>5} " + " ".join(f"{n:>9}" for n in NAMES) + "   R>mace 95% CI")
    for lo, hi in bins + [(min(b[0] for b in bins), 10**6)]:
        sub = [s for r, s in res if lo <= key(r) <= hi]
        if not sub:
            continue
        lab = "all" if hi == 10**6 else (f"{lo}-{hi}" if hi < 999 else f">={lo}")
        k = sum(s["R>mace"] for s in sub); lo_ci, hi_ci = wilson(k, len(sub))
        print(f"{lab:>9} {len(sub):>5} " + " ".join(f"{np.mean([s[n] for s in sub]):>9.0%}" for n in NAMES)
              + f"   [{lo_ci:.0%}, {hi_ci:.0%}]")


def paired(res, a, b):
    x = np.array([s[a] for _, s in res], bool); y = np.array([s[b] for _, s in res], bool)
    g, l = int(np.sum(x & ~y)), int(np.sum(~x & y))
    print(f"{a} vs {b}: +{g} / -{l}, McNemar p = {mcnemar_p(g, l):.2g}")


def main():
    meta = {r["row_id"]: r for r in csv.DictReader(open(CELLS))}
    rows = [json.loads(l) for l in open(IN)]
    res = []
    for r in rows:
        s = selectors(r)
        if s is None:
            continue
        m = meta[str(r["row_id"])]
        r["n"], r["in_dev"] = int(m["n"]), int(m["in_dev"])
        res.append((r, s))
    print(f"{len(res)} cells with valid starts (of {len(rows)} run, {len(meta)} selected)")
    table(res, lambda r: r["free_dof"], [(lo, hi) for lo, hi, _ in BINS], "free DOF")
    table(res, lambda r: r["n"], N_BINS, "n")
    for flag, lab in ((1, "prototype in dev set"), (0, "unseen prototype")):
        sub = [(r, s) for r, s in res if r["in_dev"] == flag]
        if sub:
            k = sum(s["R>mace"] for _, s in sub)
            print(f"\n{lab}: {len(sub)} cells, R>mace {k/len(sub):.0%}, ceiling "
                  f"{np.mean([s['oracle'] for _, s in sub]):.0%}")
    print()
    for b in ("mace1.2", "maceE0.05", "R"):
        paired(res, "R>mace", b)
    # does the oracle-relative gap stay small? cells the search found but the rule missed
    miss = [(r, s) for r, s in res if s["oracle"] and not s["R>mace"]]
    print(f"\nsearch found the target but R>mace missed it: {len(miss)} cells")
    for r, s in miss:
        print(f"  row {r['row_id']} n={r['n']} SG={r['sg']} dof={r['free_dof']} R={s['R']} mace1.2={s['mace1.2']}")


if __name__ == "__main__":
    main()
