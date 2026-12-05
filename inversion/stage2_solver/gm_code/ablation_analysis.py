"""
Step 15 analysis: R-based selection vs a MACE-only baseline on the same starts (blueprint_ablation.jsonl).

Per cell, over the valid starts, each selector picks one start and is scored by whether that start
matches the target:
  oracle      any start matches (after MACE or after polish): the search ceiling
  mace        lowest MACE energy after relaxation, judged after MACE (never looks at R)
  mace+pol    lowest MACE energy, judged after the R polish
  R           decoder rule: top-10 by R-fit after MACE, then lowest polish residual (as Steps 10/12)
  R-all       lowest polish residual over all starts
  R>mace      R-all, with near-ties (polish residual within TIE of the minimum) broken by energy
  mace>R      starts within E_WIN of the lowest energy, then lowest polish residual
  maceD       mace after dropping starts whose closest contact is below D Angstrom (collapsed atoms)
  maceE<x>    mace after dropping starts more than x eV/atom below the relaxed true structure: MACE holes
              survive every contact screen, and this screen uses the answer, so it is an upper bound on
              any MACE-only rule
Paired R vs mace comparison by McNemar (exact binomial on discordant cells).

python ablation_analysis.py [blueprint_ablation.jsonl]
"""
import sys, json
import numpy as np
from math import comb


def mcnemar_p(b, c):
    """Exact two-sided McNemar p-value (binomial on the b + c discordant cells)."""
    n, k = b + c, min(b, c)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0

IN = sys.argv[1] if len(sys.argv) > 1 else "blueprint_ablation.jsonl"
TOP_M = 10
TIE = 1e-3          # polish-residual window for "near tie"
E_WIN = 0.005       # eV/atom window for mace>R
D_SCREEN = (0.6, 1.0, 1.2)   # Angstrom: closest-contact screens for collapsed relaxations (H bonds go below 1.0)
E_HOLE = (0.05, 0.1)    # eV/atom: drop starts this far below the relaxed TRUE structure (uses the answer, so
                        # it is an upper bound on any MACE-only rule; MACE holes survive every dmin screen)
BINS = [(0, 4, "<=4"), (5, 6, "5-6"), (7, 8, "7-8"), (9, 10, "9-10"), (11, 14, "11-14"), (15, 999, ">=15")]


def pick(st, key, flag):
    s = min(st, key=key)
    return int(s[flag])


def selectors(r):
    st = [s for s in r["starts"] if s["valid"] and s["e"] is not None and s["rfit_polish"] is not None]
    if not st:
        return None
    out = {"oracle": int(any(s["iso"] or s["iso_stage2"] for s in st)),
           "mace": pick(st, lambda s: s["e"], "iso_stage2")}
    for d in D_SCREEN:                      # drop collapsed relaxations (MACE holes) before the energy pick
        ok = [s for s in st if s.get("dmin") is None or s["dmin"] >= d]
        out[f"mace{d}"] = pick(ok, lambda s: s["e"], "iso_stage2") if ok else 0
    for de in E_HOLE:
        ok = [s for s in st if r.get("e_true") is None or s["e"] >= r["e_true"] - de]
        out[f"maceE{de}"] = pick(ok, lambda s: s["e"], "iso_stage2") if ok else 0
    ok = [s for s in st if s.get("dmin") is None or s["dmin"] >= D_SCREEN[0]] or st
    out["mace+pol"] = pick(ok, lambda s: s["e"], "iso")
    top = sorted(st, key=lambda s: s["rfit"])[:TOP_M]
    out["R"] = pick(top, lambda s: s["rfit_polish"], "iso")
    out["R-all"] = pick(st, lambda s: s["rfit_polish"], "iso")
    rmin = min(s["rfit_polish"] for s in st)
    out["R>mace"] = pick([s for s in st if s["rfit_polish"] <= rmin + TIE], lambda s: s["e"], "iso")
    ok = [s for s in st if s.get("dmin") is None or s["dmin"] >= D_SCREEN[0]] or st
    emin = min(s["e"] for s in ok)
    out["mace>R"] = pick([s for s in ok if s["e"] <= emin + E_WIN], lambda s: s["rfit_polish"], "iso")
    return out


def main():
    rows = [json.loads(l) for l in open(IN)]
    res = [(r, selectors(r)) for r in rows]
    res = [(r, s) for r, s in res if s is not None]
    names = (["oracle", "mace"] + [f"mace{d}" for d in D_SCREEN] + [f"maceE{de}" for de in E_HOLE]
             + ["R", "R-all", "R>mace"])
    print(f"{len(res)} cells with valid starts (of {len(rows)})\n")
    print(f"{'free DOF':>9} {'cells':>5} " + " ".join(f"{n:>8}" for n in names))
    for lo, hi, lab in BINS + [(0, 999, "all")]:
        sub = [s for r, s in res if lo <= r["free_dof"] <= hi]
        if sub:
            print(f"{lab:>9} {len(sub):>5} " + " ".join(f"{np.mean([s[n] for s in sub]):>8.0%}" for n in names))
    for m_key in (f"mace{D_SCREEN[-1]}", f"maceE{E_HOLE[0]}"):
        mcnemar(res, m_key)
    n_col = sum(1 for r, _ in res for s in r["starts"]
                if s.get("dmin") is not None and s["dmin"] < D_SCREEN[0])
    print(f"collapsed relaxations (dmin < {D_SCREEN[0]} A): {n_col} starts")
    holes = sum(1 for r, _ in res for s in r["starts"] if s["valid"] and s.get("e") is not None
                and r.get("e_true") is not None and s["e"] < r["e_true"] - E_HOLE[-1])
    print(f"MACE holes (more than {E_HOLE[-1]} eV/atom below the relaxed true structure): {holes} starts")


def mcnemar(res, m_key):
    r_ok = np.array([s["R"] for _, s in res], bool); m_ok = np.array([s[m_key] for _, s in res], bool)
    b, c = int(np.sum(r_ok & ~m_ok)), int(np.sum(~r_ok & m_ok))
    p = mcnemar_p(b, c)
    print(f"R vs {m_key}: R right / mace wrong {b}, mace right / R wrong {c}, McNemar p = {p:.2g}")


if __name__ == "__main__":
    main()
