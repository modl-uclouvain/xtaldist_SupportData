"""P3 (COMPUTE_PLAN_20261121.md): is the two-axis profile a property of the generators or of the MLIP?

For the first 500 structures of test and of each generator, relaxed with MACE-MP-0b3
(data/n13_full/C) and with eSEN-30M-OMAT (data/n13_full/C_esen, b13_energy.py --calc esen), both
with FIRE + FrechetCellFilter, fmax 0.05 eV/A, <= 500 steps:
  x = F0 R(raw, relaxed)                         relaxation distance
  y = F0 R(relaxed, nearest MP-20 training)       novelty after relaxation
Reported per set and MLIP: the four group fractions at t = 0.03 and 0.04, Spearman between the
MACE and eSEN values of x and of y, and the fraction of structures assigned to the same group.
Geometry only (no energies), so no MLIP-specific hull is needed.

Run (novelty_env):  python b17_esen_compare.py --n-jobs 32  ->  data/n17_esen_compare.json
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

from b13_identity import F_TRAIN  # noqa: E402
from b13_pilot import featurize, top5  # noqa: E402
from ndutils.paths import DATA_DIR  # noqa: E402
from ndutils.rfeatures import load_static_embeddings  # noqa: E402

ROOT = DATA_DIR / "n13_full"
SETS = ["test", "gen_mattergen", "gen_diffcsp", "gen_diffcsppp", "gen_cdvae", "gen_adit", "gen_chemeleon"]
N = 500


def relaxed(sub, name):
    out = {}
    for f in sorted((ROOT / sub).glob(f"{name}_relax_[0-9][0-9][0-9][0-9][0-9].pkl")):
        c = pickle.load(open(f, "rb"))
        for k, r in enumerate(c["results"]):
            if c["start"] + k < N and "relaxed" in r:
                out[c["start"] + k] = r["relaxed"]
    return out


def groups(x, y, t):
    return np.select([(x <= t) & (y <= t), (x > t) & (y <= t), (x <= t) & (y > t)],
                     ["near_relaxed", "near_unrelaxed", "novel_relaxed"], "novel_unrelaxed")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-jobs", type=int, default=32)
    args = ap.parse_args()
    fp = DATA_DIR / "n17_esen_compare.json"
    if fp.exists():
        raise FileExistsError(fp)
    from pymatgen.core import Structure
    emb = load_static_embeddings()
    Ft = np.load(F_TRAIN)
    okt = np.isfinite(Ft).all(1)
    Fref = Ft[okt]
    out = {"sets": {}}
    for s in SETS:
        raw = []
        for f in sorted((ROOT / "A").glob(f"{s}_[0-9][0-9][0-9][0-9][0-9].json")):
            raw += json.loads(f.read_text())["f_r"]
        Fraw = np.asarray(raw, float)[:N]
        xy = {}
        rm, re_ = relaxed("C", s), relaxed("C_esen", s)
        idx = sorted(set(rm) & set(re_))
        for tag, rel in (("mace", rm), ("esen", re_)):
            F = featurize([Structure.from_dict(rel[i]) for i in idx], emb, args.n_jobs)
            ok = np.isfinite(F).all(1) & np.isfinite(Fraw[idx]).all(1)
            x = np.where(ok, np.abs(F - Fraw[idx]).max(1), np.nan)
            y = np.full(len(idx), np.nan)
            if ok.any():
                d5, _, _ = top5(F[ok], Fref)
                y[ok] = d5[:, 0]
            xy[tag] = (x, y)
        m = np.isfinite(xy["mace"][0]) & np.isfinite(xy["esen"][0]) & np.isfinite(xy["mace"][1]) & np.isfinite(xy["esen"][1])
        res = {"n": int(m.sum()),
               "spearman_x_mace_esen": float(spearmanr(xy["mace"][0][m], xy["esen"][0][m])[0]),
               "spearman_y_mace_esen": float(spearmanr(xy["mace"][1][m], xy["esen"][1][m])[0])}
        for t in (0.03, 0.04):
            gm, ge = groups(*[a[m] for a in xy["mace"]], t), groups(*[a[m] for a in xy["esen"]], t)
            res[str(t)] = {"same_group": float((gm == ge).mean()),
                           "mace": {g: float((gm == g).mean()) for g in ("near_relaxed", "near_unrelaxed", "novel_relaxed", "novel_unrelaxed")},
                           "esen": {g: float((ge == g).mean()) for g in ("near_relaxed", "near_unrelaxed", "novel_relaxed", "novel_unrelaxed")}}
        out["sets"][s] = res
        print(s, res["n"], "rho_x %.2f rho_y %.2f same %.2f" % (res["spearman_x_mace_esen"], res["spearman_y_mace_esen"], res["0.03"]["same_group"]),
              "novel_relaxed mace %.3f esen %.3f" % (res["0.03"]["mace"]["novel_relaxed"], res["0.03"]["esen"]["novel_relaxed"]),
              "near_unrelaxed mace %.3f esen %.3f" % (res["0.03"]["mace"]["near_unrelaxed"], res["0.03"]["esen"]["near_unrelaxed"]), flush=True)
    fp.write_text(json.dumps(out, indent=1))
    print(f"wrote {fp}")


if __name__ == "__main__":
    main()
