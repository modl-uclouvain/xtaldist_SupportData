"""P4 (COMPUTE_PLAN_20261121.md): bootstrap 95 % intervals for the per-set novelty numbers (F0).

  copy fraction       union StructureMatcher labels (n14_copy_fair_v2_labels.pkl)
  R copy fraction     F0 same-formula nearest distance < 0.06 (recomputed here from the stored
                      F0 vectors, as in b14_copy_fair.py)
  two-axis fractions  relaxation distance R(raw, relaxed) x novelty after relaxation
                      R(relaxed, nearest training), thresholds 0.03 and 0.04
                      (n13_full_relaxall.json, n13_relaxed_nn_relaxall.json)
Resampling: structures within each set, 2,000 resamples, percentile intervals, seed 0.

Run (novelty_env):  python b16_bootstrap.py  ->  data/n16_bootstrap.json
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

from ndutils.paths import DATA_DIR  # noqa: E402

SETS = ["test", "gen_mattergen", "gen_diffcsp", "gen_diffcsppp", "gen_cdvae", "gen_adit",
        "gen_chemeleon"]
B = 2000


def ci(x, rng):
    x = np.asarray(x, float)
    idx = rng.integers(0, len(x), size=(B, len(x)))
    m = x[idx].mean(1)
    return {"mean": float(x.mean()), "lo": float(np.percentile(m, 2.5)),
            "hi": float(np.percentile(m, 97.5)), "n": int(len(x))}


def main():
    fp = DATA_DIR / "n16_bootstrap.json"
    if fp.exists():
        raise FileExistsError(fp)
    rng = np.random.default_rng(0)
    lab = pickle.load(open(DATA_DIR / "n14_copy_fair_v2_labels.pkl", "rb"))
    full = json.load(open(DATA_DIR / "n13_full_relaxall.json"))["sets"]
    rnn = json.load(open(DATA_DIR / "n13_relaxed_nn_relaxall.json"))
    out = {"B": B, "seed": 0, "sets": {}}
    for s in SETS:
        res = {"copy_fraction_union_sm": ci(lab[s]["copy"], rng)}
        rel = {o["i"]: o for o in full[s]["relax"]}
        nn = {r["i"]: r for r in rnn[s]}
        idx = sorted(i for i in rel if "steps" in rel[i] and i in nn
                     and np.isfinite(rel[i]["r_before_after"]) and np.isfinite(nn[i]["after_nn"]))
        x = np.array([rel[i]["r_before_after"] for i in idx])
        y = np.array([nn[i]["after_nn"] for i in idx])
        for t in (0.03, 0.04):
            res[f"two_axis_{t}"] = {
                "near_relaxed": ci((x <= t) & (y <= t), rng),
                "near_unrelaxed": ci((x > t) & (y <= t), rng),
                "novel_relaxed": ci((x <= t) & (y > t), rng),
                "novel_unrelaxed": ci((x > t) & (y > t), rng)}
        out["sets"][s] = res
        print(s, {k: (round(v["mean"], 3), round(v["lo"], 3), round(v["hi"], 3))
                  for k, v in [("copy", res["copy_fraction_union_sm"]),
                               ("novel_relaxed_0.03", res["two_axis_0.03"]["novel_relaxed"]),
                               ("near_unrelaxed_0.03", res["two_axis_0.03"]["near_unrelaxed"])]},
              flush=True)
    fp.write_text(json.dumps(out, indent=1))
    print(f"wrote {fp}")


if __name__ == "__main__":
    main()
