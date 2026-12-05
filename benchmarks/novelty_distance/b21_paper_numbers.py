"""Numbers printed in the rewritten paper (2026-11-22) that need their own computation.

  embedding     pairwise Euclidean distances between the 832-d MatterVial element vectors used by
                the default R (median, 10th and 90th percentiles, norms)
  copy_distance per generated set, the F0 R distance from each StructureMatcher copy (union labels,
                n14_copy_fair_v2_labels.pkl) to the nearest training structure with the same reduced
                formula: median, and fraction below 0.01
  composition   fraction of reconstruction records whose recovered composition equals the label
                (inversion/results/20261121/recon_strat_recovered)

Run (novelty_env):  python b21_paper_numbers.py  ->  data/n21_paper_numbers.json
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

from ndutils.paths import DATA_DIR, MP20_DIR  # noqa: E402
from ndutils.rfeatures import load_static_embeddings  # noqa: E402

REPO = _HERE.parents[1]
SETS = ["test", "gen_mattergen", "gen_diffcsp", "gen_diffcsppp", "gen_cdvae", "gen_adit", "gen_chemeleon"]


def main():
    fp = DATA_DIR / "n21_paper_numbers.json"
    if fp.exists():
        raise FileExistsError(fp)
    out = {}
    emb = load_static_embeddings()
    X = np.array(list(emb.values()))
    D = np.linalg.norm(X[:, None] - X[None], axis=-1)[np.triu_indices(len(X), 1)]
    out["embedding"] = {"n_elements": int(len(X)), "dim": int(X.shape[1]),
                        "norm_min": float(np.linalg.norm(X, axis=1).min()),
                        "norm_max": float(np.linalg.norm(X, axis=1).max()),
                        "pair_median": float(np.median(D)), "pair_p10": float(np.percentile(D, 10)),
                        "pair_p90": float(np.percentile(D, 90))}
    import pandas as pd
    from pymatgen.core import Composition
    df = pd.read_csv(MP20_DIR / "train.csv", index_col=0)
    tf = np.array([Composition(f).reduced_formula for f in df["pretty_formula"]])
    Ft = np.load(DATA_DIR / "n13_pilot_cache" / "main" / "f_train.npy")
    groups = {}
    for j, f in enumerate(tf):
        if np.isfinite(Ft[j]).all():
            groups.setdefault(f, []).append(j)
    lab = pickle.load(open(DATA_DIR / "n14_copy_fair_v2_labels.pkl", "rb"))
    out["copy_distance"] = {}
    for s in SETS:
        fr = []
        for f in sorted((DATA_DIR / "n13_full" / "A").glob(f"{s}_[0-9][0-9][0-9][0-9][0-9].json")):
            fr += json.loads(f.read_text())["f_r"]
        Fq = np.asarray(fr, float)
        d = []
        for i, c, f in zip(lab[s]["index"], lab[s]["copy"], lab[s]["formula"]):
            if c and f in groups and np.isfinite(Fq[i]).all():
                d.append(float(np.abs(Ft[groups[f]] - Fq[i]).max(1).min()))
        d = np.asarray(d)
        out["copy_distance"][s] = {"n_copies_with_same_formula_train": int(len(d)),
                                   "median": float(np.median(d)) if len(d) else None,
                                   "frac_below_0.01": float((d < 0.01).mean()) if len(d) else None}
    comp, n = 0, 0
    for f in sorted((REPO / "inversion/results/20261121/recon_strat_recovered").glob("N*/records.jsonl")):
        for line in open(f):
            r = json.loads(line)
            if "composition_equals_label" in r:
                n += 1
                comp += bool(r["composition_equals_label"])
    out["composition"] = {"n_records": n, "frac_equal_label": comp / n if n else None}
    fp.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
