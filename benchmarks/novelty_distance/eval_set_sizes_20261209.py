"""Sizes of the evaluation source sets (Methods, evaluation of generated crystals), 2026-12-09.

xtalmet sample sets: number of structures in each data/xtalmet_models/<generator>.pkl (the release; the pipeline
draws 5,000 per generator, prep_gen_sets.py --n-xtalmet 5000 --seed 42). MP-20 splits: rows of
data/mp20/{train,val,test}.csv (the reference draws 5,000 test structures, load_mp20("test", n=5000, seed=42)).
Writes benchmarks/novelty_distance/data/eval_set_sizes.json.
Usage (xtaldist_env, from the repository root): python benchmarks/novelty_distance/eval_set_sizes_20261209.py
"""
import json
import pickle
from pathlib import Path

import pandas as pd

R = Path(__file__).resolve().parents[2]
D = R.parent / "data"
out = {"xtalmet": {}, "mp20": {}}
for g in ("mattergen", "diffcsp", "diffcsppp", "cdvae", "adit", "chemeleon"):
    out["xtalmet"][g] = len(pickle.load(open(D / "xtalmet_models" / f"{g}.pkl", "rb")))
for s in ("train", "val", "test"):
    out["mp20"][s] = len(pd.read_csv(D / "mp20" / f"{s}.csv"))
p = R / "benchmarks" / "novelty_distance" / "data" / "eval_set_sizes.json"
p.write_text(json.dumps(out, indent=1))
print(out)
