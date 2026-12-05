"""N14 (NOVELTY_REFRAME_PLAN.md component D): query sets for TNovD / CFTD.

controls  1,000 structures of the CFTD training reference (gen_sets/mp20/train.pkl, the 10k
          MP-20 training subsample, itself contained in TNovD's 20k reference), as rigid
          isometry, supercell and Cartesian noise 0.01 / 0.03 / 0.10 A copies; ids row<j> with
          j the index in train.pkl, so every source is a member of both references.
relaxed   MACE-MP-0b3 relaxed structures of test and of each generator (n13_full/C relax
          chunks); ids row<i> with i the index in the raw set, so the matching raw rows are the
          same ids in clean_test.parquet / xtalmet_<gen>.parquet.

Run (novelty_env):  python b14_dsets.py controls   |   python b14_dsets.py relaxed
Writes data/gen_sets/mp20/n14_<name>.pkl ({"structures", "ids"}).
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

from b13_pilot import NOISE_A, cart_noise  # noqa: E402
from ndutils.corruptions import isometry, make_supercell  # noqa: E402
from ndutils.paths import DATA_DIR  # noqa: E402

GS = DATA_DIR / "gen_sets" / "mp20"


def write(name, structs, ids):
    fp = GS / f"n14_{name}.pkl"
    if fp.exists():
        raise FileExistsError(fp)
    with open(fp, "wb") as fh:
        pickle.dump({"structures": structs, "ids": ids}, fh)
    print(f"wrote {fp.name}: {len(structs)}")


def controls(n=1000):
    train = pickle.load(open(GS / "train.pkl", "rb"))["structures"]
    rng = np.random.default_rng(0)
    pick = np.sort(rng.choice(len(train), size=n, replace=False))
    ids = [f"row{j}" for j in pick]
    write("train_iso", [isometry(train[j], rng) for j in pick], ids)
    write("train_super", [make_supercell(train[j], rng) for j in pick], ids)
    for a in NOISE_A:
        write(f"train_noise_{a:.2f}", [cart_noise(train[j], a, rng) for j in pick], ids)


def relaxed():
    from pymatgen.core import Structure
    root = DATA_DIR / "n13_full"
    names = [n for n in json.loads((root / "sets" / "_names.json").read_text())
             if n == "test" or n.startswith("gen_")]
    for name in names:
        rl = {}
        for f in sorted((root / "C").glob(f"{name}_relax_[0-9][0-9][0-9][0-9][0-9].pkl")):
            c = pickle.load(open(f, "rb"))
            for k, r in enumerate(c["results"]):
                rl[c["start"] + k] = r
        ok = sorted(i for i, r in rl.items() if "relaxed" in r)
        write(f"relaxed_{name}", [Structure.from_dict(rl[i]["relaxed"]) for i in ok],
              [f"row{i}" for i in ok])


if __name__ == "__main__":
    {"controls": controls, "relaxed": relaxed}[sys.argv[1]]()
