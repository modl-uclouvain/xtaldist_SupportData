"""Assemble data/gen_sets/<dataset>/ — the generation sets shared by B1/B2/B7.

Contents:
  train.pkl / calib.pkl   written by b2 itself (aligned with R filtering)
  corrupt_<name>_<lev>.pkl   linked/copied from data/corrupted/<dataset>/
  xtalmet_<model>.pkl        5k subsamples of the generator pickles
  clean_test.pkl             held-out test reference

Usage (xtaldist_env):
  python prep_gen_sets.py --dataset mp20
"""

from __future__ import annotations

import argparse
import pickle
import shutil
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

from ndutils.paths import DATA_DIR  # noqa: E402
from ndutils.structures import load_alex_mp20, load_mp20, load_xtalmet  # noqa: E402

XTALMET_MODELS = ["mattergen", "diffcsp", "diffcsppp", "cdvae", "adit", "chemeleon"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="mp20")
    ap.add_argument("--n-xtalmet", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    gs = DATA_DIR / "gen_sets" / args.dataset
    gs.mkdir(parents=True, exist_ok=True)

    # corrupted sets dumped by b1 --dump-corrupted
    corr_dir = DATA_DIR / "corrupted" / args.dataset
    n_link = 0
    if corr_dir.exists():
        for p in sorted(corr_dir.glob("*.pkl")):
            if p.stem == "train_pool":
                continue
            dst = gs / f"corrupt_{p.stem}.pkl"
            if not dst.exists():
                shutil.copyfile(p, dst)
            n_link += 1
    print(f"copied {n_link} corrupted sets")

    # xtalmet generator subsamples
    import numpy as np
    rng = np.random.default_rng(args.seed)
    for m in XTALMET_MODELS:
        dst = gs / f"xtalmet_{m}.pkl"
        if dst.exists():
            continue
        structs = load_xtalmet(m)
        sel = rng.choice(len(structs), min(args.n_xtalmet, len(structs)),
                         replace=False)
        with open(dst, "wb") as fh:
            pickle.dump({"structures": [structs[i] for i in sel]}, fh)
        print(f"wrote {dst.name} ({len(sel)})")

    # clean held-out test reference
    dst = gs / "clean_test.pkl"
    if not dst.exists():
        load = load_mp20 if args.dataset == "mp20" else load_alex_mp20
        test_s, _ = load("test", n=5000, seed=args.seed)
        with open(dst, "wb") as fh:
            pickle.dump({"structures": test_s}, fh)
        print(f"wrote clean_test.pkl ({len(test_s)})")


if __name__ == "__main__":
    main()
