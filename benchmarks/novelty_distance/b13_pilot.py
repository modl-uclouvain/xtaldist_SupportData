"""N13 pilot of the revised novelty evaluation (reports/NOVELTY_REFRAME_PLAN.md, step 1).

Query sets (n each), always against the full MP-20 training split as reference:
  train_iso          training structures, random rigid isometry      (known: copies)
  train_super        training structures, random supercell            (known: copies)
  train_noise_XX     training structures, Cartesian noise XX A        (copies with known distortion)
  test               MP-20 test structures                            (realistic floor)
  gen_<model>        xtalmet generated sets (6 generators)            (measured)

Component A  R nearest-training distance (L-inf on f_R, k=50, lambda=0.5, lc scale) with top-5
             neighbours; StructureMatcher (pymatgen defaults) on those 5 as referee.
Component B  block of R that sets the nearest-training distance.
Component C1 MACE-MP-0b3 (medium) single-point energy -> energy above hull against xtalmet's
             MP phase diagram (uncorrected GGA/GGA+U entries, 2025-06-18), as in xtalmet.
Component C2 FIRE + FrechetCellFilter relaxation (fmax 0.05 eV/A, <= 500 steps) of n_relax
             structures per generator and of the test set; R(before, after) and its block.

Stages are cached in data/n13_pilot_cache/<tag>/ so the run resumes after a timeout.
Run (novelty_env):  python b13_pilot.py --n 50 --n-relax 10 --n-jobs 16
Output: data/n13_pilot<tag>.json
"""
from __future__ import annotations

import argparse
import gzip
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

from ndutils.corruptions import isometry, make_supercell  # noqa: E402
from ndutils.paths import DATA_DIR, DEV  # noqa: E402
from ndutils.rfeatures import f_r_vector, load_static_embeddings, r_descriptor  # noqa: E402
from ndutils.structures import load_mp20, load_xtalmet  # noqa: E402

K = 50
W_CHEM = 0.5
SCALE = "lc"
GENERATORS = ["mattergen", "diffcsp", "diffcsppp", "cdvae", "adit", "chemeleon"]
NOISE_A = [0.01, 0.03, 0.1]
MACE_MODEL = Path.home() / ".cache/mace/macemp0b3mediummodel"
PPD_PATH = DEV / "data/xtalmet_phase_diagram/ppd-mp_all_entries_uncorrected_250618.pkl.gz"
# block layout of f_R: [log s | shape (k) | log a_lat | lattice shape (k) | gaussian (5)]
BLOCKS = (["scale"] + ["crystal_shape"] * K + ["lattice_scale"] + ["lattice_shape"] * K
          + ["gaussian"] * 5)


def featurize(structs, emb, n_jobs):
    def one(s):
        try:
            return f_r_vector(r_descriptor(s, emb, k=K, w_chem=W_CHEM, scale=SCALE))
        except Exception:
            return np.full(2 * K + 7, np.nan)
    return np.vstack(Parallel(n_jobs=n_jobs)(delayed(one)(s) for s in structs))


def cart_noise(s, sigma_a, rng):
    t = s.copy()
    cart = t.cart_coords + rng.normal(0.0, sigma_a, t.cart_coords.shape)
    for i, c in enumerate(cart):
        t.replace(i, t[i].species, c, coords_are_cartesian=True)
    return t


def top5(q, ref, chunk=256):
    """Chebyshev distances of each query to its 5 nearest reference rows, and the block of the
    largest component difference for the nearest one."""
    d_out, i_out, b_out = [], [], []
    for a in range(0, len(q), chunk):
        qa = q[a:a + chunk]
        d = np.full((len(qa), len(ref)), np.inf)
        for c in range(0, len(ref), 4096):
            d[:, c:c + 4096] = np.abs(qa[:, None, :] - ref[None, c:c + 4096, :]).max(-1)
        idx = np.argsort(d, axis=1)[:, :5]
        d_out.append(np.take_along_axis(d, idx, 1))
        i_out.append(idx)
        for r in range(len(qa)):
            diff = np.abs(qa[r] - ref[idx[r, 0]])
            b_out.append(BLOCKS[int(np.argmax(diff))] if diff.max() > 1e-9 else "none")
    return np.vstack(d_out), np.vstack(i_out), b_out


def sm_match(query, cands):
    from pymatgen.analysis.structure_matcher import StructureMatcher
    sm = StructureMatcher()
    out = []
    for j, c in enumerate(cands):
        try:
            if sm.fit(query, c):
                out.append(j)
        except Exception:
            pass
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--n-relax", type=int, default=10)
    ap.add_argument("--n-jobs", type=int, default=16)
    ap.add_argument("--train-limit", type=int, default=None, help="debug only")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    cache = DATA_DIR / "n13_pilot_cache" / (args.tag or "main")
    cache.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    # --- reference: MP-20 training split ---------------------------------------------------
    train, train_df = load_mp20("train", n=args.train_limit, seed=0)
    emb = load_static_embeddings()
    f_train_path = cache / "f_train.npy"
    if f_train_path.exists():
        F_train = np.load(f_train_path)
    else:
        F_train = featurize(train, emb, args.n_jobs)
        np.save(f_train_path, F_train)
    ok_train = np.isfinite(F_train).all(1)
    print(f"[ref] train {len(train)} structures, {ok_train.sum()} featurised ({time.time()-t0:.0f}s)",
          flush=True)

    # --- query sets ------------------------------------------------------------------------
    pick = rng.choice(np.flatnonzero(ok_train), size=args.n, replace=False)
    sets = {
        "train_iso": [isometry(train[i], rng) for i in pick],
        "train_super": [make_supercell(train[i], rng) for i in pick],
    }
    for a in NOISE_A:
        sets[f"train_noise_{a:.2f}"] = [cart_noise(train[i], a, rng) for i in pick]
    test, _ = load_mp20("test", n=args.n, seed=0)
    sets["test"] = list(test)
    for m in GENERATORS:
        g = load_xtalmet(m)
        sets[f"gen_{m}"] = [g[i] for i in rng.choice(len(g), size=args.n, replace=False)]
    source_idx = {name: pick.tolist() for name in sets if name.startswith("train_")}

    results = {"protocol": {"k": K, "w_chem": W_CHEM, "scale": SCALE, "n": args.n,
                            "n_relax": args.n_relax, "n_train_ref": int(ok_train.sum()),
                            "structure_matcher": "pymatgen defaults (ltol 0.2, stol 0.3, angle 5)",
                            "energy_model": str(MACE_MODEL.name),
                            "phase_diagram": PPD_PATH.name, "noise_A": NOISE_A},
               "sets": {}}
    ref_idx = np.flatnonzero(ok_train)
    F_ref = F_train[ok_train]

    # --- A + B ------------------------------------------------------------------------------
    for name, S in sets.items():
        fp = cache / f"A_{name}.json"
        if fp.exists():
            results["sets"][name] = json.loads(fp.read_text())
            continue
        F = featurize(S, emb, args.n_jobs)
        ok = np.isfinite(F).all(1)
        d5, i5, blk = top5(F[ok], F_ref)
        nn_train = ref_idx[i5]
        matches = Parallel(n_jobs=args.n_jobs)(
            delayed(sm_match)(S[q], [train[j] for j in nn_train[r]])
            for r, q in enumerate(np.flatnonzero(ok)))
        rec = {"n": len(S), "n_featurised": int(ok.sum()),
               "nn_dist": d5[:, 0].tolist(), "top5_dist": d5.tolist(),
               "nn_block": blk, "sm_match_ranks": matches,
               "nn_train_index": nn_train[:, 0].tolist()}
        if name in source_idx:  # is the nearest neighbour the true source structure?
            src = np.asarray(source_idx[name])[ok]
            rec["nn_is_source"] = (nn_train[:, 0] == src).tolist()
        fp.write_text(json.dumps(rec))
        results["sets"][name] = rec
        print(f"[A] {name:18s} median R nn {np.median(d5[:,0]):.4f}  SM match any-of-5 "
              f"{np.mean([len(m) > 0 for m in matches]):.2f}  ({time.time()-t0:.0f}s)", flush=True)

    # --- C1 + C2 -----------------------------------------------------------------------------
    from ase.filters import FrechetCellFilter
    from ase.optimize import FIRE
    from mace.calculators import mace_mp
    from pymatgen.entries.computed_entries import ComputedEntry
    from pymatgen.io.ase import AseAtomsAdaptor
    calc = mace_mp(model=str(MACE_MODEL), device="cpu", default_dtype="float64")
    with gzip.open(PPD_PATH, "rb") as fh:
        ppd = pickle.load(fh)
    print(f"[C] MACE + phase diagram loaded ({time.time()-t0:.0f}s)", flush=True)

    def ehull(struct, energy):
        try:
            e = ComputedEntry(struct.composition.element_composition, energy)
            return float(ppd.get_e_above_hull(e, allow_negative=True))
        except Exception:
            return float("nan")

    for name, S in sets.items():
        if name.startswith("train_iso") or name.startswith("train_super"):
            continue  # identical energies to the source structures
        fp = cache / f"C_{name}.json"
        if fp.exists():
            results["sets"][name].update(json.loads(fp.read_text()))
            continue
        rec = {"ehull": [], "fmax": [], "relax": []}
        for s in S:
            a = AseAtomsAdaptor.get_atoms(s); a.calc = calc
            try:
                e = a.get_potential_energy()
                rec["fmax"].append(float(np.linalg.norm(a.get_forces(), axis=1).max()))
                rec["ehull"].append(ehull(s, e))
            except Exception:
                rec["fmax"].append(float("nan")); rec["ehull"].append(float("nan"))
        if name == "test" or name.startswith("gen_"):
            F_before = featurize(S[:args.n_relax], emb, 1)
            for i, s in enumerate(S[:args.n_relax]):
                a = AseAtomsAdaptor.get_atoms(s); a.calc = calc
                r = {"i": i}
                try:
                    e0 = a.get_potential_energy() / len(a)
                    t1 = time.time()
                    opt = FIRE(FrechetCellFilter(a), logfile=None)
                    conv = bool(opt.run(fmax=0.05, steps=500))
                    s_rel = AseAtomsAdaptor.get_structure(a)
                    e1 = a.get_potential_energy() / len(a)
                    f_after = featurize([s_rel], emb, 1)[0]
                    diff = np.abs(F_before[i] - f_after)
                    r.update(converged=conv, steps=int(opt.nsteps), sec=time.time() - t1,
                             e_drop_per_atom=float(e0 - e1),
                             ehull_relaxed=ehull(s_rel, e1 * len(a)),
                             r_before_after=float(np.nanmax(diff)),
                             r_block=BLOCKS[int(np.nanargmax(diff))],
                             sm_before_after=bool(sm_match(s, [s_rel])))
                except Exception as exc:
                    r.update(error=f"{type(exc).__name__}: {exc}"[:200])
                rec["relax"].append(r)
        fp.write_text(json.dumps(rec))
        results["sets"][name].update(rec)
        rl = [r for r in rec["relax"] if "steps" in r]
        print(f"[C] {name:18s} median E_hull {np.nanmedian(rec['ehull']):.3f} eV/at; "
              f"relaxed {len(rl)}/{len(rec['relax'])}"
              + (f", conv {np.mean([r['converged'] for r in rl]):.2f}, "
                 f"median {np.median([r['steps'] for r in rl]):.0f} steps / "
                 f"{np.median([r['sec'] for r in rl]):.1f}s, median R(before,after) "
                 f"{np.median([r['r_before_after'] for r in rl]):.3f}" if rl else "")
              + f"  ({time.time()-t0:.0f}s)", flush=True)

    out = DATA_DIR / f"n13_pilot{args.tag}.json"
    out.write_text(json.dumps(results))
    print(f"wrote {out} ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
