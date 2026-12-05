"""N13 full run, CPU analysis: merge b13_identity.py and b13_energy.py outputs per structure.

Adds, per structure:
  ehull            energy above hull of the as-given structure (MACE-MP-0b3 energy against
                   xtalmet's MP phase diagram, uncorrected GGA/GGA+U, 2025-06-18); NaN with a
                   reason when the hull query fails
  relaxed (subset) ehull_relaxed, e_drop_per_atom, steps, converged,
                   r_before_after (L-inf on f_R) and the block that moved most,
                   sm_before_after (StructureMatcher, pymatgen defaults)
Writes data/n13_full<tag>.json (per-structure records per set) and prints a summary.

Run (novelty_env):  python b13_analyze.py --n-jobs 32 [--tag _test]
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

from b13_pilot import BLOCKS, PPD_PATH, featurize, sm_match  # noqa: E402
from ndutils.paths import DATA_DIR  # noqa: E402
from ndutils.rfeatures import load_static_embeddings  # noqa: E402


def load_chunks(pattern_dir: Path, prefix: str, ext: str):
    files = sorted(pattern_dir.glob(f"{prefix}_[0-9][0-9][0-9][0-9][0-9]{ext}"))
    out = []
    for f in files:
        out.append(json.loads(f.read_text()) if ext == ".json" else pickle.load(open(f, "rb")))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-jobs", type=int, default=32)
    ap.add_argument("--tag", default="")
    ap.add_argument("--out", default=None, help="output name under data/ (default n13_full<tag>.json)")
    args = ap.parse_args()
    t0 = time.time()
    root = DATA_DIR / f"n13_full{args.tag}"
    names = json.loads((root / "sets" / "_names.json").read_text())
    from pymatgen.core import Structure
    from pymatgen.entries.computed_entries import ComputedEntry
    with gzip.open(PPD_PATH, "rb") as fh:
        ppd = pickle.load(fh)
    emb = load_static_embeddings()
    print(f"[load] phase diagram ({time.time()-t0:.0f}s)", flush=True)

    def ehull(struct, energy):
        try:
            e = ComputedEntry(struct.composition.element_composition, energy)
            v = float(ppd.get_e_above_hull(e, allow_negative=True))
            return v, None if np.isfinite(v) else "nonfinite"
        except Exception as exc:
            return float("nan"), f"{type(exc).__name__}: {exc}"[:120]

    result = {"protocol": {"identity": "b13_identity.py", "energy": "b13_energy.py",
                           "phase_diagram": PPD_PATH.name}, "sets": {}}
    for name in names:
        with open(root / "sets" / f"{name}.pkl", "rb") as fh:
            S = pickle.load(fh)["structures"]
        rec = {}
        for c in load_chunks(root / "A", name, ".json"):
            for key in ("nn_dist", "nn_train_index", "nn_block", "sm_match_ranks",
                        "source_train_index"):
                if key in c:
                    rec.setdefault(key, []).extend(c[key])
        n = len(rec.get("nn_dist", []))
        sp = [r for c in load_chunks(root / "C", f"{name}_sp", ".pkl") for r in c["results"]]
        if sp:
            eh = [ehull(S[i], r["energy"]) if "energy" in r else (float("nan"), r.get("error"))
                  for i, r in enumerate(sp)]
            rec["ehull"] = [v for v, _ in eh]
            rec["ehull_fail"] = [why for _, why in eh]
            rec["fmax"] = [r.get("fmax", float("nan")) for r in sp]
        rl = {c["start"] + k: r for c in load_chunks(root / "C", f"{name}_relax", ".pkl")
              for k, r in enumerate(c["results"])}  # set index -> record; chunks may be missing
        if rl:
            ok = sorted(i for i, r in rl.items() if "relaxed" in r)
            relaxed = {i: Structure.from_dict(rl[i]["relaxed"]) for i in ok}
            Fb = featurize([S[i] for i in ok], emb, args.n_jobs)
            Fa = featurize([relaxed[i] for i in ok], emb, args.n_jobs)
            sm = Parallel(n_jobs=args.n_jobs)(delayed(sm_match)(S[i], [relaxed[i]]) for i in ok)
            out = []
            for i, r in sorted(rl.items()):
                o = {"i": i, "error": r.get("error")}
                if i in relaxed:
                    j = ok.index(i)
                    diff = np.abs(Fb[j] - Fa[j])
                    good = np.isfinite(diff).all()
                    o.update(converged=r["converged"], steps=r["steps"], sec=r["sec"],
                             e_drop_per_atom=(r["energy"] - r["energy_relaxed"]) / r["natoms"],
                             ehull_relaxed=ehull(relaxed[i], r["energy_relaxed"])[0],
                             r_before_after=float(diff.max()) if good else float("nan"),
                             r_block=BLOCKS[int(np.argmax(diff))] if good and diff.max() > 1e-9
                             else "none",
                             sm_before_after=bool(sm[j]))
                out.append(o)
            rec["relax"] = out
        result["sets"][name] = rec
        e = np.asarray(rec.get("ehull", [np.nan]), float)
        nn = np.asarray(rec["nn_dist"])[:, 0] if n else np.array([np.nan])
        print(f"[{name}] n={n} median nn {np.nanmedian(nn):.4f} "
              f"SM copy {np.mean([len(m) > 0 for m in rec['sm_match_ranks']]):.3f} "
              f"median E_hull {np.nanmedian(e):.3f} (NaN {np.isnan(e).sum()}) "
              f"relaxed {sum('steps' in o for o in rec.get('relax', []))}/{len(rec.get('relax', []))} "
              f"({time.time()-t0:.0f}s)", flush=True)
    out = DATA_DIR / (args.out or f"n13_full{args.tag}.json")
    out.write_text(json.dumps(result))
    print(f"wrote {out} ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
