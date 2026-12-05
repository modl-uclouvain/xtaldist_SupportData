#!/usr/bin/env python3
"""
E1: Supercell safety of the representation R  (Theoretical Properties suite)
============================================================================
Manuscript reference: paper_v1.tex, Section "Supercell safety of the lattice
block (E1)" (\\label{sec:supercell}) and Figure 2(a).

Claim under test
----------------
The metric representation

    R = ( s, AMD_crystal(k)/s, a0_lat, AMD_lat(k_lat)/a0_lat )

must be *identical* for a crystal and any supercell of it. Otherwise the
distance between two materials would change merely because one was described
with a larger unit cell.

  * The crystal-AMD block is supercell-safe for free: a supercell has the
    same per-atom neighbour environment (Widdowson et al. 2022).
  * The lattice block is NOT: a 2x2x2 supercell has lattice vectors twice as
    long, so its raw lattice-AMD is entirely different. The fix is Algorithm 1
    (`xtaldist.lattice.primitive_lattice`): recover the primitive lattice by
    pure linear algebra, then take its AMD. This experiment proves the fix
    both *works* (T1) and is *necessary* (T2), and is *robust* (T3).

Tasks
-----
  T1 - Supercell invariance.  For N structures, build 4 supercell variants
       (2x1x1, 2x2x2, 3x1x1, random non-diagonal |det| in {2,3,4}); compute the
       full R for the original and each variant; measure ||dR||_inf.
       With recovery this must be < 1e-8 for every pair.

  T2 - Ablation (why recovery is necessary).  Disable Algorithm 1 (use the raw
       input-cell lattice AMD) and re-run the same comparison; report the
       median and tail of ||dR||_inf. Without recovery the lattice block is
       inconsistent across supercells and the metric breaks.

  T3 - Robustness / fallback log.  For every (structure, variant) pair, record
       whether primitive-lattice recovery succeeded, raised (try/except
       fallback), or produced a non-invariant R (||dR||_with >= 1e-8). Report
       the honest failure rate; a rate < 0.1% shows the linear-algebra approach
       is robust enough for high-throughput pipelines.

Dataset: Alex-MP-20 (the manuscript's `alex_mp_20`), read from local parquet.

Outputs (matching the phaseN / jarvis benchmark conventions):
  figures/e1_supercell_safety.json   - full results + summary + raw arrays
  figures/e1_supercell_safety.png/.svg - Fig 2(a) style plots
(the plotting lives in e1_make_plots.py so this script stays compute-only)
"""
from __future__ import annotations

import argparse
import json
import os
import time
import warnings
from pathlib import Path
from typing import Optional

import numpy as np

# ── xtaldist imports (submodule-level to avoid heavy __init__ side effects) ──
from xtaldist.amd import compute_amd
from xtaldist.augmented import build_augmented
from xtaldist.embeddings import Embedding, load_embeddings
from xtaldist.io import structure_site_embeddings
from xtaldist.lattice import lattice_amd, primitive_lattice

from pymatgen.core import Structure, Lattice

warnings.filterwarnings("ignore")

_HERE = Path(__file__).parent
DEFAULT_FIGURES_DIR = _HERE / "figures"


def _default_parquet() -> Path:
    """Alex-MP-20 test split (HuggingFace: OMatG/Alex-MP-20).

    Resolution order: $ALEX_MP20_DIR, then <repo>/data/alex_mp_20/. Override on
    the command line with --parquet.
    """
    env = os.environ.get("ALEX_MP20_DIR")
    if env:
        return Path(env) / "test.parquet"
    return _HERE.parents[1] / "data" / "alex_mp_20" / "test.parquet"


DEFAULT_PARQUET = _default_parquet()

# supercell transformation matrices (T of the 3 deterministic variants)
DETERMINISTIC_SUPERCELLS = {
    "2x1x1": np.array([[2, 0, 0], [0, 1, 0], [0, 0, 1]]),
    "2x2x2": np.array([[2, 0, 0], [0, 2, 0], [0, 0, 2]]),
    "3x1x1": np.array([[3, 0, 0], [0, 1, 0], [0, 0, 1]]),
}
INVARIANCE_TOL = 1e-8  # ||dR||_inf threshold asserted in the manuscript


# ─────────────────────────────────────────────────────────────────────────────
# Data loading
# ─────────────────────────────────────────────────────────────────────────────
def load_sample(parquet: Path, n: int, seed: int) -> list[dict]:
    """Return a reproducible random sample of n records (as dicts) from a
    parquet split of Alex-MP-20 (columns positions/cell/atomic_numbers/id)."""
    import pyarrow.parquet as pq
    import pyarrow as pa

    cols = ["positions", "cell", "atomic_numbers", "material_id"]
    table = pq.read_table(parquet, columns=cols)
    n_rows = table.num_rows
    rng = np.random.default_rng(seed)
    idx = rng.choice(n_rows, size=min(n, n_rows), replace=False)
    idx.sort()
    sub = table.take(pa.array(idx))
    return sub.to_pylist()


def record_to_structure(row: dict) -> Structure:
    """Alex-MP-20 record -> pymatgen Structure. positions are CARTESIAN."""
    cell = np.asarray(row["cell"], dtype=float)
    pos = np.asarray(row["positions"], dtype=float)
    Z = [int(z) for z in row["atomic_numbers"]]
    return Structure(Lattice(cell), Z, pos, coords_are_cartesian=True)


# ─────────────────────────────────────────────────────────────────────────────
# Supercell construction
# ─────────────────────────────────────────────────────────────────────────────
def random_nondiagonal_supercell(rng: np.random.Generator) -> np.ndarray:
    """A random *non-diagonal* integer supercell matrix with |det| in {2,3,4}.

    Built as an upper-triangular matrix (integer off-diagonals do not change
    the determinant of a triangular matrix) whose diagonal multiplies to the
    target determinant, then row/col-shuffled so it is genuinely non-diagonal.
    """
    det_target = int(rng.choice([2, 3, 4]))
    diag_options = {
        2: [(2, 1, 1)],
        3: [(3, 1, 1)],
        4: [(4, 1, 1), (2, 2, 1)],
    }[det_target]
    diag = list(diag_options[rng.integers(len(diag_options))])
    rng.shuffle(diag)
    M = np.diag(diag).astype(int)
    # add integer off-diagonal shear in the strictly-upper triangle
    for i in range(3):
        for j in range(i + 1, 3):
            M[i, j] = int(rng.integers(-1, 2))  # in {-1,0,1}
    # guarantee non-diagonal: if it came out diagonal, force one shear
    if np.count_nonzero(M - np.diag(np.diag(M))) == 0:
        M[0, 1] = 1
    assert abs(round(np.linalg.det(M))) == det_target
    return M


def make_supercell(structure: Structure, T: np.ndarray) -> Structure:
    sc = structure.copy()
    sc.make_supercell(T.tolist())
    return sc


# ─────────────────────────────────────────────────────────────────────────────
# R blocks (with and without primitive recovery)
# ─────────────────────────────────────────────────────────────────────────────
_EMB = None  # module-level Pettifor embedding cache (d=1; w_chem=0 => geometry)


def _emb_dict():
    global _EMB
    if _EMB is None:
        _EMB = load_embeddings(Embedding.PETTIFOR)
    return _EMB


def compute_blocks(structure: Structure, k: int, k_lat: int, tol: float):
    """Return (R_with, R_without, status) for one structure.

    R_with    : full R using primitive-lattice recovery (Algorithm 1) -- the
                canonical, supercell-safe representation used in the paper.
    R_without : same crystal block, but lattice block from the RAW input cell
                (Algorithm 1 disabled) -- the T2 ablation.
    status    : "ok" if recovery ran, else "exception:<Type>" (fell back to
                the raw cell inside the try/except, per structure_to_rep).

    Both share the identical crystal block, so any difference between their
    dR values is attributable solely to the lattice-recovery treatment.
    """
    cell = np.asarray(structure.lattice.matrix, float)
    frac = np.mod(np.asarray(structure.frac_coords, float), 1.0)
    species = [site.specie.symbol for site in structure]

    site_emb = structure_site_embeddings(structure, _emb_dict())
    aug = build_augmented(structure.cart_coords, site_emb, 0.0)  # w_chem=0
    amd = compute_amd(structure, aug, k, w_chem=0.0)
    a0 = float(amd[0])
    crystal_block = np.concatenate([[a0], amd / a0])

    # raw lattice block (no recovery) -- T2 ablation
    amd_lat_raw = lattice_amd(cell, k_lat)
    a0lat_raw = float(amd_lat_raw[0])
    lat_block_raw = np.concatenate([[a0lat_raw], amd_lat_raw / a0lat_raw])

    # recovered-primitive lattice block (Algorithm 1) -- canonical
    status = "ok"
    try:
        prim = primitive_lattice(cell, frac, species, tol=tol)
    except Exception as exc:  # noqa: BLE001 -- mirror structure_to_rep fallback
        prim = cell
        status = f"exception:{type(exc).__name__}"
    amd_lat_prim = lattice_amd(prim, k_lat)
    a0lat_prim = float(amd_lat_prim[0])
    lat_block_prim = np.concatenate([[a0lat_prim], amd_lat_prim / a0lat_prim])

    R_with = np.concatenate([crystal_block, lat_block_prim])
    R_without = np.concatenate([crystal_block, lat_block_raw])
    return R_with, R_without, status


def dR_inf(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.max(np.abs(a - b)))


# ─────────────────────────────────────────────────────────────────────────────
# Per-structure evaluation (one worker task)
# ─────────────────────────────────────────────────────────────────────────────
def evaluate_structure(args) -> dict:
    row, k, k_lat, tol, seed = args
    rng = np.random.default_rng(seed)
    out = {"material_id": row["material_id"], "variants": [], "error": None}
    try:
        s0 = record_to_structure(row)
        out["n_sites"] = len(s0)
        Rw0, Ro0, st0 = compute_blocks(s0, k, k_lat, tol)
        out["orig_status"] = st0

        variants = dict(DETERMINISTIC_SUPERCELLS)
        Trand = random_nondiagonal_supercell(rng)
        variants["random_nondiag"] = Trand

        for name, T in variants.items():
            sc = make_supercell(s0, np.asarray(T))
            Rw, Ro, st = compute_blocks(sc, k, k_lat, tol)
            dRw = dR_inf(Rw, Rw0)
            dRo = dR_inf(Ro, Ro0)
            if st.startswith("exception") or st0.startswith("exception"):
                cls = "exception"
            elif dRw >= INVARIANCE_TOL:
                cls = "invariance_fail"
            else:
                cls = "ok"
            out["variants"].append({
                "type": name,
                "det": int(round(abs(np.linalg.det(np.asarray(T, float))))),
                "T": np.asarray(T).astype(int).tolist(),
                "n_sites_super": len(sc),
                "dR_with": dRw,
                "dR_without": dRo,
                "status": st,
                "classification": cls,
            })
    except Exception as exc:  # noqa: BLE001 -- record hard failures, keep going
        out["error"] = f"{type(exc).__name__}: {exc}"
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Aggregation
# ─────────────────────────────────────────────────────────────────────────────
def _stats(arr: list[float]) -> dict:
    if not arr:
        return {"n": 0}
    a = np.asarray(arr, float)
    return {
        "n": int(a.size),
        "median": float(np.median(a)),
        "mean": float(np.mean(a)),
        "p99": float(np.percentile(a, 99)),
        "max": float(np.max(a)),
        "min": float(np.min(a)),
        "frac_below_1e-8": float(np.mean(a < 1e-8)),
    }


def aggregate(records: list[dict], config: dict) -> dict:
    dR_with, dR_without, sc_types = [], [], []
    per_type: dict[str, dict[str, list]] = {}
    n_ok = n_exc = n_inv = n_variant = 0
    hard_errors = []
    failures = []

    for rec in records:
        if rec.get("error"):
            hard_errors.append({"material_id": rec["material_id"],
                                 "error": rec["error"]})
            continue
        for v in rec["variants"]:
            n_variant += 1
            dR_with.append(v["dR_with"])
            dR_without.append(v["dR_without"])
            sc_types.append(v["type"])
            pt = per_type.setdefault(v["type"], {"with": [], "without": []})
            pt["with"].append(v["dR_with"])
            pt["without"].append(v["dR_without"])
            c = v["classification"]
            if c == "ok":
                n_ok += 1
            elif c == "exception":
                n_exc += 1
                failures.append({"material_id": rec["material_id"], **v})
            else:
                n_inv += 1
                failures.append({"material_id": rec["material_id"], **v})

    summary = {
        "n_structures_evaluated": len([r for r in records if not r.get("error")]),
        "n_structures_hard_error": len(hard_errors),
        "n_variant_evaluations": n_variant,
        "with_recovery": _stats(dR_with),
        "without_recovery": _stats(dR_without),
        "robustness": {
            "n_ok": n_ok,
            "n_exception": n_exc,
            "n_invariance_fail": n_inv,
            "failure_rate": float((n_exc + n_inv) / n_variant) if n_variant else None,
            "target": "< 0.001 (0.1%)",
        },
    }
    per_type_stats = {
        t: {"with": _stats(d["with"]), "without": _stats(d["without"])}
        for t, d in per_type.items()
    }
    return {
        "experiment": "E1_supercell_safety",
        "config": config,
        "summary": summary,
        "per_supercell_type": per_type_stats,
        "raw": {
            "dR_with": dR_with,
            "dR_without": dR_without,
            "supercell_type": sc_types,
        },
        "failures": failures[:200],
        "hard_errors": hard_errors[:200],
    }


# ─────────────────────────────────────────────────────────────────────────────
# main
# ─────────────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser(description="E1: supercell safety of R")
    ap.add_argument("--parquet", type=Path, default=DEFAULT_PARQUET)
    ap.add_argument("--n-structures", type=int, default=1000)
    ap.add_argument("--k", type=int, default=100, help="crystal AMD order")
    ap.add_argument("--k-lat", type=int, default=100, help="lattice AMD order")
    ap.add_argument("--tol", type=float, default=1e-4,
                    help="coincidence tolerance for primitive recovery")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-jobs", type=int, default=1)
    ap.add_argument("--figures-dir", type=Path, default=DEFAULT_FIGURES_DIR)
    ap.add_argument("--tag", type=str, default="",
                    help="suffix for output filename, e.g. '_n10000'")
    args = ap.parse_args()

    args.figures_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    print(f"[E1] loading {args.n_structures} structures from {args.parquet.name} ...")
    rows = load_sample(args.parquet, args.n_structures, args.seed)
    print(f"[E1] loaded {len(rows)} rows in {time.time()-t0:.1f}s")

    tasks = [(row, args.k, args.k_lat, args.tol, args.seed + i)
             for i, row in enumerate(rows)]

    t1 = time.time()
    if args.n_jobs == 1:
        records = [evaluate_structure(t) for t in tasks]
    else:
        import multiprocessing as mp
        with mp.Pool(args.n_jobs) as pool:
            records = pool.map(evaluate_structure, tasks, chunksize=4)
    print(f"[E1] evaluated {len(records)} structures "
          f"({sum(len(r.get('variants', [])) for r in records)} variant pairs) "
          f"in {time.time()-t1:.1f}s using {args.n_jobs} job(s)")

    config = {
        "parquet": str(args.parquet),
        "split": args.parquet.stem,
        "n_structures_requested": args.n_structures,
        "k": args.k,
        "k_lat": args.k_lat,
        "tol": args.tol,
        "seed": args.seed,
        "invariance_tol": INVARIANCE_TOL,
        "supercell_types": list(DETERMINISTIC_SUPERCELLS.keys()) + ["random_nondiag"],
        "wall_time_s": round(time.time() - t0, 1),
    }
    results = aggregate(records, config)

    out = args.figures_dir / f"e1_supercell_safety{args.tag}.json"
    with open(out, "w") as fh:
        json.dump(results, fh, indent=2)
    print(f"[E1] wrote {out}")

    # console summary
    s = results["summary"]
    print("\n===== E1 SUMMARY =====")
    print(f"structures: {s['n_structures_evaluated']}  "
          f"variant pairs: {s['n_variant_evaluations']}  "
          f"hard errors: {s['n_structures_hard_error']}")
    w, wo = s["with_recovery"], s["without_recovery"]
    print(f"[T1] WITH recovery    : median={w['median']:.2e}  p99={w['p99']:.2e}  "
          f"max={w['max']:.2e}  frac<1e-8={w['frac_below_1e-8']*100:.2f}%")
    print(f"[T2] WITHOUT recovery : median={wo['median']:.2e}  p99={wo['p99']:.2e}  "
          f"max={wo['max']:.2e}  frac<1e-8={wo['frac_below_1e-8']*100:.2f}%")
    r = s["robustness"]
    print(f"[T3] robustness: ok={r['n_ok']}  exception={r['n_exception']}  "
          f"invariance_fail={r['n_invariance_fail']}  "
          f"failure_rate={r['failure_rate']*100:.3f}%")


if __name__ == "__main__":
    main()
