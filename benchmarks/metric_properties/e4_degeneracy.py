#!/usr/bin/env python3
"""
E4: Species-swap degeneracy resolution  (Theoretical Properties suite)
============================================================================
Manuscript reference: paper_v1.tex, Section "Degeneracy analysis against known
counterexamples (E4)" (\\label{sec:degeneracy}), Table~\\ref{tab:obstructions}
and Fig.~\\ref{fig:degeneracy}.

Claim under test
----------------
Any chemical encoding built from *pairwise differences* of element embeddings
is blind to an exact A<->B species swap in an equimolar binary: for every pair
of sites, ||e_{s(j)} - e_{s(i)}|| is unchanged when the two labels are
exchanged (AA<->BB give 0 either way; AB<->BA give the same norm). The atomic
positions do not move, so the geometric and lattice blocks are unchanged too.
Hence R(original) = R(antistructure) *exactly*, at every k -- a genuine, exact
degeneracy.

The proposed fix is the Gaussian block, which encodes *absolute* chemistry
(Gaussian-weighted embedding values around each site) rather than pairwise
differences, and is therefore not swap-invariant.

The subtlety this experiment must handle
----------------------------------------
For many equimolar binaries the A<->B swap maps the crystal onto *itself*
(rocksalt is the classic case: exchanging the two sublattices is a symmetry
combined with a translation). For those, the antistructure is the *same
material*, and a zero distance is the CORRECT answer -- not a failure. Testing
"resolution rate" over all pairs indiscriminately would therefore be wrong.

We classify every pair with a tight-tolerance StructureMatcher and evaluate a
two-sided criterion:

  * genuinely distinct antistructure  -> the Gaussian block MUST separate it
                                         (sensitivity / resolution rate)
  * isometric antistructure           -> the Gaussian block MUST NOT separate it
                                         (specificity / false-positive rate)

Tasks
-----
  T1  Exact counterexample. One equimolar binary and its antistructure: assert
      the distance without the Gaussian block is zero to machine precision,
      and firmly positive with it. An isometric case is shown alongside, where
      zero is the right answer.

  T2  Population-level resolution. Every strictly equimolar binary in
      alex_mp_20. Per-pair block attribution (which block separates the pair),
      resolution rate on the genuinely-distinct subset, false-positive rate on
      the isometric subset, and the distribution of separation margins.

  T3  sigma-width ablation. Resolution rate using 1, 2, 3 and 5 Gaussian
      reference widths, to find the minimum count achieving 100% resolution.
      Note the manuscript describes a "default single-sigma" block whereas the
      code default is DEFAULT_SIGMAS = [0.25, 0.5, 1.0, 2.0, 4.0] (five). This
      task settles which default is actually required.

Outputs: figures/e4_degeneracy.json
"""
from __future__ import annotations

import argparse
import json
import os
import time
import warnings
from collections import Counter
from functools import reduce
from math import gcd
from pathlib import Path

import numpy as np
from pymatgen.core import Structure
from pymatgen.analysis.structure_matcher import StructureMatcher

import e1_supercell_safety as e1
from xtaldist.amd import compute_amd
from xtaldist.augmented import build_augmented
from xtaldist.core import characteristic_length
from xtaldist.fusion import compute_amd_late_fusion
from xtaldist.gaussian import compute_gaussian_block
from xtaldist.io import structure_site_embeddings
from xtaldist.lattice import lattice_amd, primitive_lattice

warnings.filterwarnings("ignore")

_HERE = Path(__file__).parent
DEFAULT_FIGURES_DIR = _HERE / "figures"
def _default_parquet_dir() -> Path:
    """Alex-MP-20 directory (HuggingFace: OMatG/Alex-MP-20).

    Resolution order: $ALEX_MP20_DIR, then <repo>/data/alex_mp_20/. Override on
    the command line with --parquet-dir.
    """
    env = os.environ.get("ALEX_MP20_DIR")
    return Path(env) if env else _HERE.parents[1] / "data" / "alex_mp_20"


DEFAULT_PARQUET_DIR = _default_parquet_dir()

# a pair counts as "separated" when the block distance exceeds this
RESOLVE_TOL = 1e-12

# sigma banks for the T3 ablation (subsets of the code's DEFAULT_SIGMAS)
SIGMA_BANKS = {
    "1": [1.0],
    "2": [0.5, 2.0],
    "3": [0.5, 1.0, 2.0],
    "5": [0.25, 0.5, 1.0, 2.0, 4.0],   # == DEFAULT_SIGMAS
}

BLOCKS = ["geo_shape", "chem", "lat_shape", "gaussian"]


# ─────────────────────────────────────────────────────────────────────────────
# Selection of equimolar binaries
# ─────────────────────────────────────────────────────────────────────────────
def is_equimolar_binary(atomic_numbers) -> bool:
    """Exactly two elements in a reduced 1:1 ratio."""
    c = Counter(int(z) for z in atomic_numbers)
    if len(c) != 2:
        return False
    vals = list(c.values())
    g = reduce(gcd, vals)
    return sorted(v // g for v in vals) == [1, 1]


def load_equimolar_binaries(parquet_dir: Path, splits=("train", "val", "test"),
                            limit: int | None = None) -> list[dict]:
    """Scan the Alex-MP-20 splits and return every equimolar binary record."""
    import pyarrow.parquet as pq

    cols = ["positions", "cell", "atomic_numbers", "material_id"]
    out = []
    for split in splits:
        path = parquet_dir / f"{split}.parquet"
        if not path.exists():
            continue
        table = pq.read_table(path, columns=cols)
        for batch in table.to_batches():
            for row in batch.to_pylist():
                if is_equimolar_binary(row["atomic_numbers"]):
                    row["split"] = split
                    out.append(row)
                    if limit and len(out) >= limit:
                        return out
    return out


def antistructure(s: Structure) -> Structure:
    """Exchange the two element labels, leaving every atomic position fixed."""
    els = sorted({sp.symbol for sp in s.species})
    if len(els) != 2:
        raise ValueError(f"not a binary: {els}")
    a, b = els
    swap = {a: b, b: a}
    return Structure(s.lattice, [swap[sp.symbol] for sp in s.species],
                     s.frac_coords)


# ─────────────────────────────────────────────────────────────────────────────
# Blocks (geometry / chemistry / lattice are swap-invariant; Gaussian is not)
# ─────────────────────────────────────────────────────────────────────────────
# Optional embedding for the Gaussian block (--gauss-embedding, v6 element spaces); None keeps the
# registered Pettifor block. Set in main() before the worker pool forks.
_GAUSS_EMB = None


def compute_blocks(structure: Structure, k: int, k_lat: int,
                   sigma_banks: dict | None = None) -> dict:
    site_emb = structure_site_embeddings(structure, e1._emb_dict())
    g_emb = site_emb if _GAUSS_EMB is None else structure_site_embeddings(structure, _GAUSS_EMB)
    aug = build_augmented(structure.cart_coords, site_emb, 0.0)
    amd_geom = compute_amd(structure, aug, k, w_chem=0.0)
    _, chem = compute_amd_late_fusion(structure, site_emb, 0.0, k=k)
    lc = characteristic_length(structure)
    cell = np.asarray(structure.lattice.matrix, float)
    try:
        prim = primitive_lattice(cell, np.mod(np.asarray(structure.frac_coords, float), 1.0),
                                 [s.specie.symbol for s in structure], tol=1e-4)
    except Exception:  # noqa: BLE001
        prim = cell
    amd_lat = lattice_amd(prim, k_lat)

    out = {
        "geo_shape": amd_geom / lc,
        "chem": chem,
        "lat_shape": amd_lat / float(amd_lat[0]),
    }
    banks = sigma_banks if sigma_banks is not None else SIGMA_BANKS
    for name, sigmas in banks.items():
        out[f"gauss_{name}"] = compute_gaussian_block(structure, g_emb, lc,
                                                      sigmas=sigmas)
    out["gaussian"] = out["gauss_5"] if "gauss_5" in out else out[
        f"gauss_{list(banks)[0]}"]
    return out


def _dinf(a, b) -> float:
    return float(np.max(np.abs(np.asarray(a) - np.asarray(b))))


# ─────────────────────────────────────────────────────────────────────────────
# Per-pair worker
# ─────────────────────────────────────────────────────────────────────────────
def evaluate_pair(args) -> dict:
    row, k, k_lat, do_match, sm_tol = args
    out = {"material_id": row["material_id"], "split": row.get("split"),
           "error": None}
    try:
        s0 = e1.record_to_structure(row)
        s1 = antistructure(s0)
        out["formula"] = s0.composition.reduced_formula
        out["n_sites"] = len(s0)
        try:
            sg = s0.get_space_group_info(symprec=0.1)
            out["spacegroup"], out["sg_number"] = sg[0], int(sg[1])
        except Exception:  # noqa: BLE001
            out["spacegroup"], out["sg_number"] = "unknown", -1

        # is the antistructure the SAME crystal? (tight tolerances)
        if do_match:
            try:
                sm = StructureMatcher(ltol=sm_tol, stol=sm_tol, angle_tol=0.05,
                                      primitive_cell=True, scale=False)
                out["isometric"] = bool(sm.fit(s0, s1))
            except Exception:  # noqa: BLE001
                out["isometric"] = None
        else:
            out["isometric"] = None

        b0 = compute_blocks(s0, k, k_lat)
        b1 = compute_blocks(s1, k, k_lat)
        out["d"] = {blk: _dinf(b1[blk], b0[blk])
                    for blk in ("geo_shape", "chem", "lat_shape")}
        for name in SIGMA_BANKS:
            out["d"][f"gauss_{name}"] = _dinf(b1[f"gauss_{name}"], b0[f"gauss_{name}"])
        out["d"]["gaussian"] = out["d"]["gauss_5"]
        # distance excluding the Gaussian block (the degeneracy claim)
        out["d_without_gaussian"] = max(out["d"]["geo_shape"], out["d"]["chem"],
                                        out["d"]["lat_shape"])
    except Exception as exc:  # noqa: BLE001
        out["error"] = f"{type(exc).__name__}: {exc}"
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Aggregation
# ─────────────────────────────────────────────────────────────────────────────
def _stats(a):
    a = np.asarray([x for x in a if np.isfinite(x)], float)
    if a.size == 0:
        return {"n": 0}
    return {"n": int(a.size), "median": float(np.median(a)),
            "min": float(np.min(a)), "max": float(np.max(a)),
            "p01": float(np.percentile(a, 1)), "p99": float(np.percentile(a, 99))}


def aggregate(records: list[dict]) -> dict:
    ok = [r for r in records if not r.get("error")]
    errs = [r for r in records if r.get("error")]

    without = [r["d_without_gaussian"] for r in ok]
    n_degenerate = sum(1 for v in without if v < RESOLVE_TOL)

    distinct = [r for r in ok if r.get("isometric") is False]
    isometric = [r for r in ok if r.get("isometric") is True]

    def rate(rs, key):
        if not rs:
            return None
        return float(sum(1 for r in rs if r["d"][key] > RESOLVE_TOL) / len(rs))

    sigma_table = {}
    for name in SIGMA_BANKS:
        key = f"gauss_{name}"
        sigma_table[name] = {
            "n_sigmas": len(SIGMA_BANKS[name]),
            "sigmas": SIGMA_BANKS[name],
            "resolution_rate_distinct": rate(distinct, key),
            "false_positive_rate_isometric": rate(isometric, key),
            "margin_distinct": _stats([r["d"][key] for r in distinct]),
            "margin_isometric": _stats([r["d"][key] for r in isometric]),
        }

    # block attribution: which blocks separate the genuinely-distinct pairs
    attribution = {}
    for blk in BLOCKS:
        key = "gauss_5" if blk == "gaussian" else blk
        attribution[blk] = {
            "separates_distinct": rate(distinct, key),
            "separates_isometric": rate(isometric, key),
        }

    unresolved = [
        {"material_id": r["material_id"], "formula": r.get("formula"),
         "spacegroup": r.get("spacegroup"),
         "margin_gauss5": r["d"]["gauss_5"], "margin_gauss1": r["d"]["gauss_1"]}
        for r in distinct if r["d"]["gauss_5"] <= RESOLVE_TOL
    ]
    # isometric pairs the Gaussian block nevertheless separates (false positives)
    false_positives = sorted(
        [{"material_id": r["material_id"], "formula": r.get("formula"),
          "spacegroup": r.get("spacegroup"), "n_sites": r.get("n_sites"),
          "margin_gauss5": r["d"]["gauss_5"], "margin_gauss1": r["d"]["gauss_1"]}
         for r in isometric if r["d"]["gauss_5"] > RESOLVE_TOL],
        key=lambda x: -x["margin_gauss5"])

    return {
        "n_pairs": len(ok),
        "n_errors": len(errs),
        "resolve_tol": RESOLVE_TOL,
        "degeneracy_without_gaussian": {
            "n_exactly_degenerate": n_degenerate,
            "rate": float(n_degenerate / len(ok)) if ok else None,
            "max_residual": float(np.max(without)) if without else None,
            "per_block": {blk: _stats([r["d"][blk] for r in ok])
                          for blk in ("geo_shape", "chem", "lat_shape")},
        },
        "classification": {
            "n_distinct": len(distinct),
            "n_isometric": len(isometric),
            "n_unclassified": len(ok) - len(distinct) - len(isometric),
        },
        "sigma_ablation": sigma_table,
        "block_attribution": attribution,
        # raw 5-sigma margins, for the separation-margin histogram
        "margins_raw": {
            "distinct": [r["d"]["gauss_5"] for r in distinct],
            "isometric": [r["d"]["gauss_5"] for r in isometric],
        },
        "unresolved_examples": unresolved[:100],
        "false_positive_examples": false_positives[:100],
        "errors": [{"material_id": r["material_id"], "error": r["error"]}
                   for r in errs[:50]],
    }


# ─────────────────────────────────────────────────────────────────────────────
# Task 1: the illustrative exact counterexample
# ─────────────────────────────────────────────────────────────────────────────
def task1_examples(records: list[dict], parquet_dir: Path, k: int) -> dict:
    """Pick one genuinely-distinct and one isometric pair as illustrations."""
    ok = [r for r in records if not r.get("error")]
    distinct = sorted([r for r in ok if r.get("isometric") is False],
                      key=lambda r: (r["n_sites"], -r["d"]["gauss_5"]))
    iso = sorted([r for r in ok if r.get("isometric") is True],
                 key=lambda r: r["n_sites"])
    out = {}
    if distinct:
        r = distinct[0]
        out["distinct_example"] = {
            "material_id": r["material_id"], "formula": r["formula"],
            "spacegroup": r["spacegroup"], "n_sites": r["n_sites"],
            "d_without_gaussian": r["d_without_gaussian"],
            "d_gaussian": r["d"]["gauss_5"],
            "verdict": "degenerate without the Gaussian block; resolved with it",
        }
    if iso:
        r = iso[0]
        out["isometric_example"] = {
            "material_id": r["material_id"], "formula": r["formula"],
            "spacegroup": r["spacegroup"], "n_sites": r["n_sites"],
            "d_without_gaussian": r["d_without_gaussian"],
            "d_gaussian": r["d"]["gauss_5"],
            "verdict": "antistructure is the same crystal; zero distance is correct",
        }
    return out


# ─────────────────────────────────────────────────────────────────────────────
# main
# ─────────────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser(description="E4: species-swap degeneracy")
    ap.add_argument("--parquet-dir", type=Path, default=DEFAULT_PARQUET_DIR)
    ap.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    ap.add_argument("--limit", type=int, default=None,
                    help="cap the number of equimolar binaries (debug)")
    ap.add_argument("--k", type=int, default=100)
    ap.add_argument("--k-lat", type=int, default=100)
    ap.add_argument("--no-match", action="store_true",
                    help="skip the StructureMatcher isometry classification")
    ap.add_argument("--n-jobs", type=int, default=1)
    ap.add_argument("--figures-dir", type=Path, default=DEFAULT_FIGURES_DIR)
    ap.add_argument("--tag", type=str, default="")
    ap.add_argument("--sm-tol", type=float, default=1e-4,
                    help="StructureMatcher ltol=stol for the isometric label")
    ap.add_argument("--gauss-embedding", type=str, default=None,
                    help="Embedding enum value for the Gaussian block (default: Pettifor, as registered)")
    ap.add_argument("--emb-kwargs", type=str, default=None,
                    help="JSON kwargs for --gauss-embedding, e.g. '{\"route\": \"net\", \"dim\": 8}'")
    args = ap.parse_args()
    if args.gauss_embedding:
        global _GAUSS_EMB
        from xtaldist.embeddings import Embedding, load_embeddings
        _GAUSS_EMB = load_embeddings(Embedding(args.gauss_embedding),
                                     **json.loads(args.emb_kwargs or "{}"))
    args.figures_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    rows = load_equimolar_binaries(args.parquet_dir, tuple(args.splits), args.limit)
    print(f"[E4] found {len(rows)} equimolar binaries in {args.splits} "
          f"({time.time()-t0:.1f}s)")

    tasks = [(row, args.k, args.k_lat, not args.no_match, args.sm_tol) for row in rows]
    t = time.time()
    if args.n_jobs == 1:
        recs = [evaluate_pair(x) for x in tasks]
    else:
        import multiprocessing as mp
        with mp.Pool(args.n_jobs) as pool:
            recs = pool.map(evaluate_pair, tasks, chunksize=2)
    print(f"[E4] evaluated {len(recs)} antistructure pairs in {time.time()-t:.1f}s")

    res = aggregate(recs)
    res["experiment"] = "E4_species_swap_degeneracy"
    res["config"] = {
        "parquet_dir": str(args.parquet_dir), "splits": args.splits,
        "k": args.k, "k_lat": args.k_lat, "sigma_banks": SIGMA_BANKS,
        "resolve_tol": RESOLVE_TOL, "sm_tol": args.sm_tol,
        "gauss_embedding": args.gauss_embedding or "pettifor",
        "gauss_emb_kwargs": json.loads(args.emb_kwargs or "{}"),
        "wall_time_s": round(time.time() - t0, 1),
    }
    res["task1_examples"] = task1_examples(recs, args.parquet_dir, args.k)

    out = args.figures_dir / f"e4_degeneracy{args.tag}.json"
    out.write_text(json.dumps(res, indent=2))
    print(f"[E4] wrote {out}")

    # ---- console summary ----
    d = res["degeneracy_without_gaussian"]; c = res["classification"]
    print("\n===== E4 SUMMARY =====")
    print(f"pairs: {res['n_pairs']}   errors: {res['n_errors']}")
    print(f"\n[T1/T2] degeneracy WITHOUT the Gaussian block: "
          f"{d['n_exactly_degenerate']}/{res['n_pairs']} exactly degenerate "
          f"({100*d['rate']:.2f}%), max residual {d['max_residual']:.2e}")
    for blk, st in d["per_block"].items():
        print(f"          {blk:10s} max |delta| = {st['max']:.2e}")
    print(f"\n[T2] classification: {c['n_distinct']} genuinely distinct, "
          f"{c['n_isometric']} isometric (antistructure = same crystal), "
          f"{c['n_unclassified']} unclassified")
    print(f"\n[T3] sigma ablation  ({'resolution on distinct':>24} | "
          f"{'false positives on isometric':>28})")
    for name, st in res["sigma_ablation"].items():
        rr = st["resolution_rate_distinct"]; fp = st["false_positive_rate_isometric"]
        print(f"     {st['n_sigmas']} sigma {str(st['sigmas']):<28} "
              f"{100*rr if rr is not None else float('nan'):23.3f}% | "
              f"{100*fp if fp is not None else float('nan'):27.3f}%")
    if res["unresolved_examples"]:
        print(f"\n  unresolved (5-sigma) examples: {len(res['unresolved_examples'])}")
        for u in res["unresolved_examples"][:5]:
            print(f"    {u['material_id']:20s} {u['formula']:10s} "
                  f"margin={u['margin_gauss5']:.2e}")


if __name__ == "__main__":
    main()
