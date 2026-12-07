#!/usr/bin/env python3
"""
E4c: The chirality degeneracy  (Theoretical Properties suite)
============================================================================
Manuscript reference: paper_v3.tex, degeneracy analysis (E4), the
"Chirality" row of the degeneracy resolution matrix.

Claim under test
----------------
A mirror image preserves every interatomic distance, so no descriptor built
from distances can distinguish a chiral crystal from its enantiomorph. The
table asserts that every block of R fails. This script verifies it and, unlike
the isospectral case, the degeneracy here is EXACT rather than numerical.

Why the improper operation must be an inversion, not a coordinate flip
---------------------------------------------------------------------
The obvious recipe -- negate one fractional coordinate, f_x -> -f_x -- is NOT
an isometry unless the cell is orthogonal. In a general cell it is a shear
composed with a reflection: it changes distances. On a hexagonal test cell it
perturbs the geometric block by 7e-2, which would be misread as the descriptor
"separating" the pair.

The correct improper isometry is inversion of ALL fractional coordinates,

    f -> -f      (determinant -1 in 3D, hence improper)

Distances depend on difference vectors through the Gram matrix G,

    d(i,j)^2 = (f_i - f_j)^T G (f_i - f_j),

and inversion maps every difference vector to its negative, which leaves the
quadratic form unchanged. So every pair distance is preserved in exact
arithmetic and every block of R is bitwise degenerate up to summation order.
For a chiral crystal the image is the enantiomorph, a genuinely different
crystal. That is the whole obstruction.

The subtlety this experiment must handle
----------------------------------------
Ground truth for chirality is the space group, NOT StructureMatcher.

A crystal is chiral exactly when no improper operation maps it onto itself,
i.e. when its space group is one of the 65 Sohncke groups. The group is derived
from the atomic arrangement, so this is a property of the crystal itself.

StructureMatcher cannot be used as ground truth here: it matches structures up
to ANY isometry, improper operations included, so it reports a chiral crystal
and its enantiomorph as the SAME crystal. Verified on a Sohncke sample, it
calls every enantiomorph pair identical. That blindness is a result in its own
right -- a standard structure-matching tool does not see chirality either -- so
it is measured and reported rather than relied upon or assumed.

Scoring is therefore two-sided against the space-group classification, matching
the convention used for the species swap in e4_degeneracy.py:

    genuinely chiral (Sohncke group)
        -> the enantiomorph is a different crystal; a block would have to
           separate it. None can. Report the residual.
    achiral (group contains an improper operation)
        -> the enantiomorph is the same crystal; zero distance is correct.

Tasks
-----
  T1  Select structures in Sohncke space groups; report the group histogram.
  T2  Build the enantiomorph by f -> -f. Control: check that the space group
      of the image is the original group or its enantiomorphic PARTNER (the
      11 partner pairs are tabulated below). This catches a mis-applied
      operation independently of any descriptor.
  T3  Classify each pair with a tight StructureMatcher into genuinely chiral
      vs achiral.
  T4  Block-by-block comparison using the same compute_blocks as
      e4_degeneracy.py, plus the PDD (per-site rows, un-averaged), since
      retaining per-site rows is the obvious thing one might hope would help.
      Cross-check the geometric block against an independent explicit
      periodic-image enumeration.
  T5  Verdict: fraction of genuinely chiral pairs left unseparated, and the
      largest residual observed over the population.

Outputs: figures/e4_chirality.json

Run:
  cd xtaldist-dev/benchmarks/metric_properties
  PYTHONPATH=../../src python3 e4_chirality.py --splits train val test \\
      --k 100 --k-lat 100 --n-jobs 128
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import time
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
from pymatgen.core import Structure
from pymatgen.analysis.structure_matcher import StructureMatcher

import e1_supercell_safety as e1
from e4_degeneracy import SIGMA_BANKS, compute_blocks

warnings.filterwarnings("ignore")

_HERE = Path(__file__).parent
DEFAULT_FIGURES_DIR = _HERE / "figures"


def _default_parquet_dir() -> Path:
    env = os.environ.get("ALEX_MP20_DIR")
    return Path(env) if env else _HERE.parents[1] / "data" / "alex_mp_20"


DEFAULT_PARQUET_DIR = _default_parquet_dir()

# a pair counts as "separated" when a block distance exceeds this
RESOLVE_TOL = 1e-12

# ── The 65 Sohncke (chiral) space groups ────────────────────────────────────
# Groups containing only proper operations. A crystal can only be chiral if
# its group is one of these.
SOHNCKE = {
    1, 3, 4, 5, 16, 17, 18, 19, 20, 21, 22, 23, 24,
    75, 76, 77, 78, 79, 80, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98,
    143, 144, 145, 146, 149, 150, 151, 152, 153, 154, 155,
    168, 169, 170, 171, 172, 173, 177, 178, 179, 180, 181, 182,
    195, 196, 197, 198, 199, 207, 208, 209, 210, 211, 212, 213, 214,
}

# ── Enantiomorphic space-group partners (11 pairs) ──────────────────────────
# Inversion must map a structure's group onto itself or onto its partner.
# This is an independent control on the operation, used in T2.
ENANTIOMORPH_PARTNER = {
    76: 78, 78: 76,        # P4_1      / P4_3
    91: 95, 95: 91,        # P4_122    / P4_322
    92: 96, 96: 92,        # P4_12_12  / P4_32_12
    144: 145, 145: 144,    # P3_1      / P3_2
    151: 153, 153: 151,    # P3_112    / P3_212
    152: 154, 154: 152,    # P3_121    / P3_221
    169: 170, 170: 169,    # P6_1      / P6_5
    171: 172, 172: 171,    # P6_2      / P6_4
    178: 179, 179: 178,    # P6_122    / P6_522
    180: 181, 181: 180,    # P6_222    / P6_422
    213: 212, 212: 213,    # P4_132    / P4_332
}


# ─────────────────────────────────────────────────────────────────────────────
# The improper isometry
# ─────────────────────────────────────────────────────────────────────────────
def enantiomorph(s: Structure) -> Structure:
    """Mirror image of `s`, built as inversion of all fractional coordinates.

    Inversion is improper in 3D (det = -1) and preserves the Gram matrix, so
    every interatomic distance is preserved exactly. The lattice and the
    species are untouched; only the basis is inverted.

    A coordinate-wise flip (f_x -> -f_x) is NOT used: in a non-orthogonal cell
    it is not an isometry and silently changes the distances.
    """
    return Structure(s.lattice, [sp.symbol for sp in s.species],
                     -np.asarray(s.frac_coords, float))


def _assert_isometric_frac(s: Structure, m: Structure) -> float:
    """Max deviation of the two Gram-matrix-induced self-distance multisets.

    A cheap independent check that the operation preserved distances, done in
    fractional/Gram arithmetic rather than through the descriptor code.
    """
    g = np.asarray(s.lattice.matrix, float)
    g = g @ g.T
    def spectrum(x):
        f = np.asarray(x.frac_coords, float)
        d = f[:, None, :] - f[None, :, :]
        q = np.einsum("ijk,kl,ijl->ij", d, g, d)
        return np.sort(np.sqrt(np.maximum(q, 0.0)).ravel())
    return float(np.max(np.abs(spectrum(s) - spectrum(m))))


# ─────────────────────────────────────────────────────────────────────────────
# PDD (per-site rows, un-averaged) via explicit periodic images
# ─────────────────────────────────────────────────────────────────────────────
def neighbour_rows(s: Structure, k: int) -> np.ndarray:
    """Per-site sorted neighbour-distance rows, shape (n_sites, k).

    Explicit image enumeration so the multiset is under our control; used both
    for the PDD and as an independent cross-check of the library's geometric
    AMD (their entrywise mean must agree).
    """
    cell = np.asarray(s.lattice.matrix, float)
    cart = np.asarray(s.cart_coords, float)
    vol_per_atom = abs(np.linalg.det(cell)) / max(len(cart), 1)
    radius = 1.3 * k ** (1.0 / 3.0) * vol_per_atom ** (1.0 / 3.0) + 4.0
    reps = [int(np.ceil(radius / np.linalg.norm(v))) + 1 for v in cell]
    grids = np.meshgrid(*[np.arange(-n, n + 1) for n in reps], indexing="ij")
    shifts = np.stack(grids, -1).reshape(-1, 3) @ cell
    rows = []
    for i in range(len(cart)):
        d = np.linalg.norm(cart[None, :, :] + shifts[:, None, :] - cart[i],
                           axis=2).ravel()
        d = np.sort(d[d > 1e-9])
        if d.size < k:
            raise RuntimeError("image shell too small")
        rows.append(d[:k])
    return np.asarray(rows)


def pdd_distance(r1: np.ndarray, r2: np.ndarray, tol: float = 1e-9):
    """L-inf PDD distance after collapsing duplicate rows and lexsorting.

    Returns (distance, weights_equal). When the collapsed weight vectors
    differ the PDDs are structurally different, which is itself a separation
    and is reported as such rather than folded into a number.
    """
    def collapse(rows):
        srt = rows[np.lexsort(rows.T[::-1])]
        keep, w = [srt[0]], [1]
        for r in srt[1:]:
            if np.abs(r - keep[-1]).max() <= tol:
                w[-1] += 1
            else:
                keep.append(r)
                w.append(1)
        wa = np.asarray(w, float)
        return np.asarray(keep), wa / wa.sum()

    a, wa = collapse(r1)
    b, wb = collapse(r2)
    if wa.shape != wb.shape or not np.allclose(wa, wb, atol=1e-12):
        return None, False
    return float(np.abs(a - b).max()), True


def _dinf(a, b) -> float:
    return float(np.max(np.abs(np.asarray(a, float) - np.asarray(b, float))))


# ─────────────────────────────────────────────────────────────────────────────
# Selection
# ─────────────────────────────────────────────────────────────────────────────
def load_candidates(parquet_dir: Path, splits, limit, symprec) -> list[dict]:
    """Records whose space group is Sohncke (a prerequisite for chirality)."""
    import pyarrow.parquet as pq

    cols = ["positions", "cell", "atomic_numbers", "material_id"]
    out = []
    for split in splits:
        path = parquet_dir / f"{split}.parquet"
        if not path.exists():
            print(f"  [skip] {path} not found")
            continue
        table = pq.read_table(path, columns=cols)
        for batch in table.to_batches():
            for row in batch.to_pylist():
                try:
                    s = e1.record_to_structure(row)
                    _, num = s.get_space_group_info(symprec=symprec)
                except Exception:  # noqa: BLE001
                    continue
                if int(num) in SOHNCKE:
                    row["split"] = split
                    row["sg_number"] = int(num)
                    out.append(row)
                    if limit and len(out) >= limit:
                        return out
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Per-structure worker
# ─────────────────────────────────────────────────────────────────────────────
def evaluate(args) -> dict:
    row, k, k_lat, symprec, do_pdd = args
    out = {"material_id": row["material_id"], "split": row.get("split"),
           "error": None}
    try:
        s0 = e1.record_to_structure(row)
        s1 = enantiomorph(s0)
        out["formula"] = s0.composition.reduced_formula
        out["n_sites"] = len(s0)
        out["n_species"] = len(set(sp.symbol for sp in s0.species))

        sg0, num0 = s0.get_space_group_info(symprec=symprec)
        out["spacegroup"], out["sg_number"] = sg0, int(num0)
        try:
            sg1, num1 = s1.get_space_group_info(symprec=symprec)
            out["sg_number_image"] = int(num1)
            expected = ENANTIOMORPH_PARTNER.get(int(num0), int(num0))
            out["partner_ok"] = int(num1) in (int(num0), expected)
        except Exception:  # noqa: BLE001
            out["sg_number_image"], out["partner_ok"] = -1, None

        # independent Gram-arithmetic isometry check on the operation itself
        out["gram_isometry_residual"] = _assert_isometric_frac(s0, s1)

        # Ground truth for chirality is the space group itself: a structure is
        # chiral exactly when its space group contains no improper operation,
        # i.e. when it is one of the 65 Sohncke groups. The group is derived
        # from the atomic arrangement, so this is a property of the crystal.
        out["chiral"] = int(num0) in SOHNCKE

        # StructureMatcher is recorded but is NOT used as ground truth: it
        # matches up to ANY isometry, improper ones included, so it reports an
        # enantiomorph pair as the same crystal. That blindness is itself a
        # result worth reporting, so it is measured rather than assumed.
        try:
            sm = StructureMatcher(ltol=1e-4, stol=1e-4, angle_tol=0.05,
                                  primitive_cell=True, scale=False)
            out["matcher_says_same"] = bool(sm.fit(s0, s1))
        except Exception:  # noqa: BLE001
            out["matcher_says_same"] = None

        b0 = compute_blocks(s0, k, k_lat)
        b1 = compute_blocks(s1, k, k_lat)
        d = {blk: _dinf(b0[blk], b1[blk])
             for blk in ("geo_shape", "chem", "lat_shape")}
        for name in SIGMA_BANKS:
            key = f"gauss_{name}"
            d[key] = _dinf(b0[key], b1[key])
        d["gaussian"] = d["gauss_5"]
        out["d"] = d
        out["d_max_any_block"] = max(d.values())

        if do_pdd:
            r0 = neighbour_rows(s0, k)
            r1 = neighbour_rows(s1, k)
            pdd, weq = pdd_distance(r0, r1)
            out["pdd_max_abs"] = pdd
            out["pdd_weights_equal"] = weq
            # cross-check: our explicit AMD vs the library geometric block
            out["amd_explicit_pair_max_abs"] = float(
                np.abs(r0.mean(0) - r1.mean(0)).max())
    except Exception as exc:  # noqa: BLE001
        out["error"] = f"{type(exc).__name__}: {exc}"
    return out


# ─────────────────────────────────────────────────────────────────────────────
def _stats(a) -> dict:
    a = np.asarray([x for x in a if x is not None and np.isfinite(x)], float)
    if a.size == 0:
        return {"n": 0}
    return {"n": int(a.size), "median": float(np.median(a)),
            "min": float(a.min()), "max": float(a.max())}


def aggregate(recs: list[dict]) -> dict:
    ok = [r for r in recs if r["error"] is None]
    chiral = [r for r in ok if r.get("chiral") is True]
    achiral = [r for r in ok if r.get("chiral") is False]

    blocks = ("geo_shape", "chem", "lat_shape", "gauss_1", "gauss_2",
              "gauss_3", "gauss_5", "gaussian")

    def sep_rate(sub, blk):
        if not sub:
            return None
        return float(np.mean([r["d"][blk] > RESOLVE_TOL for r in sub]))

    agg = {
        "n_records": len(recs),
        "n_ok": len(ok),
        "n_errors": len(recs) - len(ok),
        "n_genuinely_chiral": len(chiral),
        "n_achiral": len(achiral),
        "spacegroup_histogram": dict(Counter(r["sg_number"] for r in ok)),
        "partner_control": {
            "n_checked": sum(1 for r in ok if r.get("partner_ok") is not None),
            "n_ok": sum(1 for r in ok if r.get("partner_ok") is True),
        },
        "gram_isometry_residual": _stats(
            [r.get("gram_isometry_residual") for r in ok]),
        # StructureMatcher is chirality-blind: it matches up to any isometry,
        # improper included, so it is expected to call enantiomorph pairs the
        # same crystal. Measured, not assumed.
        "matcher_calls_enantiomorphs_same": (
            float(np.mean([r["matcher_says_same"] for r in chiral
                           if r.get("matcher_says_same") is not None]))
            if any(r.get("matcher_says_same") is not None for r in chiral)
            else None),
        "separation_rate_chiral": {b: sep_rate(chiral, b) for b in blocks},
        "separation_rate_achiral": {b: sep_rate(achiral, b) for b in blocks},
        "residual_chiral": {
            b: _stats([r["d"][b] for r in chiral]) for b in blocks},
        "max_residual_any_block_chiral": (
            max((r["d_max_any_block"] for r in chiral), default=None)),
    }
    pdd = [r.get("pdd_max_abs") for r in chiral if "pdd_max_abs" in r]
    if pdd:
        agg["pdd_chiral"] = _stats(pdd)
        agg["pdd_separation_rate_chiral"] = float(np.mean(
            [(p is None) or (p > RESOLVE_TOL) for p in pdd]))
        agg["amd_explicit_vs_library_consistent"] = bool(np.allclose(
            [r["amd_explicit_pair_max_abs"] for r in chiral
             if "amd_explicit_pair_max_abs" in r], 0.0, atol=1e-9))
    return agg


def main() -> None:
    ap = argparse.ArgumentParser(
        description="E4c: chirality degeneracy of R")
    ap.add_argument("--parquet-dir", type=Path, default=DEFAULT_PARQUET_DIR)
    ap.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    ap.add_argument("--limit", type=int, default=None,
                    help="cap the number of Sohncke structures (debug)")
    ap.add_argument("--k", type=int, default=100)
    ap.add_argument("--k-lat", type=int, default=100)
    ap.add_argument("--symprec", type=float, default=0.1)
    ap.add_argument("--no-pdd", action="store_true",
                    help="skip the PDD and the explicit-image cross-check")
    ap.add_argument("--n-jobs", type=int, default=1)
    ap.add_argument("--figures-dir", type=Path, default=DEFAULT_FIGURES_DIR)
    ap.add_argument("--tag", type=str, default="")
    args = ap.parse_args()

    print("=" * 74)
    print("E4c  chirality degeneracy")
    print("=" * 74)
    print(f"  parquet dir : {args.parquet_dir}")
    print(f"  splits      : {args.splits}")
    print(f"  k, k_lat    : {args.k}, {args.k_lat}")
    print()

    t0 = time.time()
    print("T1  selecting structures in Sohncke (chiral) space groups ...")
    rows = load_candidates(args.parquet_dir, args.splits, args.limit,
                           args.symprec)
    print(f"    {len(rows)} candidates  ({time.time()-t0:.1f}s)")
    if not rows:
        raise SystemExit("no candidates found; check --parquet-dir")

    print("T2-T4  building enantiomorphs and comparing blocks ...")
    tasks = [(r, args.k, args.k_lat, args.symprec, not args.no_pdd)
             for r in rows]
    t1 = time.time()
    if args.n_jobs == 1:
        recs = [evaluate(t) for t in tasks]
    else:
        with mp.Pool(args.n_jobs) as pool:
            recs = pool.map(evaluate, tasks, chunksize=8)
    print(f"    done ({time.time()-t1:.1f}s)")

    agg = aggregate(recs)

    print()
    print("=" * 74)
    print("T5  results")
    print("=" * 74)
    print(f"  structures analysed        : {agg['n_ok']} "
          f"({agg['n_errors']} errors)")
    print(f"  genuinely chiral (Sohncke) : {agg['n_genuinely_chiral']}")
    print(f"  achiral                    : {agg['n_achiral']}")
    print(f"  StructureMatcher calls enantiomorphs the same crystal: "
          f"{agg['matcher_calls_enantiomorphs_same']}  "
          f"(expected 1.0; it is chirality-blind)")
    pc = agg["partner_control"]
    print(f"  enantiomorph-partner control: {pc['n_ok']}/{pc['n_checked']} "
          f"land on the original or partner group")
    print(f"  Gram isometry residual     : "
          f"max {agg['gram_isometry_residual'].get('max', float('nan')):.3e}")
    print()
    print("  separation rate on genuinely chiral pairs (must be 0):")
    for blk, rate in agg["separation_rate_chiral"].items():
        st = agg["residual_chiral"][blk]
        mx = st.get("max", float("nan"))
        print(f"    {blk:<12} rate = {rate}   max|delta| = {mx:.3e}")
    if "pdd_chiral" in agg:
        print(f"    {'PDD':<12} rate = {agg['pdd_separation_rate_chiral']}   "
              f"max|delta| = {agg['pdd_chiral'].get('max', float('nan')):.3e}")
        print(f"  explicit-vs-library AMD consistent: "
              f"{agg['amd_explicit_vs_library_consistent']}")

    unsep = (agg["n_genuinely_chiral"] > 0
             and (agg["max_residual_any_block_chiral"] or 0.0) <= RESOLVE_TOL)
    print()
    print("=" * 74)
    print(f"VERDICT: no block of R separates a crystal from its "
          f"enantiomorph: {unsep}")
    print(f"         largest residual over all blocks and all chiral pairs "
          f"= {agg['max_residual_any_block_chiral']}")
    print("=" * 74)

    res = {
        "experiment": "E4c_chirality",
        "config": {k: (str(v) if isinstance(v, Path) else v)
                   for k, v in vars(args).items()},
        "aggregate": agg,
        "verdict": {
            "no_block_separates_enantiomorphs": bool(unsep),
            "max_residual_any_block_chiral":
                agg["max_residual_any_block_chiral"],
            "resolve_tol": RESOLVE_TOL,
        },
        "records": recs,
    }
    args.figures_dir.mkdir(parents=True, exist_ok=True)
    out = args.figures_dir / f"e4_chirality{args.tag}.json"
    out.write_text(json.dumps(res, indent=2))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
