#!/usr/bin/env python3
"""E4 supplement — spatial-chemical assignment-collision scan.

Manuscript reference: paper_v4.tex, Supplementary
``\\label{sec:supp_assignment_details}`` (placeholder) and the
"averaging loss" bullet in the Discussion, which cites the
"~40% at n >= 10" collision rate.

Protocol (paper_v2 Task 7 spec)
-------------------------------
For a stratified structural sample (30 structures per atom count,
n in {2,...,10}, drawn deterministically from alex-mp-20 train):

1. Enumerate *compatible decorations* of each structure: every distinct
   assignment of its own species multiset over its sites (all
   permutations, identical-species exchanges deduplicated).  When the
   count exceeds ``--max-decor`` (default 250), a uniform seeded
   subsample is drawn.
2. Compute ``AMD_chem`` for every decoration: the late-fusion chemical
   AMD (shell-completed, ``chem_multiplicity_average=True``, k =
   ``--k``, default 40) under both the modified-Pettifor scale and the
   MatterVial PCA-15 embedding (paper defaults).  The spatial
   neighbour list is structure-fixed and computed once per structure;
   chemical distances come from a precomputed embedding-distance
   matrix, matching ``compute_amd_late_fusion`` exactly.
3. Group decorations whose ``AMD_chem`` vectors coincide
   (``||Δ||_inf`` < ``--tol``).  Each group of size >= 2 is a collision
   candidate.
4. Isometry oracle: ``StructureMatcher`` at the E4 tolerances
   (``ltol = stol = 1e-4``, ``angle_tol = 0.05``).  A collision is
   *confirmed* only when a vector-identical pair is non-isometric —
   assignments related by a symmetry of the naked point set are
   isometric by construction and are not obstructions.
5. Averaging-loss attribution: for confirmed collision pairs, compare
   the per-site chemical neighbour rows (pre-averaging ``chem_rows``).
   If the sorted row multisets differ while their means coincide, the
   collision is *averaging loss* (the per-atom PDD would separate the
   pair); if the rows are also identical, it is a *chemical
   coincidence* (an embedding degeneracy, not averaging).

Outputs
-------
  figures/e4_assignment_collisions.json      summary + rates by n
  figures/e4_assignment_scan_table.csv       one row per (embedding, n, structure)
  figures/e4_assignment_collision_pairs.csv  one row per confirmed pair

Usage
-----
    python e4_assignment_collisions.py [--n-jobs 8] [--sample 30]
                                       [--embedding both]
"""

from __future__ import annotations

import argparse
import itertools
import json
import logging
import sys
from collections import defaultdict
from math import factorial
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from pymatgen.core import Lattice, Structure
from pymatgen.analysis.structure_matcher import StructureMatcher

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_HERE.parent.parent / "src"))

from xtaldist.embeddings import Embedding, load_embeddings  # noqa: E402
from xtaldist.fusion import _knearest_spatial_completed  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("e4_assignment")

ALEX_MP20 = (
    _HERE.parent.parent.parent
    / "xtaldist_inv" / "data" / "alex_mp_20" / "train.parquet"
)

# Isometry-oracle tolerances — same as GUIDE_E4's tight matcher.
MATCHER = StructureMatcher(
    ltol=1e-4, stol=1e-4, angle_tol=0.05,
    primitive_cell=True, scale=True, attempt_supercell=False,
)

ELEMENTS = ["H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne",
            "Na", "Mg", "Al", "Si", "P", "S", "Cl", "Ar", "K", "Ca",
            "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn",
            "Ga", "Ge", "As", "Se", "Br", "Kr", "Rb", "Sr", "Y", "Zr",
            "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn",
            "Sb", "Te", "I", "Xe", "Cs", "Ba", "La", "Ce", "Pr", "Nd",
            "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb",
            "Lu", "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg",
            "Tl", "Pb", "Bi"]

SHELL_TOL = 1e-3  # spatial shell grouping tolerance (compute_amd_late_fusion default)


# ---------------------------------------------------------------------------
# sampling
# ---------------------------------------------------------------------------

def sample_cohort(parquet: Path, per_n: int, ns: list[int],
                  seed: int) -> pd.DataFrame:
    """Stratified sample: ``per_n`` structures per atom count n in ``ns``."""
    df = pd.read_parquet(
        parquet,
        columns=["positions", "cell", "atomic_numbers", "material_id",
                 "space_group"],
    )
    df["n_sites"] = df["atomic_numbers"].str.len()
    rng = np.random.default_rng(seed)
    rows = []
    for n in ns:
        sub = df[df["n_sites"] == n]
        take = min(per_n, len(sub))
        idx = rng.choice(len(sub), size=take, replace=False)
        rows.append(sub.iloc[idx])
        log.info("n=%d: %d available, sampled %d", n, len(sub), take)
    return pd.concat(rows).reset_index(drop=True)


def row_to_structure(row) -> Structure | None:
    try:
        species = [ELEMENTS[int(z) - 1] for z in row["atomic_numbers"]]
        return Structure(
            lattice=Lattice(np.stack(row["cell"]).astype(float)),
            species=species,
            coords=np.stack(row["positions"]).astype(float),
            coords_are_cartesian=True,
        )
    except Exception:
        return None


# ---------------------------------------------------------------------------
# decorations
# ---------------------------------------------------------------------------

def n_distinct_assignments(multiset: list[int]) -> int:
    """Number of distinct species assignments: n! / prod(m_i!)."""
    from collections import Counter
    denom = 1
    for c in Counter(multiset).values():
        denom *= factorial(c)
    return factorial(len(multiset)) // denom


def enumerate_decorations(species: np.ndarray, max_decor: int,
                          seed: int) -> np.ndarray:
    """All compatible decorations, or a seeded uniform subsample.

    species codes are ints indexing ``ELEMENTS``; identical-species
    exchanges are deduplicated.
    """
    codes = species.tolist()
    total = n_distinct_assignments(codes)
    if total <= 4 * max_decor:
        perms = np.array(sorted(set(itertools.permutations(codes))),
                         dtype=np.int64)
        if len(perms) <= max_decor:
            return perms
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(perms), size=max_decor, replace=False)
        return perms[np.sort(idx)]
    # Total too large to enumerate: rejection-sample unique permutations.
    rng = np.random.default_rng(seed)
    seen: set[tuple] = set()
    out = []
    n = len(codes)
    base = np.asarray(codes, dtype=np.int64)
    while len(out) < max_decor:
        p = tuple(rng.permutation(base))
        if p not in seen:
            seen.add(p)
            out.append(p)
    return np.array(out, dtype=np.int64)


# ---------------------------------------------------------------------------
# chemical AMD per decoration (neighbour list cached per structure)
# ---------------------------------------------------------------------------

def chem_amd_and_rows(site_dists, site_idx, D_e, dec,
                      k: int) -> tuple[np.ndarray, np.ndarray]:
    """AMD_chem and per-site chem rows for one decoration.

    Replicates ``compute_amd_late_fusion``'s
    ``chem_multiplicity_average=True`` branch using a cached completed
    neighbour list and a pairwise embedding-distance matrix ``D_e``
    (unit-normalised embedding vectors, as ``site_embedding``).
    """
    m = len(dec)
    chem_rows = np.zeros((m, k))
    for i in range(m):
        d = site_dists[i]
        idx = site_idx[i]
        n = len(d)
        raw = D_e[dec[i], dec[idx]]
        avg = raw.copy()
        start = 0
        for s in range(1, n + 1):
            if s == n or (d[s] - d[start]) > SHELL_TOL:
                avg[start:s] = raw[start:s].mean()
                start = s
        chem_rows[i] = avg[:k]
    return chem_rows.mean(axis=0), chem_rows


def rows_differ(r1: np.ndarray, r2: np.ndarray, tol: float) -> bool:
    """Whether two per-site row multisets differ (per-atom PDD).

    Rows are sorted lexicographically and compared pairwise, so the
    multisets of *rows* (not just pooled entries) must coincide.
    """
    s1 = r1[np.lexsort(r1.T[::-1])]
    s2 = r2[np.lexsort(r2.T[::-1])]
    return not np.allclose(s1, s2, atol=tol, rtol=0)


# ---------------------------------------------------------------------------
# per-structure worker
# ---------------------------------------------------------------------------

def scan_structure(rec: dict, emb_norm: np.ndarray,
                   k: int, max_decor: int, tol: float,
                   max_pairs: int = 3) -> dict:
    base = rec["structure"]
    species_codes = np.array([ELEMENTS.index(s.specie.symbol)
                              for s in base], dtype=np.int64)
    decorations = enumerate_decorations(
        species_codes, max_decor, seed=rec["row_id"] + 17)

    # One completed neighbour list for the whole decoration family.
    site_dists, site_idx = _knearest_spatial_completed(base, k,
                                                       tol=SHELL_TOL)

    # Pairwise embedding distances restricted to the species present.
    present = sorted(set(species_codes.tolist()))
    local = {g: i for i, g in enumerate(present)}
    E = emb_norm[present]              # (n_species, d)
    D_e = np.linalg.norm(
        E[:, None, :] - E[None, :, :], axis=-1)  # (n_species, n_species)
    dec_local = np.vectorize(local.__getitem__)(species_codes)

    vectors, rows = [], []
    for dec in decorations:
        dl = np.vectorize(local.__getitem__)(dec)
        amd_chem, chem_rows = chem_amd_and_rows(
            site_dists, site_idx, D_e, dl, k)
        vectors.append(amd_chem)
        rows.append(chem_rows)
    vectors = np.array(vectors)

    # Group decorations by identical AMD_chem.
    keys = np.round(vectors / max(tol, 1e-12)).astype(np.int64)
    groups: dict[tuple, list[int]] = defaultdict(list)
    for i, key in enumerate(map(tuple, keys)):
        groups[key].append(i)

    pairs_out = []
    n_cand = 0
    n_isometric = 0
    for members in groups.values():
        if len(members) < 2:
            continue
        for a, b in itertools.combinations(members, 2):
            if np.max(np.abs(vectors[a] - vectors[b])) >= tol:
                continue
            n_cand += 1
            if len(pairs_out) >= max_pairs:
                continue
            sa, sb = decorations[a], decorations[b]
            s_a = base.copy(); s_b = base.copy()
            for i in range(len(base)):
                s_a.replace(i, ELEMENTS[sa[i]])
                s_b.replace(i, ELEMENTS[sb[i]])
            try:
                iso = MATCHER.fit(s_a, s_b)
            except Exception:
                iso = None
            if iso:
                n_isometric += 1
                continue  # symmetry of the naked point set — isometric
            pairs_out.append({
                "dec_a": [ELEMENTS[c] for c in sa],
                "dec_b": [ELEMENTS[c] for c in sb],
                "amd_chem_linf": float(np.max(np.abs(
                    vectors[a] - vectors[b]))),
                "averaging_loss": bool(
                    rows_differ(rows[a], rows[b], tol)),
            })

    return {
        "row_id": rec["row_id"],
        "material_id": rec["material_id"],
        "n_sites": rec["n_sites"],
        "space_group": rec["space_group"],
        "n_species": int(len(set(species_codes.tolist()))),
        "n_decorations": int(len(decorations)),
        "n_candidate_groups": int(sum(1 for v in groups.values()
                                      if len(v) >= 2)),
        "n_candidate_pairs": int(n_cand),
        "n_isometric_pairs": int(n_isometric),
        "collision": bool(pairs_out),
        "pairs": pairs_out,
    }


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=int, default=30,
                    help="structures per atom count (paper: 30)")
    ap.add_argument("--ns", type=int, nargs="+",
                    default=list(range(2, 11)))
    ap.add_argument("--k", type=int, default=40)
    ap.add_argument("--max-decor", type=int, default=250)
    ap.add_argument("--tol", type=float, default=1e-6)
    ap.add_argument("--n-jobs", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--embedding", choices=["pettifor", "pettifor_raw",
                                            "mattervial_pca", "all"],
                    default="all")
    ap.add_argument("--out", type=Path,
                    default=_HERE / "figures" / "e4_assignment_collisions")
    args = ap.parse_args()

    cohort = sample_cohort(ALEX_MP20, args.sample, args.ns, args.seed)
    log.info("cohort: %d structures", len(cohort))

    recs = []
    skipped = 0
    for i, r in cohort.iterrows():
        s = row_to_structure(r)
        if s is None or not s.is_ordered:
            skipped += 1
            continue
        recs.append({
            "row_id": int(i),
            "material_id": r["material_id"],
            "space_group": r["space_group"],
            "n_sites": int(r["n_sites"]),
            "structure": s,
        })
    if skipped:
        log.warning("skipped %d unordered/unparseable structures",
                    skipped)

    def as_matrix(emb: dict[str, np.ndarray],
                  normalise: bool) -> np.ndarray:
        # ``normalise=True`` matches xtaldist.io.site_embedding exactly:
        # unit-normalise when the norm is nonzero *and* d > 1.  For 1-D
        # embeddings unit-normalisation collapses every positive value
        # to +1, so production code skips it (io.site_embedding); the
        # scan reports the raw-scale rates for "pettifor".  A
        # ``normalise=False`` variant is kept as an explicit control.
        W = np.zeros((len(ELEMENTS), len(next(iter(emb.values())))))
        for i, sym in enumerate(ELEMENTS):
            v = np.asarray(emb[sym], dtype=np.float64)
            n = np.linalg.norm(v)
            W[i] = v / n if (normalise and n > 0 and len(v) > 1) else v
        return W

    emb_specs = {}
    if args.embedding in ("pettifor", "all"):
        emb_specs["pettifor"] = as_matrix(
            load_embeddings(Embedding.PETTIFOR), normalise=True)
    if args.embedding in ("pettifor_raw", "all"):
        emb_specs["pettifor_raw"] = as_matrix(
            load_embeddings(Embedding.PETTIFOR), normalise=False)
    if args.embedding in ("mattervial_pca", "all"):
        emb_specs["mattervial_pca15"] = as_matrix(
            load_embeddings(Embedding.MATTERVIAL_PCA, pca_dim=15),
            normalise=True)

    all_tables, all_pairs, summary = [], [], {}
    for emb_name, emb_norm in emb_specs.items():
        log.info("=== embedding: %s ===", emb_name)
        results = Parallel(n_jobs=args.n_jobs, verbose=5)(
            delayed(scan_structure)(rec, emb_norm, args.k,
                                    args.max_decor, args.tol)
            for rec in recs)

        for res in results:
            all_tables.append({
                "embedding": emb_name,
                "n_sites": res["n_sites"],
                "material_id": res["material_id"],
                "space_group": res["space_group"],
                "n_species": res["n_species"],
                "n_decorations": res["n_decorations"],
                "n_candidate_groups": res["n_candidate_groups"],
                "n_candidate_pairs": res["n_candidate_pairs"],
                "n_isometric_pairs": res["n_isometric_pairs"],
                "collision": res["collision"],
            })
            for j, p in enumerate(res["pairs"]):
                all_pairs.append({
                    "embedding": emb_name,
                    "n_sites": res["n_sites"],
                    "material_id": res["material_id"],
                    "pair_idx": j,
                    "dec_a": " ".join(p["dec_a"]),
                    "dec_b": " ".join(p["dec_b"]),
                    "amd_chem_linf": p["amd_chem_linf"],
                    "averaging_loss": p["averaging_loss"],
                })

        tab = pd.DataFrame(all_tables)
        sub = (tab[tab["embedding"] == emb_name]
               if "embedding" in tab else tab.iloc[0:0])
        rate_by_n = sub.groupby("n_sites")["collision"].mean()
        summary[emb_name] = {
            "rate_by_n": {int(n): float(v)
                          for n, v in rate_by_n.items()},
            "n_structures": len(results),
            "n_colliding_structures": int(sum(r["collision"]
                                              for r in results)),
            "k": args.k, "max_decor": args.max_decor, "tol": args.tol,
        }
        log.info("collision rate by n: %s",
                 {n: round(v, 3) for n, v in rate_by_n.items()})

    args.out.parent.mkdir(parents=True, exist_ok=True)
    out_json = args.out.with_suffix(".json")
    out_json.write_text(json.dumps(summary, indent=2))
    pd.DataFrame(all_tables).to_csv(
        args.out.parent / "e4_assignment_scan_table.csv", index=False)
    pd.DataFrame(all_pairs).to_csv(
        args.out.parent / "e4_assignment_collision_pairs.csv",
        index=False)
    log.info("wrote %s + scan table + pairs csv", out_json)


if __name__ == "__main__":
    main()
