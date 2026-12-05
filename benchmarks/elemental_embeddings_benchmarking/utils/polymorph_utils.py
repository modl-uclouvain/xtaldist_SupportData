"""
Two-pass truly-random polymorph pair sampler.

Pass 1  build_polymorph_cache()
        Scan every Alexandria parquet once, extract a lightweight metadata
        row (mat_id, reduced_formula, parquet_file, n_sites) for each
        structure using fast JSON parsing — NO full pymatgen Structure
        instantiation.  Result is saved as a compressed parquet (~50 MB for
        5 M structures) and reused on subsequent calls.

Pass 2  sample_polymorph_pairs_random()
        Load the cache, group by formula, compute the total number of
        available polymorph pairs across the entire dataset, then draw
        n_pairs uniformly at random without replacement.  The sampling is
        O(n_groups) in memory — it never enumerates all pairs explicitly.

Pass 3  (inside collect_polymorph_data_random)
        Load only the specific structures required by the sampled pairs,
        grouping reads by parquet file so each file is opened at most once.

Public API
----------
build_polymorph_cache(parquet_dir, cache_path, force_rebuild=False)
sample_polymorph_pairs_random(cache_df, n_pairs, min_group_size, random_state)
collect_polymorph_data_random(parquet_dir, atomic_dir, norm_params, n_pairs,
                               cache_path, load_node_emb_fn, ...)
    -> (selected, pairs, node_mats)
    selected  : list of (formula, mat_id, Structure)
    pairs     : list of (i, j, formula)  — indices into selected
    node_mats : list of np.ndarray | None, same length as selected
"""

from __future__ import annotations

import json
import logging
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# ── Fast metadata extraction (no pymatgen Structure) ──────────────────────────

def _extract_meta_fast(structure_json_str: str) -> tuple[str, int] | None:
    """
    Parse only what we need from a pymatgen Structure JSON string:
      - reduced formula (via pymatgen Composition — lightweight)
      - number of sites

    Returns (reduced_formula, n_sites) or None if the structure is invalid
    (fewer than 2 sites, disordered occupancies, parse error).
    """
    try:
        data = json.loads(structure_json_str)
        sites = data.get("sites", [])
        n_sites = len(sites)
        if n_sites < 2:
            return None
        elements: list[str] = []
        for site in sites:
            sp = site.get("species", [])
            if not sp:
                return None
            if len(sp) > 1:          # disordered — skip
                return None
            elements.append(sp[0]["element"])
        counts = Counter(elements)
        # Compute reduced formula via GCD — avoids importing Composition here
        from math import gcd
        from functools import reduce
        d = reduce(gcd, counts.values())
        formula = "".join(
            f"{el}{(n // d) if (n // d) > 1 else ''}"
            for el, n in sorted(counts.items())
        )
        return formula, n_sites
    except Exception:
        return None


def _apply_meta_fast(structure_json_str: str) -> tuple[str | None, int | None]:
    result = _extract_meta_fast(structure_json_str)
    if result is None:
        return None, None
    return result


# ── Pass 1: build / load metadata cache ───────────────────────────────────────

def build_polymorph_cache(
    parquet_dir: Path,
    cache_path: Path,
    force_rebuild: bool = False,
) -> pd.DataFrame:
    """
    Scan all Alexandria parquets and store lightweight metadata.

    Columns in the returned (and cached) DataFrame:
        mat_id        — structure identifier
        formula       — GCD-reduced formula string (consistent group key)
        parquet_file  — filename of the source parquet
        n_sites       — number of sites in the structure

    The cache is saved to *cache_path* as a compressed parquet file.
    Subsequent calls with force_rebuild=False load and return the cache
    immediately (< 1 s for 5 M rows).

    On first build: expect ~5–15 min for 5 M structures depending on I/O
    speed and CPU.
    """
    if not force_rebuild and cache_path.exists():
        logger.info(
            "[polymorph_utils] Loading existing metadata cache (%s).", cache_path
        )
        return pd.read_parquet(cache_path)

    logger.info(
        "[polymorph_utils] Building polymorph metadata cache "
        "(Pass 1 — fast JSON scan, no Structure instantiation) ..."
    )

    parquet_files = sorted(parquet_dir.glob("alexandria_*.parquet"))
    if not parquet_files:
        raise FileNotFoundError(
            f"No Alexandria parquet files found in {parquet_dir}"
        )
    logger.info("[polymorph_utils] Found %d parquet files.", len(parquet_files))

    chunks: list[pd.DataFrame] = []
    total_processed = 0
    total_kept = 0

    for pf in parquet_files:
        try:
            df = pd.read_parquet(pf, columns=["mat_id", "structure_json"])
        except Exception as exc:
            logger.warning("[polymorph_utils] Skipping %s: %s", pf.name, exc)
            continue

        # Vectorised extraction (still Python-level but avoids row overhead)
        results = df["structure_json"].apply(_extract_meta_fast)

        valid_mask = results.notna()
        valid_results = results[valid_mask]
        mat_ids      = df.loc[valid_mask, "mat_id"]

        if valid_results.empty:
            total_processed += len(df)
            continue

        formulas = valid_results.apply(lambda t: t[0])
        n_sites  = valid_results.apply(lambda t: t[1])

        chunk = pd.DataFrame({
            "mat_id":       mat_ids.values,
            "formula":      formulas.values,
            "parquet_file": pf.name,
            "n_sites":      n_sites.values,
        })
        chunks.append(chunk)
        total_processed += len(df)
        total_kept      += len(chunk)
        logger.info(
            "[polymorph_utils]   %s — kept %d / %d",
            pf.name, len(chunk), len(df),
        )

    if not chunks:
        raise RuntimeError("No valid structures found in any parquet file.")

    cache_df = pd.concat(chunks, ignore_index=True)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_df.to_parquet(cache_path, index=False, compression="zstd")

    logger.info(
        "[polymorph_utils] Cache built: %d / %d structures kept → %s",
        total_kept, total_processed, cache_path,
    )
    return cache_df


# ── Pair sampling helpers ─────────────────────────────────────────────────────

def _pair_index_to_ij(idx: int, n: int) -> tuple[int, int]:
    """
    Convert a linear pair index (0-based, upper-triangular enumeration) to
    the corresponding (i, j) pair with i < j.

    Enumeration order: (0,1),(0,2),...,(0,n-1),(1,2),...,(n-2,n-1).
    """
    i = 0
    remaining = n - 1
    while idx >= remaining:
        idx -= remaining
        i += 1
        remaining = n - i - 1
    return i, i + 1 + idx


# ── Pass 2: random pair sampling ─────────────────────────────────────────────

def sample_polymorph_pairs_random(
    cache_df: pd.DataFrame,
    n_pairs: int,
    min_group_size: int = 2,
    random_state: int = 42,
) -> list[tuple[str, str, str, str, str]]:
    """
    Uniformly sample *n_pairs* polymorph pairs at random from the entire
    Alexandria dataset described by *cache_df*.

    Returns a list of tuples:
        (mat_id_i, mat_id_j, formula, parquet_file_i, parquet_file_j)

    The sampling draws pair indices uniformly from [0, total_pairs) without
    replacement and maps them to (formula, i, j) using cumulative group sizes.
    This never enumerates all pairs explicitly — memory is O(n_groups).
    """
    # Keep only structures with ≥ 2 sites (already filtered during cache build
    # but guard here too)
    cache_df = cache_df[cache_df["n_sites"] >= 2].copy()

    # Groups with ≥ min_group_size members
    group_sizes = cache_df.groupby("formula", sort=False).size()
    valid_formulas = group_sizes[group_sizes >= min_group_size].index
    logger.info(
        "[polymorph_utils] %d polymorph formulas with ≥%d members across %d structures.",
        len(valid_formulas), min_group_size, len(cache_df),
    )

    poly_df = cache_df[cache_df["formula"].isin(valid_formulas)]

    # Build per-group member lists (reset index so iloc works correctly)
    groups_list: list[tuple[str, pd.DataFrame]] = [
        (f, grp.reset_index(drop=True))
        for f, grp in poly_df.groupby("formula", sort=False)
    ]
    pair_counts = [len(grp) * (len(grp) - 1) // 2 for _, grp in groups_list]
    total_pairs = sum(pair_counts)

    logger.info(
        "[polymorph_utils] Total available polymorph pairs: %d (sampling %d).",
        total_pairs, min(n_pairs, total_pairs),
    )

    if total_pairs == 0:
        logger.warning("[polymorph_utils] No polymorph pairs available.")
        return []

    rng = np.random.default_rng(random_state)
    n_sample = min(n_pairs, total_pairs)
    # Draw without replacement; sort for cache-friendly sequential access
    sampled_indices = np.sort(
        rng.choice(total_pairs, size=n_sample, replace=False)
    )

    result: list[tuple[str, str, str, str, str]] = []
    cumsum = 0
    for (formula, members), n_here in zip(groups_list, pair_counts):
        # Which sampled indices fall in this group's range?
        lo = np.searchsorted(sampled_indices, cumsum, side="left")
        hi = np.searchsorted(sampled_indices, cumsum + n_here, side="left")
        for global_idx in sampled_indices[lo:hi]:
            local_idx = int(global_idx - cumsum)
            i, j = _pair_index_to_ij(local_idx, len(members))
            row_i = members.iloc[i]
            row_j = members.iloc[j]
            result.append((
                str(row_i["mat_id"]),
                str(row_j["mat_id"]),
                formula,
                str(row_i["parquet_file"]),
                str(row_j["parquet_file"]),
            ))
        cumsum += n_here

    return result


# ── Pass 3: targeted structure loading ────────────────────────────────────────

def load_structures_from_parquets(
    mat_ids_by_parquet: dict[str, set[str]],
    parquet_dir: Path,
) -> dict[str, object]:
    """
    Load pymatgen Structure objects for the given mat_ids, reading each
    parquet file at most once.

    Parameters
    ----------
    mat_ids_by_parquet : {parquet_filename: {mat_id, ...}}
    parquet_dir        : directory containing the parquet files

    Returns
    -------
    {mat_id: Structure}  — only for mat_ids that could be loaded
    """
    from pymatgen.core import Structure as _Structure

    result: dict[str, object] = {}
    for parquet_name, mat_ids in mat_ids_by_parquet.items():
        pf = parquet_dir / parquet_name
        try:
            df = pd.read_parquet(pf, columns=["mat_id", "structure_json"])
            sub = df[df["mat_id"].isin(mat_ids)]
            for _, row in sub.iterrows():
                try:
                    s = _Structure.from_dict(json.loads(row["structure_json"]))
                    if len(s) >= 2:
                        result[str(row["mat_id"])] = s
                except Exception:
                    continue
        except Exception as exc:
            logger.warning(
                "[polymorph_utils] Could not read %s: %s", parquet_name, exc
            )
    return result


# ── Random (non-polymorph) pair sampler ──────────────────────────────────────

def sample_random_structure_pairs(
    cache_df: pd.DataFrame,
    n_pairs: int,
    random_state: int = 42,
) -> list[tuple[str, str, str, str]]:
    """
    Sample *n_pairs* truly-random structure pairs with **no formula restriction**.

    Draws 2 × n_pairs mat_ids uniformly at random from the full cache (without
    replacement), then zips them into pairs.  This gives each element of every
    pair an equal probability of being any structure in Alexandria.

    Returns a list of tuples:
        (mat_id_i, mat_id_j, parquet_file_i, parquet_file_j)
    """
    valid = cache_df[cache_df["n_sites"] >= 2].reset_index(drop=True)
    n_avail = len(valid)
    if n_avail < 2:
        logger.warning("[polymorph_utils] Not enough structures for random pairs.")
        return []

    n_draw = min(2 * n_pairs, n_avail)
    if n_draw < 2 * n_pairs:
        logger.warning(
            "[polymorph_utils] Only %d structures available; producing %d pairs.",
            n_avail, n_draw // 2,
        )

    rng = np.random.default_rng(random_state)
    indices = rng.choice(n_avail, size=n_draw, replace=False)
    half = n_draw // 2
    idx_i = indices[:half]
    idx_j = indices[half:]

    result: list[tuple[str, str, str, str]] = []
    for ii, jj in zip(idx_i, idx_j):
        row_i = valid.iloc[ii]
        row_j = valid.iloc[jj]
        result.append((
            str(row_i["mat_id"]),
            str(row_j["mat_id"]),
            str(row_i["parquet_file"]),
            str(row_j["parquet_file"]),
        ))
    logger.info(
        "[polymorph_utils] Sampled %d random (non-polymorph) structure pairs.",
        len(result),
    )
    return result


# ── Unified replacement for collect_polymorph_data ────────────────────────────

def collect_polymorph_data_random(
    parquet_dir: Path,
    atomic_dir: Path,
    norm_params: dict | None,
    n_pairs: int,
    cache_path: Path,
    load_node_emb_fn=None,
    min_group_size: int = 2,
    random_state: int = 42,
    force_rebuild_cache: bool = False,
    log_prefix: str = "",
) -> tuple[list, list, list]:
    """
    Truly-random polymorph pair collector.  Drop-in replacement for the
    per-phase collect_polymorph_data() functions.

    Returns
    -------
    selected  : list of (formula, mat_id, Structure)
    pairs     : list of (i, j, formula) — indices into selected
    node_mats : list of np.ndarray | None, same length as selected
                (populated only when load_node_emb_fn is provided)
    """
    # ── Pass 1 ────────────────────────────────────────────────────────────────
    cache_df = build_polymorph_cache(
        parquet_dir, cache_path, force_rebuild=force_rebuild_cache,
    )

    # ── Pass 2 ────────────────────────────────────────────────────────────────
    pairs_meta = sample_polymorph_pairs_random(
        cache_df, n_pairs, min_group_size=min_group_size,
        random_state=random_state,
    )
    logger.info(
        "%sSampled %d polymorph pairs randomly from Alexandria.",
        log_prefix, len(pairs_meta),
    )

    if not pairs_meta:
        return [], [], []

    # Collect unique mat_ids grouped by parquet file for efficient loading
    mat_ids_by_parquet: dict[str, set[str]] = defaultdict(set)
    mat_id_to_formula:  dict[str, str]      = {}
    for mid_i, mid_j, formula, pq_i, pq_j in pairs_meta:
        mat_ids_by_parquet[pq_i].add(mid_i)
        mat_ids_by_parquet[pq_j].add(mid_j)
        mat_id_to_formula[mid_i] = formula
        mat_id_to_formula[mid_j] = formula

    # ── Pass 3 ────────────────────────────────────────────────────────────────
    logger.info(
        "%sLoading %d structures from %d parquet files ...",
        log_prefix,
        sum(len(v) for v in mat_ids_by_parquet.values()),
        len(mat_ids_by_parquet),
    )
    structures = load_structures_from_parquets(mat_ids_by_parquet, parquet_dir)

    # Build selected (deduplicated, sorted for reproducibility)
    selected: list[tuple[str, str, object]] = []
    mat_id_to_idx: dict[str, int] = {}
    for mid in sorted(mat_id_to_formula):
        if mid in structures:
            mat_id_to_idx[mid] = len(selected)
            selected.append((mat_id_to_formula[mid], mid, structures[mid]))

    # Build pairs as (i, j, formula) index tuples
    pairs: list[tuple[int, int, str]] = []
    seen_pairs: set[tuple[str, str]] = set()
    for mid_i, mid_j, formula, _, _ in pairs_meta:
        if mid_i not in mat_id_to_idx or mid_j not in mat_id_to_idx:
            continue
        key = (min(mid_i, mid_j), max(mid_i, mid_j))
        if key in seen_pairs:
            continue
        seen_pairs.add(key)
        pairs.append((mat_id_to_idx[mid_i], mat_id_to_idx[mid_j], formula))

    # ── Node embeddings ───────────────────────────────────────────────────────
    mat_ids = [mid for _, mid, _ in selected]
    if load_node_emb_fn is not None:
        node_dict = load_node_emb_fn(mat_ids, atomic_dir, norm_params)
        node_mats: list = [node_dict.get(mid) for mid in mat_ids]
    else:
        node_mats = [None] * len(selected)

    n_formulas = len(set(f for _, _, f in pairs))
    logger.info(
        "%s%d structures, %d pairs across %d formulas.",
        log_prefix, len(selected), len(pairs), n_formulas,
    )
    return selected, pairs, node_mats
