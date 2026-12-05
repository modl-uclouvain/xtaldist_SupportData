"""
Stratified subsampling + KS validation for the E6 locked 10K benchmark arena.

Paper protocol (Sec 4.2, Task 1/2):
  - For each target property, compute the histogram of the property
    distribution across the full dataset and guarantee a minimum number of
    representatives per occupied bin, so rare extreme values are never
    entirely dropped; fill the remaining sample budget via plain uniform
    random sampling so the subset's overall shape still matches the full
    dataset (see ``stratified_sample`` docstring for why *fully*
    inverse-density weighting is incompatible with the KS check below).
  - Validate the subset with a two-sample Kolmogorov-Smirnov test against the
    full distribution.
  - Lock the resulting subset; every descriptor/baseline is evaluated on the
    exact same locked set.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

logger = logging.getLogger(__name__)


def stratified_sample(
    df: pd.DataFrame,
    properties: list[str],
    n: int = 10000,
    n_bins: int = 20,
    seed: int = 42,
    min_per_bin: int = 3,
    full_inclusion_threshold: int | None = None,
) -> np.ndarray:
    """
    Build a subsample that (a) matches the full dataset's overall
    distribution on every property (so it passes a two-sample KS test) while
    (b) still guaranteeing that rare/extreme values are never entirely
    dropped, and (c) maximizes statistical power for low-support properties.

    NOTE on design: a *fully* inverse-density-weighted draw (weight ~ 1/bin
    count, as in an earlier version of this function) deliberately flattens
    every property's histogram towards uniform. That is fundamentally at
    odds with a KS test against the (non-uniform) full distribution -- it
    will fail KS for almost every property by construction, not because of
    an implementation bug in the KS check itself. Instead we use a
    three-stage design:
      1. **Full inclusion for scarce properties**: any property whose total
         valid-row count in the full dataset is <= ``full_inclusion_threshold``
         (default: ``n``) has ALL of its valid rows included unconditionally.
         Since this arena is shared across every property/embedding/fusion
         config (one distance matrix reused everywhere), including every row
         a low-support property has costs only a small slice of the ``n``
         budget but maximizes that property's evaluated sample size, instead
         of leaving it to a ~n/len(df) random draw rate.
      2. **Bin coverage for the remaining (high-support) properties**: for
         every property not already fully included, for every occupied
         histogram bin, reserve ``min_per_bin`` rows from that bin (this is
         the only place rarity is "protected" for those properties -- it
         costs at most ``len(properties) * n_bins * min_per_bin`` rows, a
         small fraction of ``n``).
      3. **Fill the remaining budget** via *plain uniform random sampling*
         over all not-yet-selected rows, so the bulk of the subsample
         reproduces the full dataset's distribution almost exactly (as with
         any random sample of that size) and comfortably passes KS
         validation.

    Returns:
        Sorted array of integer row-positions (iloc) into ``df`` selected
        for the subsample. Length == min(n, len(df)).
    """
    rng = np.random.default_rng(seed)
    n_total = len(df)
    n = min(n, n_total)
    if full_inclusion_threshold is None:
        full_inclusion_threshold = n

    guaranteed: set[int] = set()

    # Stage 1: full inclusion of scarce properties.
    fully_included_props = []
    for prop in properties:
        if prop not in df.columns:
            continue
        values = pd.to_numeric(df[prop], errors="coerce").to_numpy(dtype=np.float64)
        valid_idx = np.where(~np.isnan(values))[0]
        if 0 < len(valid_idx) <= full_inclusion_threshold:
            guaranteed.update(int(c) for c in valid_idx)
            fully_included_props.append((prop, len(valid_idx)))
    if fully_included_props:
        logger.info(f"Full inclusion (n_full <= {full_inclusion_threshold}) applied to "
                    f"{len(fully_included_props)} properties: "
                    f"{[f'{p}({c})' for p, c in fully_included_props]}")

    # Stage 2: bin coverage guarantee for the remaining (high-support) properties.
    fully_included_names = {p for p, _ in fully_included_props}
    for prop in properties:
        if prop not in df.columns or prop in fully_included_names:
            continue
        values = pd.to_numeric(df[prop], errors="coerce").to_numpy(dtype=np.float64)
        valid_idx = np.where(~np.isnan(values))[0]
        if len(valid_idx) == 0:
            continue
        v = values[valid_idx]
        counts, edges = np.histogram(v, bins=n_bins)
        bin_idx = np.clip(np.digitize(v, edges[1:-1]), 0, n_bins - 1)
        for b in range(n_bins):
            members = valid_idx[bin_idx == b]
            if len(members) == 0:
                continue
            take = min(min_per_bin, len(members))
            chosen = rng.choice(members, size=take, replace=False)
            guaranteed.update(int(c) for c in chosen)

    guaranteed_arr = np.array(sorted(guaranteed), dtype=np.int64)
    n_guaranteed = len(guaranteed_arr)
    logger.info(f"Total reserved rows (full-inclusion + bin-coverage): {n_guaranteed}; "
                f"{max(n - n_guaranteed, 0)} remaining slots filled by uniform random sampling")

    if n_guaranteed >= n:
        logger.warning(f"Reserved rows ({n_guaranteed}) already meet/exceed the budget (n={n}); "
                        f"subsampling down to n from the reserved set (this may partially undo "
                        f"full-inclusion guarantees -- consider raising n).")
        idx = rng.choice(guaranteed_arr, size=n, replace=False)
        return np.sort(idx)

    remaining_pool = np.setdiff1d(np.arange(n_total), guaranteed_arr, assume_unique=True)
    fill = rng.choice(remaining_pool, size=n - n_guaranteed, replace=False)
    idx = np.concatenate([guaranteed_arr, fill])
    return np.sort(idx)


def ks_validate(
    df_full: pd.DataFrame,
    df_subset: pd.DataFrame,
    properties: list[str],
) -> pd.DataFrame:
    """
    Two-sample KS test per property between the full dataset and the
    stratified subset. Returns a DataFrame with columns
    [property, ks_statistic, p_value, n_full, n_subset].
    """
    rows = []
    for prop in properties:
        if prop not in df_full.columns:
            continue
        full_vals = pd.to_numeric(df_full[prop], errors="coerce").dropna().to_numpy()
        sub_vals = pd.to_numeric(df_subset[prop], errors="coerce").dropna().to_numpy()
        if len(full_vals) < 2 or len(sub_vals) < 2:
            rows.append({
                "property": prop, "ks_statistic": np.nan, "p_value": np.nan,
                "n_full": len(full_vals), "n_subset": len(sub_vals),
            })
            continue
        result = ks_2samp(full_vals, sub_vals)
        rows.append({
            "property": prop,
            "ks_statistic": float(result.statistic),
            "p_value": float(result.pvalue),
            "n_full": len(full_vals),
            "n_subset": len(sub_vals),
        })
    return pd.DataFrame(rows)


def build_and_lock_subsample(
    df: pd.DataFrame,
    properties: list[str],
    output_dir: Path,
    n: int = 10000,
    n_bins: int = 20,
    seed: int = 42,
    min_per_bin: int = 3,
    full_inclusion_threshold: int | None = None,
    jid_col: str = "jid",
) -> pd.DataFrame:
    """
    Run stratified sampling, validate with KS tests, and persist the locked
    subset's jid list + KS report to ``output_dir``. Returns the subset
    DataFrame (rows in original order, not resampled order).

    If a lock file already exists, it is loaded and reused instead of
    resampling, so repeated pipeline runs always evaluate the identical set.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    lock_path = output_dir / "locked_subset_jids.json"

    if lock_path.exists():
        logger.info(f"Locked subset already exists at {lock_path}; reusing it (no resampling).")
        with open(lock_path) as f:
            locked = json.load(f)
        locked_jids = set(locked["jids"])
        subset = df[df[jid_col].isin(locked_jids)].reset_index(drop=True)
        return subset

    idx = stratified_sample(
        df, properties, n=n, n_bins=n_bins, seed=seed, min_per_bin=min_per_bin,
        full_inclusion_threshold=full_inclusion_threshold,
    )
    subset = df.iloc[idx].reset_index(drop=True)

    ks_report = ks_validate(df, subset, properties)
    ks_report.to_csv(output_dir / "ks_validation.csv", index=False)
    logger.info(f"KS validation written to {output_dir / 'ks_validation.csv'}")
    n_failed = (ks_report["p_value"] < 0.05).sum()
    if n_failed > 0:
        logger.warning(
            f"{n_failed}/{len(ks_report)} properties show significant "
            f"distributional shift (KS p<0.05) between full set and subsample. "
            f"Review ks_validation.csv before treating the subset as locked."
        )

    with open(lock_path, "w") as f:
        json.dump({
            "n": int(n),
            "n_bins": int(n_bins),
            "seed": int(seed),
            "min_per_bin": int(min_per_bin),
            "full_inclusion_threshold": int(full_inclusion_threshold) if full_inclusion_threshold is not None else int(n),
            "jids": subset[jid_col].tolist(),
        }, f, indent=2)
    logger.info(f"Locked subset ({len(subset)} structures) written to {lock_path}")

    return subset
