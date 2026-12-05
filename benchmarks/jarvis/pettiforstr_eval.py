#!/usr/bin/env python3
"""PettiforSTR property-locality benchmark on JARVIS locked 10k.

PettiforSTR (Cerqueira et al. 2026, doi:10.1038/s41524-025-01916-8) combines:
  - Structure part : SiteStatsFingerprint(CrystalNNFingerprint.from_preset("ops"))
                     → 122-d vector, L2-normalised to unit sphere.
  - Composition part: kernel mean embedding in Pettifor chemical space.
                     Gram matrix G_ij = exp(-|p_i - p_j|^2 / (2*sigma^2));
                     Cholesky L satisfies L L^T = G; element embedding = row of L;
                     composition = weighted sum of element embeddings, normalised.

Distance = Euclidean on the concatenated [struct_norm, comp_sphere] vector.

Requires ML39 conda env (matminer 0.9.3 + pymatgen, numpy, scipy, pandas).
xtaldist source is added to sys.path for knn_regression_error.

Modes
-----
  validate  Retrieval validation against collaborator top-20 results (quick).
  nmae      Full kNN nMAE on locked 10k (8-12 h with 32 CPUs).

Usage (ML39)
------------
  python pettiforstr_eval.py --mode validate [--sigma 5.0] [--n-jobs 32]
  python pettiforstr_eval.py --mode nmae    [--sigma 5.0] [--n-jobs 32]
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import sys
from pathlib import Path

# matplotlib backend must be set before any matminer import that imports pyplot
import matplotlib
matplotlib.use("Agg")

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

_HERE = Path(__file__).resolve().parent
_XTALDIST_ROOT = _HERE.parent.parent
sys.path.insert(0, str(_XTALDIST_ROOT / "src"))

from xtaldist.evaluation.local_metrics import (
    knn_regression_error,
    morans_i,
    neighborhood_variance,
    hubness_skewness,
    global_monotonicity,
    cluster_purity,
    _spg_to_crystal_system,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

JARVIS_PROPERTIES = [
    "p-powerfact", "formation_energy_peratom", "optb88vdw_bandgap",
    "optb88vdw_total_energy", "ehull", "mbj_bandgap", "bulk_modulus_kv",
    "shear_modulus_gv", "magmom_oszicar", "slme", "spillage",
    "kpoint_length_unit", "encut", "epsx", "epsy", "epsz", "mepsx",
    "mepsy", "mepsz", "dfpt_piezo_max_dielectric", "dfpt_piezo_max_dij",
    "dfpt_piezo_max_eij", "exfoliation_energy", "max_efg", "avg_elec_mass",
    "avg_hole_mass", "n-Seebeck", "n-powerfact", "p-Seebeck",
]
K_VALUES = [2, 3, 5, 8, 10, 20, 30]
DEFAULT_K = 10

LOCKED_CSV = _HERE / "elmd_baseline" / "locked_10k_properties.csv"
FULL_JARVIS_CSV = (_XTALDIST_ROOT.parent / "xtaldist_experiments" /
                   "jarvis_evaluation" / "data" / "jarvis_dft_3d_with_structures.csv")
RETRIEVAL_CSV = (_XTALDIST_ROOT / "collaborator" / "retrieval_experiment" /
                 "top20_PettiforSTR.csv")
PETTI_JSON = _XTALDIST_ROOT.parent / "external" / "cftd" / "CFTD" / "files" / "mod_petti.json"
RESULTS_DIR = _HERE / "results"


# ---------------------------------------------------------------------------
# Pettifor composition embedding
# ---------------------------------------------------------------------------

def _load_petti_dict() -> dict[str, float]:
    with open(PETTI_JSON) as fh:
        return {k: float(v) for k, v in json.load(fh).items()}


def build_pettifor_embedding(elements: list[str], petti_dict: dict[str, float],
                              sigma: float) -> tuple[np.ndarray, dict[str, int]]:
    """Build Cholesky factor L of the Pettifor Gram matrix.

    Returns L (n_elem × n_elem lower triangular) and element→index mapping.
    Row i of L is the raw embedding for element i; the composition vector is
    the L2-normalised weighted sum of these rows.
    """
    n = len(elements)
    element_idx = {el: i for i, el in enumerate(elements)}
    p = np.array([petti_dict.get(el, 50.0) for el in elements])
    G = np.exp(-np.subtract.outer(p, p) ** 2 / (2.0 * sigma ** 2))
    G += 1e-8 * np.eye(n)
    try:
        L = np.linalg.cholesky(G)
    except np.linalg.LinAlgError:
        eigvals, eigvecs = np.linalg.eigh(G)
        eigvals = np.maximum(eigvals, 0.0)
        L = eigvecs * np.sqrt(eigvals)[None, :]
    return L, element_idx


def comp_vector(structure, element_idx: dict[str, int], L: np.ndarray) -> np.ndarray:
    """Unit-sphere composition point in Pettifor kernel space."""
    comp = structure.composition.fractional_composition
    n_elem = L.shape[0]
    v = np.zeros(n_elem)
    for el, frac in comp.items():
        el_str = str(el)
        if el_str in element_idx:
            v += float(frac) * L[element_idx[el_str], :]
    norm = np.linalg.norm(v)
    return v / norm if norm > 1e-12 else v


# ---------------------------------------------------------------------------
# Structure featurization
# ---------------------------------------------------------------------------

def _featurize_structures(structures, n_jobs: int) -> np.ndarray:
    """Return 122-d L2-normalised SiteStatsFingerprint for each structure.

    Failures yield an all-NaN row.
    """
    # Import here so the main script doesn't fail if matminer is absent.
    from matminer.featurizers.structure import SiteStatsFingerprint
    from matminer.featurizers.site import CrystalNNFingerprint

    ssf = SiteStatsFingerprint(CrystalNNFingerprint.from_preset("ops"))
    ssf.set_n_jobs(n_jobs)
    n_feat = len(ssf.feature_labels())
    log.info("SiteStatsFingerprint: %d features, n_jobs=%d", n_feat, n_jobs)

    raw = ssf.featurize_many(structures, ignore_errors=True, pbar=True)

    out = np.full((len(structures), n_feat), np.nan, dtype=np.float32)
    for i, row in enumerate(raw):
        if row is None:
            continue
        v = np.array(row, dtype=float)
        v = np.nan_to_num(v)
        norm = np.linalg.norm(v)
        if norm > 1e-12:
            v /= norm
        out[i] = v.astype(np.float32)
    return out


# ---------------------------------------------------------------------------
# Combined feature matrix
# ---------------------------------------------------------------------------

def pettiforstr_features(structures, petti_dict: dict, sigma: float,
                          n_jobs: int) -> np.ndarray:
    """Compute PettiforSTR feature vectors for all structures.

    Returns array of shape (n, 122 + n_elements). Rows with failed
    structure featurization contain NaN.
    """
    # Determine unique elements across all structures
    elements_set: set[str] = set()
    for s in structures:
        elements_set.update(str(el) for el in s.composition.elements)
    elements = sorted(elements_set, key=lambda el: petti_dict.get(el, 50.0))
    log.info("Unique elements: %d (sigma=%.1f)", len(elements), sigma)

    L, element_idx = build_pettifor_embedding(elements, petti_dict, sigma)

    struct_feats = _featurize_structures(structures, n_jobs=n_jobs)
    n_struct = struct_feats.shape[1]
    n_comp = len(elements)
    out = np.full((len(structures), n_struct + n_comp), np.nan, dtype=np.float32)
    out[:, :n_struct] = struct_feats

    for i, s in enumerate(structures):
        cv = comp_vector(s, element_idx, L).astype(np.float32)
        out[i, n_struct:] = cv

    return out


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def _load_locked_10k() -> tuple[pd.DataFrame, list]:
    from pymatgen.core import Structure
    log.info("Loading locked 10k JARVIS from %s", LOCKED_CSV)
    df = pd.read_csv(LOCKED_CSV, low_memory=False)
    structures, valid = [], []
    for idx, row in df.iterrows():
        try:
            s = Structure.from_dict(json.loads(str(row["structure"])))
            structures.append(s)
            valid.append(idx)
        except Exception as exc:
            log.warning("  jid %s parse error: %s", row.get("jid", idx), exc)
    df = df.iloc[valid].reset_index(drop=True)
    log.info("  %d valid structures", len(structures))
    return df, structures


def _load_jids_from_full_jarvis(jids: set[str]) -> tuple[dict[str, object], dict[str, str]]:
    """Load structures for specific JIDs from the full JARVIS CSV.

    Returns dicts: jid→Structure and jid→formula.
    """
    from pymatgen.core import Structure
    log.info("Scanning full JARVIS CSV for %d JIDs ...", len(jids))
    structures: dict[str, object] = {}
    formulas: dict[str, str] = {}
    for chunk in pd.read_csv(FULL_JARVIS_CSV, low_memory=False, chunksize=5000):
        sub = chunk[chunk["jid"].isin(jids)]
        for _, row in sub.iterrows():
            jid = str(row["jid"])
            if jid in structures:
                continue
            try:
                s = Structure.from_dict(json.loads(str(row["structure"])))
                structures[jid] = s
                formulas[jid] = str(row.get("formula", ""))
            except Exception:
                pass
        if len(structures) == len(jids):
            break
    log.info("  loaded %d/%d structures", len(structures), len(jids))
    return structures, formulas


# ---------------------------------------------------------------------------
# Validation mode
# ---------------------------------------------------------------------------

def run_validate(sigma: float, n_jobs: int) -> None:
    """Compare top-20 retrieval to collaborator results.

    Loads the unique JIDs from the retrieval CSV, computes PettiforSTR for
    all of them, retrieves the top-20 for each query, and reports the
    fraction of queries with >= 18/20 overlap.
    """
    ret_df = pd.read_csv(RETRIEVAL_CSV)
    queries = list(ret_df["query"].unique())
    all_jids = set(queries) | set(ret_df["jid"].unique())
    log.info("Validation: %d queries, %d unique JIDs total", len(queries), len(all_jids))

    struct_dict, formula_dict = _load_jids_from_full_jarvis(all_jids)
    loaded_jids = [j for j in sorted(all_jids) if j in struct_dict]
    structures = [struct_dict[j] for j in loaded_jids]
    jid_arr = np.array(loaded_jids)

    petti_dict = _load_petti_dict()
    feats = pettiforstr_features(structures, petti_dict, sigma, n_jobs)

    ok_mask = np.isfinite(feats).all(1)
    feats_ok = feats[ok_mask].astype(np.float32)
    jids_ok = jid_arr[ok_mask]
    log.info("Valid featurizations: %d/%d", ok_mask.sum(), len(feats))

    # For each query, find top-20 by Euclidean distance
    matches_at_20 = []
    for q in queries:
        if q not in set(jids_ok):
            log.warning("  query %s has no features, skip", q)
            continue

        # Reference top-20 (excluding self if present)
        ref = set(ret_df[ret_df["query"] == q]["jid"].values)

        q_idx = np.where(jids_ok == q)[0][0]
        q_feat = feats_ok[q_idx : q_idx + 1]
        dists = cdist(q_feat, feats_ok, metric="euclidean")[0]
        dists[q_idx] = np.inf  # exclude self
        top20_idx = np.argsort(dists)[:20]
        pred = set(jids_ok[top20_idx])

        overlap = len(pred & ref)
        matches_at_20.append(overlap)

    matches_at_20 = np.array(matches_at_20)
    frac_18 = float((matches_at_20 >= 18).mean())
    frac_15 = float((matches_at_20 >= 15).mean())
    log.info("Validation results (sigma=%.1f):", sigma)
    log.info("  mean overlap@20 : %.2f / 20", matches_at_20.mean())
    log.info("  frac >= 18/20   : %.1f%%", 100 * frac_18)
    log.info("  frac >= 15/20   : %.1f%%", 100 * frac_15)

    out_csv = RESULTS_DIR / "metrics" / "pettiforstr_validation.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    summary = pd.DataFrame([{
        "sigma": sigma,
        "n_queries": len(matches_at_20),
        "mean_overlap": float(matches_at_20.mean()),
        "frac_ge18": frac_18,
        "frac_ge15": frac_15,
    }])
    summary.to_csv(out_csv, index=False)
    log.info("Saved validation summary to %s", out_csv)


# ---------------------------------------------------------------------------
# nMAE mode
# ---------------------------------------------------------------------------

def run_nmae(sigma: float, n_jobs: int) -> None:
    """kNN nMAE on the locked 10k subset."""
    df, structures = _load_locked_10k()
    petti_dict = _load_petti_dict()

    feats = pettiforstr_features(structures, petti_dict, sigma, n_jobs)

    ok = np.isfinite(feats).all(1)
    feats_ok = feats[ok].astype(np.float32)
    df_ok = df.iloc[ok].reset_index(drop=True)
    log.info("Building %d × %d distance matrix ...", len(feats_ok), len(feats_ok))

    dm = cdist(feats_ok, feats_ok, metric="euclidean").astype(np.float32)
    np.fill_diagonal(dm, 0.0)

    # Save distance matrix
    dm_dir = RESULTS_DIR / "distance_matrices"
    dm_dir.mkdir(parents=True, exist_ok=True)
    dm_path = dm_dir / f"pettiforstr_sigma{sigma:.1f}.npy"
    np.save(dm_path, dm)
    log.info("Saved DM to %s", dm_path)

    metric_name = f"pettiforstr_sigma{sigma:.1f}"
    out_csv = RESULTS_DIR / "metrics" / "summary_metrics_pettiforstr.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    hubness = hubness_skewness(dm, k=DEFAULT_K)

    spg_col = df_ok.get("spg_number", None)
    purity = np.nan
    if spg_col is not None:
        systems = np.array([_spg_to_crystal_system(s) if not pd.isna(s) else np.nan
                            for s in spg_col.values])
        sys_map = {"triclinic": 0, "monoclinic": 1, "orthorhombic": 2,
                   "tetragonal": 3, "trigonal": 4, "hexagonal": 5, "cubic": 6}
        sys_ids = np.array([sys_map.get(s, np.nan) for s in systems])
        cmask = ~np.isnan(sys_ids)
        if cmask.sum() >= DEFAULT_K + 2:
            purity = cluster_purity(dm[np.ix_(cmask, cmask)], sys_ids[cmask], k=DEFAULT_K)

    completed = set()
    if out_csv.exists():
        try:
            existing = pd.read_csv(out_csv)
            completed = set(f"{r['metric']}_{r['property']}"
                            for _, r in existing.iterrows())
        except Exception:
            pass

    for prop in JARVIS_PROPERTIES:
        if prop not in df_ok.columns:
            continue
        key = f"{metric_name}_{prop}"
        if key in completed:
            continue

        raw = pd.to_numeric(df_ok[prop], errors="coerce").values.astype(float)
        pmask = ~np.isnan(raw)
        if pmask.sum() < max(K_VALUES) + 2:
            continue

        pidx = np.where(pmask)[0]
        dm_prop = dm[np.ix_(pidx, pidx)]
        pvals = raw[pmask]

        rec = {
            "property": prop,
            "metric": metric_name,
            "n_samples": int(pmask.sum()),
            "hubness_skewness": hubness,
            "cluster_purity": purity,
        }
        for k in K_VALUES:
            if pmask.sum() < k + 2:
                rec[f"mae_k{k}"] = np.nan
                rec[f"rmse_k{k}"] = np.nan
                rec[f"neigh_var_k{k}"] = np.nan
            else:
                mae, rmse = knn_regression_error(dm_prop, pvals, k=k)
                nv = neighborhood_variance(dm_prop, pvals, k=k)
                rec[f"mae_k{k}"] = mae
                rec[f"rmse_k{k}"] = rmse
                rec[f"neigh_var_k{k}"] = nv

        mi, mp = morans_i(dm_prop, pvals)
        rho, rp = global_monotonicity(dm_prop, pvals)
        rec.update({"morans_i": mi, "morans_p": mp,
                    "spearman_rho": rho, "spearman_p": rp})

        single = pd.DataFrame([rec])
        if not out_csv.exists():
            single.to_csv(out_csv, index=False)
        else:
            single.to_csv(out_csv, mode="a", header=False, index=False)
        completed.add(key)
        del dm_prop
        gc.collect()

    log.info("nMAE done: %s", out_csv)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", choices=["validate", "nmae"], required=True)
    p.add_argument("--sigma", type=float, default=5.0,
                   help="Pettifor kernel bandwidth (default: 5.0)")
    p.add_argument("--n-jobs", type=int, default=1,
                   help="Parallel jobs for SiteStatsFingerprint")
    args = p.parse_args()

    if args.mode == "validate":
        run_validate(sigma=args.sigma, n_jobs=args.n_jobs)
    else:
        run_nmae(sigma=args.sigma, n_jobs=args.n_jobs)


if __name__ == "__main__":
    main()
