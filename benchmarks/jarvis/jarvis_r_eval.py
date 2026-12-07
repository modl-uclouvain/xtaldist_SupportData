#!/usr/bin/env python3
"""D3: JARVIS property-locality benchmark for R, R_ext, and PDD-EMD.

Computes the full AAMD R descriptor and R_ext on the locked 10k
JARVIS-DFT subset, writing summary_metrics CSV files in the same format
as jarvis_evaluation.py.

Modes
-----
r_full   : 5-block R (k=50, lc scale, λ sweep over {0,0.25,0.5,0.75,1}),
           hull embeddings.  Reports R_eucl (z-scored) distance.
r_ext    : 157-d R_ext (structure_to_rext, k=40, PCA-15 chem, NMF-30 compo,
           5σ Pettifor Gaussian, lc scale).  Reports Euclidean distance.
pdd_emd  : PDD-EMD (requires the amd package).  Reports amd.EMD distance.

Usage (xtaldist_env)
---------------------
  python jarvis_r_eval.py --mode r_full  --n-jobs 32
  python jarvis_r_eval.py --mode r_ext   --n-jobs 32
  python jarvis_r_eval.py --mode pdd_emd --n-jobs 32 --pdd-k 100
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from pymatgen.core import Structure
from scipy.spatial.distance import cdist

_HERE = Path(__file__).resolve().parent
_XTALDIST_ROOT = _HERE.parent.parent
_ND_DIR = _XTALDIST_ROOT / "benchmarks" / "novelty_distance"
sys.path.insert(0, str(_XTALDIST_ROOT / "src"))
sys.path.insert(0, str(_ND_DIR))

from xtaldist.evaluation.local_metrics import (
    knn_regression_error,
    morans_i,
    neighborhood_variance,
    hubness_skewness,
    global_monotonicity,
    cluster_purity,
    _spg_to_crystal_system,
)
from ndutils.rfeatures import (
    load_static_embeddings,
    r_feature_matrix,
    reucl_z,
    N_GAUSS,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

# 29-property JARVIS benchmark set (matches jarvis_evaluation.py)
JARVIS_PROPERTIES = [
    "p-powerfact", "formation_energy_peratom", "optb88vdw_bandgap",
    "optb88vdw_total_energy", "ehull", "mbj_bandgap", "bulk_modulus_kv",
    "shear_modulus_gv", "magmom_oszicar", "slme", "spillage",
    "kpoint_length_unit", "encut", "epsx", "epsy", "epsz", "mepsx",
    "mepsy", "mepsz", "dfpt_piezo_max_dielectric", "dfpt_piezo_max_dij",
    "dfpt_piezo_max_eij", "exfoliation_energy", "max_efg", "avg_elec_mass",
    "avg_hole_mass", "n-Seebeck", "n-powerfact", "p-Seebeck",
]

# k sweep matches jarvis_evaluation.py
K_VALUES = [2, 3, 5, 8, 10, 20, 30]
DEFAULT_K = 10

from xtaldist.embeddings import DATA_DIR as _XTALDIST_DATA_DIR  # noqa: E402  (package element tables)
EMB_H5 = _XTALDIST_DATA_DIR / "global_mean_embeddings.h5"
LOCKED_CSV = _HERE / "elmd_baseline" / "locked_10k_properties.csv"
RESULTS_DIR = _HERE / "results"


def _load_locked_10k() -> tuple[pd.DataFrame, list[Structure]]:
    log.info("Loading locked 10k JARVIS subset from %s", LOCKED_CSV)
    df = pd.read_csv(LOCKED_CSV, low_memory=False)
    log.info("  %d rows", len(df))

    structures: list[Structure] = []
    valid: list[int] = []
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


def _euclidean_dm(feats: np.ndarray) -> np.ndarray:
    """Euclidean distance matrix; NaN rows propagate as NaN columns."""
    ok = np.isfinite(feats).all(1)
    dm = np.full((len(feats), len(feats)), np.nan, dtype=np.float32)
    idx = np.where(ok)[0]
    if len(idx) > 1:
        sub = cdist(feats[idx], feats[idx], metric="euclidean").astype(np.float32)
        dm[np.ix_(idx, idx)] = sub
    return dm


def _save_dm(dm: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as f:
        f.create_dataset("distance_matrix", data=dm, compression="gzip",
                         compression_opts=4)
        f.attrs["completed"] = True
    log.info("  saved %s (%.1f MB)", path.name, path.stat().st_size / 1e6)


def _evaluate_one(metric_name: str, dm_path: Path, df: pd.DataFrame,
                  out_csv: Path) -> None:
    """Load a distance matrix and run the knn metrics for all 29 properties."""
    log.info("Evaluating %s ...", metric_name)

    with h5py.File(dm_path, "r") as f:
        dm_full = f["distance_matrix"][:]

    n = dm_full.shape[0]
    # Rows with any failed-featurization neighbour have isolated NaN entries.
    # Require ≥95 % of distances to be finite rather than all(), so valid
    # structures are not discarded because a few structures failed featurization.
    valid_struct = np.isfinite(dm_full).mean(1) > 0.95
    idx_valid = np.where(valid_struct)[0]
    dm_clean = dm_full[np.ix_(idx_valid, idx_valid)].astype(np.float32)
    del dm_full
    gc.collect()

    hubness = hubness_skewness(dm_clean, k=DEFAULT_K)

    spg_col = df["spg_number"] if "spg_number" in df.columns else None
    purity = np.nan
    if spg_col is not None:
        systems = np.array([_spg_to_crystal_system(s) if not pd.isna(s) else np.nan
                            for s in spg_col.values])
        sys_map = {"triclinic": 0, "monoclinic": 1, "orthorhombic": 2,
                   "tetragonal": 3, "trigonal": 4, "hexagonal": 5, "cubic": 6}
        sys_ids = np.array([sys_map.get(s, np.nan) for s in systems])
        sys_ids_clean = sys_ids[valid_struct]
        cmask = ~np.isnan(sys_ids_clean)
        if cmask.sum() >= DEFAULT_K + 2:
            purity = cluster_purity(
                dm_clean[np.ix_(cmask, cmask)], sys_ids_clean[cmask], k=DEFAULT_K)

    rows: list[dict] = []
    completed = set()
    if out_csv.exists():
        try:
            existing = pd.read_csv(out_csv)
            completed = set(f"{r['metric']}_{r['property']}"
                            for _, r in existing.iterrows())
            log.info("  %d existing rows in %s", len(completed), out_csv.name)
        except Exception:
            pass

    for prop in JARVIS_PROPERTIES:
        if prop not in df.columns:
            continue
        key = f"{metric_name}_{prop}"
        if key in completed:
            continue

        raw = pd.to_numeric(df[prop], errors="coerce").values.astype(float)
        raw_clean = raw[valid_struct]
        pmask = ~np.isnan(raw_clean)
        if pmask.sum() < max(K_VALUES) + 2:
            continue

        pidx = np.where(pmask)[0]
        dm_prop = dm_clean[np.ix_(pidx, pidx)]
        pvals = raw_clean[pmask]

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
        rows.append(rec)
        del dm_prop
        gc.collect()

        single = pd.DataFrame([rec])
        if not out_csv.exists():
            single.to_csv(out_csv, index=False)
        else:
            single.to_csv(out_csv, mode="a", header=False, index=False)
        completed.add(key)

    del dm_clean
    gc.collect()
    log.info("  done: %d rows written to %s", len(rows), out_csv)


def run_r_full(df: pd.DataFrame, structures: list[Structure],
               n_jobs: int) -> None:
    """R_eucl distance for λ ∈ {0, 0.25, 0.5, 0.75, 1} with lc scale."""
    emb = load_static_embeddings(EMB_H5)
    dm_dir = RESULTS_DIR / "distance_matrices" / "r_full"
    dm_dir.mkdir(parents=True, exist_ok=True)
    out_csv = RESULTS_DIR / "metrics" / "summary_metrics_r_full.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    for w in [0.0, 0.25, 0.5, 0.75, 1.0]:
        name = f"r_full_hull_w{w:.2f}"
        dm_path = dm_dir / f"{name}.h5"

        if dm_path.exists():
            try:
                with h5py.File(dm_path, "r") as f:
                    if f.attrs.get("completed", False):
                        log.info("  %s already on disk, skipping", name)
                        _evaluate_one(name, dm_path, df, out_csv)
                        continue
            except Exception:
                pass

        log.info("Computing R features (k=50, w=%.2f, lc) ...", w)
        feats = r_feature_matrix(structures, emb, k=50, w_chem=w, scale="lc",
                                 n_jobs=n_jobs)
        ok = np.isfinite(feats).all(1)
        log.info("  ok: %d/%d", ok.sum(), len(ok))

        # z-score graded dims; keep Gaussian raw
        mu = np.nanmean(feats[:, :-N_GAUSS], axis=0)
        sd = np.nanstd(feats[:, :-N_GAUSS], axis=0)
        sd[sd < 1e-10] = 1.0
        feats_z = reucl_z(feats, mu, sd)

        log.info("  computing Euclidean distance matrix ...")
        dm = _euclidean_dm(feats_z)
        _save_dm(dm, dm_path)
        del feats, feats_z, dm
        gc.collect()

        _evaluate_one(name, dm_path, df, out_csv)


def run_r_ext(df: pd.DataFrame, structures: list[Structure],
              n_jobs: int) -> None:
    """R_ext (157-d) Euclidean distance."""
    from xtaldist import structure_to_rext

    dm_dir = RESULTS_DIR / "distance_matrices" / "r_ext"
    dm_dir.mkdir(parents=True, exist_ok=True)
    out_csv = RESULTS_DIR / "metrics" / "summary_metrics_r_ext.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    dm_path = dm_dir / "r_ext_lc.h5"
    name = "r_ext_lc"

    if dm_path.exists():
        try:
            with h5py.File(dm_path, "r") as f:
                if f.attrs.get("completed", False):
                    log.info("  %s already on disk, skipping featurization", name)
                    _evaluate_one(name, dm_path, df, out_csv)
                    return
        except Exception:
            pass

    log.info("Computing R_ext features (k=40, lc, PCA-15 chem, NMF-30 compo) ...")

    def _one(s):
        try:
            return structure_to_rext(s, k=40, with_metadata=False).vector()
        except Exception as exc:
            log.debug("structure_to_rext failed: %s", exc)
            return None

    reps = Parallel(n_jobs=n_jobs)(delayed(_one)(s) for s in structures)
    n_bad = sum(r is None for r in reps)
    log.info("  failed: %d/%d", n_bad, len(reps))
    # infer dim from first successful result
    dim = next((len(r) for r in reps if r is not None), 157)
    feats = np.full((len(reps), dim), np.nan)
    for i, r in enumerate(reps):
        if r is not None:
            try:
                feats[i] = np.asarray(r, float)
            except Exception:
                pass

    mu = np.nanmean(feats, axis=0)
    sd = np.nanstd(feats, axis=0)
    sd[sd < 1e-10] = 1.0
    feats_z = (feats - mu) / sd

    log.info("  computing Euclidean distance matrix ...")
    dm = _euclidean_dm(feats_z)
    _save_dm(dm, dm_path)
    del feats, feats_z, dm
    gc.collect()

    _evaluate_one(name, dm_path, df, out_csv)


def run_pdd_emd(df: pd.DataFrame, structures: list[Structure],
                n_jobs: int, pdd_k: int = 100) -> None:
    """PDD-EMD distance (requires the amd package)."""
    try:
        import amd
    except ImportError as exc:
        log.error("amd package not installed: %s", exc)
        log.error("Install with: pip install amd")
        sys.exit(1)

    dm_dir = RESULTS_DIR / "distance_matrices" / "pdd_emd"
    dm_dir.mkdir(parents=True, exist_ok=True)
    out_csv = RESULTS_DIR / "metrics" / "summary_metrics_pdd_emd.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    collapsed = pdd_k <= 50
    name = f"pdd_emd_k{pdd_k}{'_collapsed' if collapsed else ''}"
    dm_path = dm_dir / f"{name}.h5"

    if dm_path.exists():
        try:
            with h5py.File(dm_path, "r") as f:
                if f.attrs.get("completed", False):
                    log.info("  %s already on disk", name)
                    _evaluate_one(name, dm_path, df, out_csv)
                    return
        except Exception:
            pass

    log.info("Computing PDD (k=%d) for %d structures ...", pdd_k, len(structures))

    def _to_periodic_set(s: Structure):
        from amd import PeriodicSet
        return PeriodicSet(
            motif=np.array(s.cart_coords),
            cell=np.array(s.lattice.matrix),
            types=np.array([site.specie.Z for site in s]),
        )

    def _pdd_one(s):
        try:
            ps = _to_periodic_set(s)
            return amd.PDD(ps, k=pdd_k, collapse=collapsed)
        except Exception as exc:
            log.debug("PDD failed: %s", exc)
            return None

    pdds = Parallel(n_jobs=n_jobs)(delayed(_pdd_one)(s) for s in structures)
    n_bad = sum(p is None for p in pdds)
    log.info("  PDD failed: %d/%d", n_bad, len(pdds))

    n = len(pdds)
    dm = np.full((n, n), np.nan, dtype=np.float32)
    valid = [i for i, p in enumerate(pdds) if p is not None]

    log.info("  computing EMD distance matrix (%d valid, ~%.0fM pairs) ...",
             len(valid), len(valid) ** 2 / 1e6)

    def _row(i):
        row = np.full(n, np.nan, dtype=np.float32)
        pi = pdds[i]
        for j in valid:
            if j == i:
                row[j] = 0.0
            elif j > i:
                row[j] = amd.EMD(pi, pdds[j])
        return i, row

    results = Parallel(n_jobs=n_jobs)(delayed(_row)(i) for i in valid)
    # Build symmetric matrix: each _row fills only upper triangle (j >= i).
    # Collect all results first, then fill both triangles to avoid overwriting
    # mirrored values when dm[i] = row is assigned.
    row_dict = {i: row for i, row in results}
    for i in valid:
        row = row_dict[i]
        for j in valid:
            if j >= i:
                dm[i, j] = row[j]
                dm[j, i] = row[j]

    _save_dm(dm, dm_path)
    del dm
    gc.collect()

    _evaluate_one(name, dm_path, df, out_csv)


def main() -> None:
    p = argparse.ArgumentParser(description="JARVIS D3 R/R_ext/PDD evaluation")
    p.add_argument("--mode", required=True, choices=["r_full", "r_ext", "pdd_emd"])
    p.add_argument("--n-jobs", type=int, default=16)
    p.add_argument("--pdd-k", type=int, default=100,
                   help="PDD neighbour order (pdd_emd mode only)")
    args = p.parse_args()

    df, structures = _load_locked_10k()

    if args.mode == "r_full":
        run_r_full(df, structures, args.n_jobs)
    elif args.mode == "r_ext":
        run_r_ext(df, structures, args.n_jobs)
    elif args.mode == "pdd_emd":
        run_pdd_emd(df, structures, args.n_jobs, args.pdd_k)


if __name__ == "__main__":
    main()
