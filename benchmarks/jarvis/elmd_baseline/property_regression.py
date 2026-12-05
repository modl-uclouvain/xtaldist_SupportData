#!/usr/bin/env python3
"""KNN regression (k=10) for 29 JARVIS-DFT properties using the ElMD distance
matrix.  Computes per-property MAE, RMSE, and target-normalised nMAE.

Usage:
    python property_regression.py [--results-dir DIR] [--compositions CSV] \
        [--properties CSV] [--output-dir DIR] [--k 10]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from xtaldist.evaluation.local_metrics import knn_regression_error

_HERE = Path(__file__).resolve().parent
_DEFAULT_RESULTS = _HERE / "results"
_DEFAULT_COMPOSITIONS = _HERE / "subset_compositions.csv"
_DEFAULT_PROPERTIES = _HERE / "locked_10k_properties.csv"
_DEFAULT_OUTPUT = _HERE / "results"

K = 10

BENCHMARK_PROPERTIES = [
    "formation_energy_peratom", "optb88vdw_bandgap", "slme",
    "magmom_oszicar", "spillage", "maxdiff_mesh", "maxdiff_bz",
    "encut", "optb88vdw_total_energy", "epsx", "epsy", "epsz",
    "mepsx", "mepsy", "mepsz", "magmom_outcar", "max_efg",
    "avg_elec_mass", "avg_hole_mass", "dfpt_piezo_max_eij",
    "dfpt_piezo_max_dij", "dfpt_piezo_max_dielectric",
    "dfpt_piezo_max_dielectric_electronic", "dfpt_piezo_max_dielectric_ionic",
    "n-Seebeck", "p-Seebeck", "n-powerfact", "p-powerfact", "density",
]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results-dir", type=Path, default=_DEFAULT_RESULTS)
    p.add_argument("--compositions", type=Path, default=_DEFAULT_COMPOSITIONS)
    p.add_argument("--properties", type=Path, default=_DEFAULT_PROPERTIES)
    p.add_argument("--output-dir", type=Path, default=_DEFAULT_OUTPUT)
    p.add_argument("--k", type=int, default=K)
    p.add_argument("--property_list", type=Path, default=None,
                   help="CSV with a 'property' column; default: BENCHMARK_PROPERTIES")
    args = p.parse_args()
    props = (pd.read_csv(args.property_list)["property"].tolist()
             if args.property_list else BENCHMARK_PROPERTIES)

    elmd_matrix_path = args.results_dir / "jarvis_10k_elmd_dist_matrix.npy"
    elmd_labels_path = args.results_dir / "jarvis_10k_elmd_dist_matrix_labels.csv"

    print(f"Loading ElMD matrix: {elmd_matrix_path}")
    D = np.load(elmd_matrix_path)
    print(f"Shape: {D.shape}")
    if not np.isfinite(D).all():
        raise ValueError("ElMD matrix contains NaN or inf")

    labels_df = pd.read_csv(elmd_labels_path)
    if "formula" in labels_df.columns:
        elmd_formulas = labels_df["formula"].astype(str).str.strip()
    elif labels_df.shape[1] >= 2:
        elmd_formulas = labels_df.iloc[:, 1].astype(str).str.strip()
    else:
        raise ValueError("Could not find formula column in ElMD labels")

    comp_df = pd.read_csv(args.compositions)
    comp_df["jid"] = comp_df["jid"].astype(str).str.strip()
    comp_df["formula"] = comp_df["formula"].astype(str).str.strip()
    formula_to_jid = comp_df.drop_duplicates("formula").set_index("formula")["jid"].to_dict()

    elmd_jids = elmd_formulas.map(formula_to_jid)
    unmatched = elmd_formulas[elmd_jids.isna()].unique()
    if len(unmatched) > 0:
        raise ValueError(f"{len(unmatched)} ElMD formulas could not be mapped to JIDs")
    elmd_jids = elmd_jids.astype(str)

    props_df = pd.read_csv(args.properties)
    props_df["jid"] = props_df["jid"].astype(str).str.strip()
    props_indexed = props_df.set_index("jid")

    missing_props = [c for c in props if c not in props_indexed.columns]
    if missing_props:
        raise ValueError(f"Missing properties: {missing_props}")

    ordered_props = props_indexed.loc[elmd_jids].reset_index()
    print(f"Reordered properties: {ordered_props.shape}")

    results = []
    for prop in props:
        y = pd.to_numeric(ordered_props[prop], errors="coerce").to_numpy(dtype=np.float64)
        finite = np.isfinite(y)
        n_valid = int(finite.sum())

        if n_valid < args.k + 1:
            results.append({
                "property": prop, "n_valid": n_valid,
                "property_std": np.nan, "mae": np.nan,
                "rmse": np.nan, "status": "skipped_too_few_values",
                "nmae": np.nan, "nrmse": np.nan,
            })
            continue

        idx = np.flatnonzero(finite)
        y_valid = y[finite]
        D_valid = D[np.ix_(idx, idx)]
        prop_std = float(np.std(y_valid, ddof=0))

        if not np.isfinite(prop_std) or prop_std == 0:
            results.append({
                "property": prop, "n_valid": n_valid,
                "property_std": prop_std, "mae": np.nan,
                "rmse": np.nan, "status": "skipped_zero_std",
                "nmae": np.nan, "nrmse": np.nan,
            })
            continue

        mae, rmse = knn_regression_error(D_valid, y_valid, k=args.k)
        mae = float(mae)
        rmse = float(rmse)

        results.append({
            "property": prop, "n_valid": n_valid,
            "property_std": prop_std, "mae": mae,
            "rmse": rmse, "status": "ok",
            "nmae": mae / prop_std, "nrmse": rmse / prop_std,
        })
        print(f"[{prop}] n={n_valid} mae={mae:.6f} nmae={mae/prop_std:.6f}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    result_df = pd.DataFrame(results)
    result_df.to_csv(args.output_dir / "e6_ElMD_mae_per_property.csv", index=False)
    result_df.to_csv(args.output_dir / "e6_ElMD_nmae_per_property.csv", index=False)
    print(f"\nSaved: {args.output_dir / 'e6_ElMD_nmae_per_property.csv'}")
    print(f"Properties: {len(result_df)}, valid: {(result_df['status'] == 'ok').sum()}")


if __name__ == "__main__":
    main()
