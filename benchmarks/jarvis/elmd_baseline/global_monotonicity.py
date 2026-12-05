#!/usr/bin/env python3
"""Run global monotonicity (Spearman) for 29 JARVIS-DFT properties using the
ElMD distance matrix.

Usage:
    python global_monotonicity.py [--results-dir DIR] [--compositions CSV] [--properties CSV] [--output CSV]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from xtaldist.evaluation.local_metrics import global_monotonicity

_HERE = Path(__file__).resolve().parent
_DEFAULT_RESULTS = _HERE / "results"
_DEFAULT_COMPOSITIONS = _HERE / "subset_compositions.csv"
_DEFAULT_PROPERTIES = _HERE / "locked_10k_properties.csv"
_DEFAULT_OUTPUT = _HERE / "results" / "e6_ElMD_spearman_per_property.csv"

N_SAMPLES = 50_000
RANDOM_SEED = 42

BENCHMARK_PROPERTIES = [
    "avg_elec_mass", "avg_hole_mass", "bulk_modulus_kv",
    "dfpt_piezo_max_dielectric", "dfpt_piezo_max_dij", "dfpt_piezo_max_eij",
    "ehull", "encut", "epsx", "epsy", "epsz", "exfoliation_energy",
    "formation_energy_peratom", "kpoint_length_unit", "magmom_oszicar",
    "max_efg", "mbj_bandgap", "mepsx", "mepsy", "mepsz",
    "n-Seebeck", "n-powerfact", "optb88vdw_bandgap", "optb88vdw_total_energy",
    "p-Seebeck", "p-powerfact", "shear_modulus_gv", "slme", "spillage",
]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results-dir", type=Path, default=_DEFAULT_RESULTS)
    p.add_argument("--compositions", type=Path, default=_DEFAULT_COMPOSITIONS)
    p.add_argument("--properties", type=Path, default=_DEFAULT_PROPERTIES)
    p.add_argument("--output", type=Path, default=_DEFAULT_OUTPUT)
    args = p.parse_args()

    elmd_matrix_path = args.results_dir / "jarvis_10k_elmd_dist_matrix.npy"
    elmd_labels_path = args.results_dir / "jarvis_10k_elmd_dist_matrix_labels.csv"

    print(f"Loading ElMD matrix: {elmd_matrix_path}")
    elmd_matrix = np.load(elmd_matrix_path)
    print(f"Shape: {elmd_matrix.shape}")

    labels_df = pd.read_csv(elmd_labels_path)
    if "formula" in labels_df.columns:
        elmd_formulas = labels_df["formula"].astype(str).str.strip()
    elif labels_df.shape[1] >= 2:
        elmd_formulas = labels_df.iloc[:, 1].astype(str).str.strip()
    else:
        raise ValueError("Could not find formula column in ElMD labels")

    if len(elmd_formulas) != elmd_matrix.shape[0]:
        raise ValueError("ElMD labels count does not match matrix size")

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

    missing_props = [c for c in BENCHMARK_PROPERTIES if c not in props_indexed.columns]
    if missing_props:
        raise ValueError(f"Missing properties: {missing_props}")

    ordered_props = props_indexed.loc[elmd_jids].reset_index()
    print(f"Reordered properties: {ordered_props.shape}")

    results = []
    for prop_name in BENCHMARK_PROPERTIES:
        values = pd.to_numeric(ordered_props[prop_name], errors="coerce").to_numpy(dtype=float)
        valid_mask = np.isfinite(values)
        n_materials = int(valid_mask.sum())

        if n_materials < 2:
            results.append({"property": prop_name, "rho": np.nan, "p_value": np.nan,
                           "n_materials": n_materials, "n_pairs": 0})
            continue

        if not valid_mask.all():
            D_valid = elmd_matrix[np.ix_(valid_mask, valid_mask)]
            values_valid = values[valid_mask]
        else:
            D_valid = elmd_matrix
            values_valid = values

        n_possible = n_materials * (n_materials - 1) // 2
        n_pairs = min(N_SAMPLES, n_possible)

        np.random.seed(RANDOM_SEED)
        rho, p_value = global_monotonicity(
            distance_matrix=D_valid, properties=values_valid, n_samples=N_SAMPLES)

        print(f"[{prop_name}] rho={rho:.6f} p={p_value:.6e} n={n_materials}")
        results.append({"property": prop_name, "rho": rho, "p_value": p_value,
                       "n_materials": n_materials, "n_pairs": n_pairs})

    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results).to_csv(args.output, index=False)
    print(f"\nSaved: {args.output}")


if __name__ == "__main__":
    main()
