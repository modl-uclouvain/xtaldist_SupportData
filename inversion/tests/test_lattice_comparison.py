"""Validation script for R-recovered lattice parameters.

This script loads 1000 random samples from the parquet file and compares the
R-recovered primitive cell with pymatgen's primitive cell. It reports:
- Full error distribution per lattice parameter by space group
- Niggli trace comparison (a^2 + b^2 + c^2 = trace of metric tensor)
"""
import sys

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent / "common"))

sys.path.insert(0, '.')

import numpy as np
import pandas as pd
import multiprocessing as mp
from pymatgen.core import Structure, Lattice
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
from tqdm import tqdm

from alexandria_dataset import load_element_embeddings, compute_r_vector_and_components

# Per-worker state
_WORKER_STATE = {}

def _worker_init(element_dict, k, k_lat):
    """Initializer run once per worker process."""
    _WORKER_STATE['element_dict'] = element_dict
    _WORKER_STATE['k'] = k
    _WORKER_STATE['k_lat'] = k_lat

def params_to_cell_matrix(a, b, c, alpha, beta, gamma):
    """Convert lattice parameters to a 3x3 cell matrix."""
    alpha_r = np.radians(alpha)
    beta_r = np.radians(beta)
    gamma_r = np.radians(gamma)
    
    cos_alpha = np.cos(alpha_r)
    cos_beta = np.cos(beta_r)
    cos_gamma = np.cos(gamma_r)
    sin_gamma = np.sin(gamma_r)
    
    volume_factor = np.sqrt(1 - cos_alpha**2 - cos_beta**2 - cos_gamma**2 + 2*cos_alpha*cos_beta*cos_gamma)
    
    a1 = np.array([a, 0.0, 0.0])
    a2 = np.array([b * cos_gamma, b * sin_gamma, 0.0])
    a3 = np.array([
        c * cos_beta,
        c * (cos_alpha - cos_beta * cos_gamma) / sin_gamma,
        c * volume_factor / sin_gamma
    ])
    return np.array([a1, a2, a3])

def niggli_trace(params):
    """Compute the Niggli trace: a^2 + b^2 + c^2.
    
    This is the trace of the metric tensor G = M^T M, where M is the cell matrix.
    In Niggli reduction, a smaller trace generally indicates a more reduced cell.
    """
    a, b, c, alpha, beta, gamma = params
    return a**2 + b**2 + c**2

def validate_lattice_parameters(params, tol=1e-3):
    """Validate lattice parameters using independent physical checks."""
    a, b, c, alpha, beta, gamma = params
    
    checks = {
        'positive_lengths': (a > 0) and (b > 0) and (c > 0),
        'valid_angles': (0 < alpha < 180) and (0 < beta < 180) and (0 < gamma < 180),
        'all_finite': all(np.isfinite(params)),
        'reasonable_lengths': (a > 0.5) and (b > 0.5) and (c > 0.5),
        'reasonable_angles': (10 < alpha < 170) and (10 < beta < 170) and (10 < gamma < 170),
    }
    
    try:
        cell = params_to_cell_matrix(a, b, c, alpha, beta, gamma)
        volume = np.abs(np.linalg.det(cell))
        checks['positive_volume'] = volume > 1e-6
        checks['volume'] = float(volume)
    except Exception:
        checks['positive_volume'] = False
        checks['volume'] = 0.0
    
    alpha_r = np.radians(alpha)
    beta_r = np.radians(beta)
    gamma_r = np.radians(gamma)
    
    cos_sum = 1 - np.cos(alpha_r)**2 - np.cos(beta_r)**2 - np.cos(gamma_r)**2 + 2*np.cos(alpha_r)*np.cos(beta_r)*np.cos(gamma_r)
    checks['consistent_angles'] = cos_sum > tol
    
    checks['valid'] = (
        checks['positive_lengths'] and
        checks['valid_angles'] and
        checks['all_finite'] and
        checks['positive_volume'] and
        checks['consistent_angles']
    )
    
    return checks

def _compute_worker(task):
    """Compute R and pymatgen lattice parameters for one structure."""
    idx, cell_raw, positions_raw, atomic_numbers_raw = task
    try:
        cell = np.array([list(v) for v in cell_raw], dtype=float)
        positions = np.array([list(v) for v in positions_raw], dtype=float)
        atomic_numbers = np.array(atomic_numbers_raw, dtype=int)
        structure = Structure(
            lattice=Lattice(cell),
            species=atomic_numbers,
            coords=positions,
            coords_are_cartesian=True
        )
        
        # Get space group from original structure
        sga = SpacegroupAnalyzer(structure, symprec=0.1)
        sg = sga.get_space_group_number()
        
        # Get pymatgen primitive cell parameters
        # Use SpacegroupAnalyzer.get_primitive_standard_structure() for this pymatgen version
        prim = sga.get_primitive_standard_structure()
        pymatgen_params = prim.lattice.abc + prim.lattice.angles
        
        # Compute R vector and extract lattice parameters
        _, _, _, _, r_params, _ = compute_r_vector_and_components(
            structure,
            element_dict=_WORKER_STATE['element_dict'],
            k=_WORKER_STATE['k'],
            k_lat=_WORKER_STATE['k_lat']
        )
        
        # Validate R-recovered lattice
        r_checks = validate_lattice_parameters(r_params)
        
        return (idx, r_params, pymatgen_params, r_checks, sg, None)
    except Exception as e:
        import traceback
        return (idx, None, None, None, None, f"{str(e)}\n{traceback.format_exc()}")

def compute_lattice_error(params1, params2):
    """Compute relative error between two lattice parameter sets."""
    errors = {}
    names = ['a', 'b', 'c', 'alpha', 'beta', 'gamma']
    for i, name in enumerate(names):
        if params1[i] > 0:
            errors[name] = abs(params1[i] - params2[i]) / params1[i]
        else:
            errors[name] = abs(params1[i] - params2[i])
    return errors

def main():
    parquet_path = 'data/alex_mp_20/train.parquet'
    embedding_h5_path = '/path/to/xtaldist_workspace/xtaldist_development/XTALDIST/data/global_mean_embeddings.h5'
    n_samples = 1000
    chem_dim = 15
    k = 200
    k_lat = 200
    n_workers = 64
    
    print(f"Loading parquet file: {parquet_path}")
    df = pd.read_parquet(parquet_path, columns=["positions", "cell", "atomic_numbers"])
    df = df[df["atomic_numbers"].apply(len) >= 2]
    
    n_total = len(df)
    print(f"Total samples: {n_total}")
    
    # Randomly sample indices
    indices = np.random.choice(n_total, size=min(n_samples, n_total), replace=False)
    print(f"Sampling {len(indices)} random structures")
    
    # Load element embeddings
    print("Loading element embeddings...")
    _, element_dict = load_element_embeddings(embedding_h5_path, pca_dim=chem_dim)
    
    # Build tasks
    tasks = [
        (idx, df.iat[idx, df.columns.get_loc('cell')],
         df.iat[idx, df.columns.get_loc('positions')],
         df.iat[idx, df.columns.get_loc('atomic_numbers')])
        for idx in indices
    ]
    
    # Compute in parallel
    print(f"Computing with {n_workers} workers...")
    r_params_list = []
    pymatgen_params_list = []
    r_checks_list = []
    sg_list = []
    failed = 0
    error_messages = []
    
    with mp.Pool(
        processes=n_workers,
        initializer=_worker_init,
        initargs=(element_dict, k, k_lat)
    ) as pool:
        for result in tqdm(pool.imap_unordered(_compute_worker, tasks, chunksize=8), total=len(tasks)):
            idx, r_params, pymatgen_params, r_checks, sg, error = result
            if error:
                failed += 1
                if len(error_messages) < 5:
                    error_messages.append((idx, error))
                continue
            r_params_list.append(r_params)
            pymatgen_params_list.append(pymatgen_params)
            r_checks_list.append(r_checks)
            sg_list.append(sg)
    
    if len(r_params_list) == 0:
        r_params_list = np.array([])
        pymatgen_params_list = np.array([])
    else:
        r_params_list = np.array(r_params_list)
        pymatgen_params_list = np.array(pymatgen_params_list)
    
    print(f"\nFailed to compute: {failed}/{len(indices)}")
    
    if failed > 0:
        print("\nFirst few error messages:")
        for idx, err in error_messages:
            print(f"\nSample {idx}:")
            print(err[:500])  # Print first 500 chars
    
    # Independent validation statistics
    print("\n" + "="*60)
    print("Independent Validation of R-recovered Lattices")
    print("="*60)
    
    validation_stats = {
        'valid': sum(c['valid'] for c in r_checks_list),
        'positive_lengths': sum(c['positive_lengths'] for c in r_checks_list),
        'valid_angles': sum(c['valid_angles'] for c in r_checks_list),
        'positive_volume': sum(c['positive_volume'] for c in r_checks_list),
        'consistent_angles': sum(c['consistent_angles'] for c in r_checks_list),
        'reasonable_lengths': sum(c['reasonable_lengths'] for c in r_checks_list),
        'reasonable_angles': sum(c['reasonable_angles'] for c in r_checks_list),
        'all_finite': sum(c['all_finite'] for c in r_checks_list),
    }
    
    n = len(r_checks_list)
    if n == 0:
        print("No valid samples computed. All computations failed.")
        return
    for check_name, count in validation_stats.items():
        print(f"{check_name:25s}: {count:5d}/{n} ({100*count/n:.2f}%)")
    
    # Full error distribution by space group
    print("\n" + "="*60)
    print("Full Error Distribution by Space Group")
    print("="*60)
    print("(Errors are relative to R: |R - Pymatgen| / R)")
    
    param_names = ['a', 'b', 'c', 'alpha', 'beta', 'gamma']
    
    # Compute all errors
    errors = np.abs(r_params_list - pymatgen_params_list) / np.clip(r_params_list, 1e-10, None)
    
    # Group by space group
    sg_data = {}
    for sg, errs in zip(sg_list, errors):
        if sg not in sg_data:
            sg_data[sg] = []
        sg_data[sg].append(errs)
    
    # Sort by count
    top_sgs = sorted(sg_data.items(), key=lambda x: len(x[1]), reverse=True)[:10]
    
    for sg, errs_list in top_sgs:
        errs_array = np.array(errs_list)
        print(f"\nSpace Group {sg} (n={len(errs_list)}):")
        print(f"  {'param':8s} {'mean%':>8s} {'median%':>8s} {'std%':>8s} {'p25%':>8s} {'p75%':>8s} {'p95%':>8s} {'max%':>8s}")
        for i, name in enumerate(param_names):
            values = errs_array[:, i]
            print(f"  {name:8s} {np.mean(values)*100:>8.2f} {np.median(values)*100:>8.2f} "
                  f"{np.std(values)*100:>8.2f} {np.percentile(values, 25)*100:>8.2f} "
                  f"{np.percentile(values, 75)*100:>8.2f} {np.percentile(values, 95)*100:>8.2f} "
                  f"{np.max(values)*100:>8.2f}")
    
    # Overall error distribution
    print("\n" + "="*60)
    print("Overall Error Distribution (All Space Groups)")
    print("="*60)
    print(f"  {'param':8s} {'mean%':>8s} {'median%':>8s} {'std%':>8s} {'p25%':>8s} {'p75%':>8s} {'p95%':>8s} {'max%':>8s}")
    for i, name in enumerate(param_names):
        values = errors[:, i]
        print(f"  {name:8s} {np.mean(values)*100:>8.2f} {np.median(values)*100:>8.2f} "
              f"{np.std(values)*100:>8.2f} {np.percentile(values, 25)*100:>8.2f} "
              f"{np.percentile(values, 75)*100:>8.2f} {np.percentile(values, 95)*100:>8.2f} "
              f"{np.max(values)*100:>8.2f}")
    
    # Volume comparison
    print("\n" + "="*60)
    print("Volume Comparison")
    print("="*60)
    
    r_volumes = [c['volume'] for c in r_checks_list]
    pymatgen_volumes = []
    for p in pymatgen_params_list:
        try:
            cell = params_to_cell_matrix(*p)
            pymatgen_volumes.append(np.abs(np.linalg.det(cell)))
        except Exception:
            pymatgen_volumes.append(0.0)
    pymatgen_volumes = np.array(pymatgen_volumes)
    r_volumes = np.array(r_volumes)
    
    volume_diff = r_volumes - pymatgen_volumes
    volume_rel_diff = np.abs(volume_diff) / np.clip(pymatgen_volumes, 1e-10, None)
    
    print(f"R volume:       mean={np.mean(r_volumes):.4f}, median={np.median(r_volumes):.4f}, "
          f"std={np.std(r_volumes):.4f}, min={np.min(r_volumes):.4f}, max={np.max(r_volumes):.4f}")
    print(f"Pymatgen volume: mean={np.mean(pymatgen_volumes):.4f}, median={np.median(pymatgen_volumes):.4f}, "
          f"std={np.std(pymatgen_volumes):.4f}, min={np.min(pymatgen_volumes):.4f}, max={np.max(pymatgen_volumes):.4f}")
    print(f"\nVolume difference (R - Pymatgen):")
    print(f"  mean={np.mean(volume_diff):.4f}, median={np.median(volume_diff):.4f}, "
          f"std={np.std(volume_diff):.4f}, min={np.min(volume_diff):.4f}, max={np.max(volume_diff):.4f}")
    print(f"\nRelative volume error: mean={np.mean(volume_rel_diff)*100:.2f}%, "
          f"median={np.median(volume_rel_diff)*100:.2f}%, "
          f"p95={np.percentile(volume_rel_diff, 95)*100:.2f}%, "
          f"max={np.max(volume_rel_diff)*100:.2f}%")
    
    r_larger_volume_count = np.sum(r_volumes > pymatgen_volumes)
    print(f"\nR has larger volume than pymatgen: {r_larger_volume_count}/{n} ({100*r_larger_volume_count/n:.1f}%)")
    
    # Volume by space group
    print("\n" + "="*60)
    print("Volume Comparison by Space Group")
    print("="*60)
    print(f"  {'SG':>4s} {'n':>4s} {'R_mean':>10s} {'Pym_mean':>10s} {'R_larger%':>12s} {'mean_rel_err%':>14s}")
    
    for sg, _ in top_sgs:
        sg_mask = np.array([s == sg for s in sg_list])
        r_sg = r_volumes[sg_mask]
        p_sg = pymatgen_volumes[sg_mask]
        rel_err = np.abs(r_sg - p_sg) / np.clip(p_sg, 1e-10, None)
        larger = np.sum(r_sg > p_sg)
        print(f"  {sg:4d} {len(r_sg):4d} {np.mean(r_sg):10.4f} {np.mean(p_sg):10.4f} "
              f"{100*larger/len(r_sg):11.1f}% {np.mean(rel_err)*100:13.2f}%")
    
    # Niggli trace comparison
    print("\n" + "="*60)
    print("Niggli Trace Comparison (a^2 + b^2 + c^2)")
    print("="*60)
    
    r_traces = [niggli_trace(p) for p in r_params_list]
    pymatgen_traces = [niggli_trace(p) for p in pymatgen_params_list]
    
    trace_diff = np.array(r_traces) - np.array(pymatgen_traces)
    trace_rel_diff = np.abs(trace_diff) / np.array(pymatgen_traces)
    
    print(f"R trace:       mean={np.mean(r_traces):.4f}, median={np.median(r_traces):.4f}, "
          f"std={np.std(r_traces):.4f}, min={np.min(r_traces):.4f}, max={np.max(r_traces):.4f}")
    print(f"Pymatgen trace: mean={np.mean(pymatgen_traces):.4f}, median={np.median(pymatgen_traces):.4f}, "
          f"std={np.std(pymatgen_traces):.4f}, min={np.min(pymatgen_traces):.4f}, max={np.max(pymatgen_traces):.4f}")
    print(f"\nTrace difference (R - Pymatgen):")
    print(f"  mean={np.mean(trace_diff):.4f}, median={np.median(trace_diff):.4f}, "
          f"std={np.std(trace_diff):.4f}, min={np.min(trace_diff):.4f}, max={np.max(trace_diff):.4f}")
    print(f"\nRelative trace error: mean={np.mean(trace_rel_diff)*100:.2f}%, "
          f"median={np.median(trace_rel_diff)*100:.2f}%, "
          f"p95={np.percentile(trace_rel_diff, 95)*100:.2f}%, "
          f"max={np.max(trace_rel_diff)*100:.2f}%")
    
    r_smaller_count = sum(1 for r, p in zip(r_traces, pymatgen_traces) if r < p)
    print(f"\nR has smaller trace than pymatgen: {r_smaller_count}/{n} ({100*r_smaller_count/n:.1f}%)")
    
    # Niggli trace by space group
    print("\n" + "="*60)
    print("Niggli Trace Comparison by Space Group")
    print("="*60)
    print(f"  {'SG':>4s} {'n':>4s} {'R_mean':>10s} {'Pym_mean':>10s} {'R_smaller%':>12s} {'mean_rel_err%':>14s}")
    
    for sg, _ in top_sgs:
        sg_mask = np.array([s == sg for s in sg_list])
        r_sg = np.array(r_traces)[sg_mask]
        p_sg = np.array(pymatgen_traces)[sg_mask]
        rel_err = np.abs(r_sg - p_sg) / p_sg
        smaller = np.sum(r_sg < p_sg)
        print(f"  {sg:4d} {len(r_sg):4d} {np.mean(r_sg):10.4f} {np.mean(p_sg):10.4f} "
              f"{100*smaller/len(r_sg):11.1f}% {np.mean(rel_err)*100:13.2f}%")
    
    # R lattice distribution
    print("\n" + "="*60)
    print("R-recovered Lattice Parameter Distribution")
    print("="*60)
    for i, name in enumerate(param_names):
        values = r_params_list[:, i]
        print(f"{name:8s}: mean={np.mean(values):.4f}, median={np.median(values):.4f}, "
              f"std={np.std(values):.4f}, min={np.min(values):.4f}, max={np.max(values):.4f}")
    
    volumes = [c['volume'] for c in r_checks_list]
    print(f"\n{'volume':8s}: mean={np.mean(volumes):.4f}, median={np.median(volumes):.4f}, "
          f"std={np.std(volumes):.4f}, min={np.min(volumes):.4f}, max={np.max(volumes):.4f}")
    
    print("\n" + "="*60)
    print("Notes")
    print("="*60)
    print("- Niggli trace = a^2 + b^2 + c^2 (trace of metric tensor G = M^T M)")
    print("- A smaller Niggli trace generally indicates a more reduced primitive cell")
    print("- Errors are relative to R values: |R - Pymatgen| / R")
    print("- Lower error/trace values indicate better agreement")
    print()

if __name__ == '__main__':
    main()
