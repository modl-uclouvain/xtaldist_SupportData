#!/usr/bin/env python3
"""
Smoke test comparing chem modes across E9, E10, E11.

Configurations tested:
- spatial (no chem sort)
- chemsort (unrestricted)
- chemsort_fixedcell

Goal: prove chemsort_fixedcell eliminates geometry cross-talk in E9/E10.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT.parent / 'xtaldist-dev' / 'src'

sys.path.insert(0, str(SRC))
sys.path.insert(0, str(ROOT))

import pandas as pd
import numpy as np

from pymatgen.core import Structure
from common.data_loading import load_selected_structures, row_to_structure
from common.representations import LateFusionRep
from common.delta import compute_deltas
from common.path_generators import strain_path, displacement_path, build_chemistry_structure, random_displacement_direction, min_interatomic_distance
from common.pettifor_scale import nearest_valid_substitute

X_VALUES = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]

# Configurations to test
CONFIGS = [
    ('spatial', False, False),
    ('chemsort', True, False),
    ('fixedcell', False, True),
]

N_PATHS = 5  # small subset for smoke test


def test_e9(paths_csv, parent_dicts):
    """E9 strain test."""
    print('\n=== E9 STRAIN ===')
    paths = pd.read_csv(paths_csv).head(N_PATHS)
    rows = []

    for conf_name, chemsort, fixedcell in CONFIGS:
        rep = LateFusionRep(k=40, chem_sort_by_embedding=chemsort, chem_sort_fixed_cell=fixedcell, descriptor='global_mean')
        for _, p in paths.iterrows():
            key = (p['split'], int(p['row_idx']))
            if key not in parent_dicts:
                continue
            parent = Structure.from_dict(parent_dicts[key])
            pid = p['path_id']
            mode = p['mode']
            eps_max = p['amplitude']

            def build(x):
                return strain_path(parent, mode, eps_max, x)

            s0, s1 = build(0.0), build(1.0)
            if s0 is None or s1 is None:
                continue

            b0 = rep.blocks(s0)
            b1 = rep.blocks(s1)
            for x in X_VALUES:
                sx = build(x)
                if sx is None:
                    continue
                bx = rep.blocks(sx)
                deltas = compute_deltas(bx, b0, b1, x)
                row = {'path_id': pid, 'x': x, 'conf': conf_name, **deltas}
                rows.append(row)

    df = pd.DataFrame(rows)
    if len(df) == 0:
        print('No rows')
        return None
    blocks = [c for c in df.columns if c.startswith('delta_')]
    summary = df.groupby('conf')[blocks].agg(['mean', 'max'])
    print(summary.to_string())
    return df


def test_e10(paths_csv, parent_dicts):
    """E10 displacement test."""
    print('\n=== E10 DISPLACEMENT ===')
    paths = pd.read_csv(paths_csv).head(N_PATHS)
    rows = []

    for conf_name, chemsort, fixedcell in CONFIGS:
        rep = LateFusionRep(k=40, chem_sort_by_embedding=chemsort, chem_sort_fixed_cell=fixedcell, descriptor='global_mean')
        for _, p in paths.iterrows():
            key = (p['split'], int(p['row_idx']))
            if key not in parent_dicts:
                continue
            parent = Structure.from_dict(parent_dicts[key])
            pid = p['path_id']
            seed = int(p['seed'])
            f_max = p['amplitude']
            direction = random_displacement_direction(parent, seed)
            d_min = min_interatomic_distance(parent)

            def build(x):
                return displacement_path(parent, direction, f_max, d_min, x)

            s0, s1 = build(0.0), build(1.0)
            if s0 is None or s1 is None:
                continue

            b0 = rep.blocks(s0)
            b1 = rep.blocks(s1)
            for x in X_VALUES:
                sx = build(x)
                if sx is None:
                    continue
                bx = rep.blocks(sx)
                deltas = compute_deltas(bx, b0, b1, x)
                row = {'path_id': pid, 'x': x, 'conf': conf_name, **deltas}
                rows.append(row)

    df = pd.DataFrame(rows)
    if len(df) == 0:
        print('No rows')
        return None
    blocks = [c for c in df.columns if c.startswith('delta_')]
    summary = df.groupby('conf')[blocks].agg(['mean', 'max'])
    print(summary.to_string())
    return df


def test_e11(paths_csv, parent_dicts):
    """E11 chemistry test."""
    print('\n=== E11 CHEMISTRY ===')
    paths_full = pd.read_csv(paths_csv)
    paths = paths_full[paths_full['scope'] == 'single_element'].head(N_PATHS)
    rows = []

    for conf_name, chemsort, fixedcell in CONFIGS:
        rep = LateFusionRep(k=40, chem_sort_by_embedding=chemsort, chem_sort_fixed_cell=fixedcell, descriptor='global_mean')
        for _, p in paths.iterrows():
            key = (p['split'], int(p['row_idx']))
            if key not in parent_dicts:
                continue
            parent = Structure.from_dict(parent_dicts[key])
            pid = p['path_id']
            d = int(p['pettifor_distance'])
            primary = p['primary_element']

            elements = sorted({str(list(site.species.keys())[0]) for site in parent})
            sub_map = {}
            for el in elements:
                if el != primary:
                    continue
                target = nearest_valid_substitute(el, d)
                if target and target != el:
                    sub_map[el] = target
            if not sub_map:
                continue

            site_mask = np.array([str(list(site.species.keys())[0]) == primary for site in parent], dtype=bool)

            def build(x):
                return build_chemistry_structure(parent, sub_map, x, site_mask)

            s0, s1 = build(0.0), build(1.0)
            if s0 is None or s1 is None:
                continue

            b0 = rep.blocks(s0)
            b1 = rep.blocks(s1)
            for x in X_VALUES:
                sx = build(x)
                if sx is None:
                    continue
                bx = rep.blocks(sx)
                deltas = compute_deltas(bx, b0, b1, x)
                row = {'path_id': pid, 'x': x, 'conf': conf_name, **deltas}
                rows.append(row)

    df = pd.DataFrame(rows)
    if len(df) == 0:
        print('No rows')
        return None
    blocks = [c for c in df.columns if c.startswith('delta_')]
    summary = df.groupby('conf')[blocks].agg(['mean', 'max'])
    print(summary.to_string())
    return df


def main():
    # Load parent structures for all experiments
    e9_paths = pd.read_csv(ROOT / 'results' / 'e9_strain_paths.csv')
    e10_paths = pd.read_csv(ROOT / 'results' / 'e10_displacement_paths.csv')
    e11_paths = pd.read_csv(ROOT / 'results' / 'e11ext_chemistry_paths.csv')

    # Collect all needed parent indices
    all_needed = pd.concat([
        e9_paths[['split', 'row_idx']].head(N_PATHS),
        e10_paths[['split', 'row_idx']].head(N_PATHS),
        e11_paths[e11_paths['scope'] == 'single_element'][['split', 'row_idx']].head(N_PATHS)
    ]).drop_duplicates()

    heavy = load_selected_structures(all_needed)
    parent_dicts = {
        (row['split'], int(row['row_idx'])): row_to_structure(row).as_dict()
        for _, row in heavy.iterrows()
    }
    print(f'Loaded {len(parent_dicts)} parent structures')

    # Run tests
    e9_df = test_e9(ROOT / 'results' / 'e9_strain_paths.csv', parent_dicts)
    e10_df = test_e10(ROOT / 'results' / 'e10_displacement_paths.csv', parent_dicts)
    e11_df = test_e11(ROOT / 'results' / 'e11ext_chemistry_paths.csv', parent_dicts)

    # Summary comparison
    print('\n=== SUMMARY COMPARISON (delta_chem mean) ===')
    print('Config | E9 | E10 | E11')
    print('-------|----|----|----')
    for conf_name, _, _ in CONFIGS:
        e9_chem = e9_df[e9_df['conf'] == conf_name]['delta_chem'].mean() if e9_df is not None else None
        e10_chem = e10_df[e10_df['conf'] == conf_name]['delta_chem'].mean() if e10_df is not None else None
        e11_chem = e11_df[e11_df['conf'] == conf_name]['delta_chem'].mean() if e11_df is not None else None
        e9_str = f'{e9_chem:.4f}' if e9_chem is not None else 'N/A'
        e10_str = f'{e10_chem:.4f}' if e10_chem is not None else 'N/A'
        e11_str = f'{e11_chem:.4f}' if e11_chem is not None else 'N/A'
        print(f'{conf_name:15} | {e9_str:>6} | {e10_str:>6} | {e11_str:>6}')

    print('\n=== SUMMARY COMPARISON (delta_total mean) ===')
    print('Config | E9 | E10 | E11')
    print('-------|----|----|----')
    for conf_name, _, _ in CONFIGS:
        e9_tot = e9_df[e9_df['conf'] == conf_name]['delta_total'].mean() if e9_df is not None else None
        e10_tot = e10_df[e10_df['conf'] == conf_name]['delta_total'].mean() if e10_df is not None else None
        e11_tot = e11_df[e11_df['conf'] == conf_name]['delta_total'].mean() if e11_df is not None else None
        e9_str = f'{e9_tot:.4f}' if e9_tot is not None else 'N/A'
        e10_str = f'{e10_tot:.4f}' if e10_tot is not None else 'N/A'
        e11_str = f'{e11_tot:.4f}' if e11_tot is not None else 'N/A'
        print(f'{conf_name:15} | {e9_str:>6} | {e10_str:>6} | {e11_str:>6}')


if __name__ == '__main__':
    main()
