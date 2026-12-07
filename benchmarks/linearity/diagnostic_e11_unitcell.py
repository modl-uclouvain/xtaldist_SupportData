#!/usr/bin/env python3
"""Quick diagnostic: compare E11 chemistry-path deltas for spatial vs fixed-cell chem mode."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT.parent / 'xtaldist-dev' / 'src'

sys.path.insert(0, str(SRC))
sys.path.insert(0, str(ROOT))

import pandas as pd
import numpy as np

from pymatgen.core import Structure
from common.path_generators import build_chemistry_structure
from common.pettifor_scale import nearest_valid_substitute
from common.data_loading import load_selected_structures, row_to_structure
from common.representations import LateFusionRep
from common.delta import compute_deltas

X_VALUES = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]


def main():
    paths = pd.read_csv(ROOT / 'results' / 'e11ext_chemistry_paths.csv')
    subset = paths[paths['scope'] == 'single_element'].head(20)
    needed = subset[['split', 'row_idx']].drop_duplicates()
    heavy = load_selected_structures(needed)
    parent_dicts = {
        (row['split'], int(row['row_idx'])): row_to_structure(row).as_dict()
        for _, row in heavy.iterrows()
    }

    rep_spatial = LateFusionRep(k=40, chem_sort_mode='off', descriptor='global_mean')
    rep_fixedcell = LateFusionRep(k=40, chem_sort_fixed_cell=True, descriptor='global_mean')

    rows = []
    for _, p in subset.iterrows():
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

        for rep_name, rep in [('spatial', rep_spatial), ('fixedcell', rep_fixedcell)]:
            b0 = rep.blocks(s0)
            b1 = rep.blocks(s1)
            for x in X_VALUES:
                sx = build(x)
                if sx is None:
                    continue
                bx = rep.blocks(sx)
                deltas = compute_deltas(bx, b0, b1, x)
                row = {'path_id': pid, 'x': x, 'rep': rep_name, **deltas}
                rows.append(row)

    df = pd.DataFrame(rows)
    if len(df) == 0:
        print('No rows processed')
        return
    print(f'Processed {df.path_id.nunique()} paths, {len(df)} rows')
    blocks = [c for c in df.columns if c.startswith('delta_')]
    summary = df.groupby('rep')[blocks].agg(['mean', 'max'])
    print('\nMean/Max deltas by block and rep:')
    print(summary.to_string())


if __name__ == '__main__':
    main()
