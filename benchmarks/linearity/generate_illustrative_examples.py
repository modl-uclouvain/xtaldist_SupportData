#!/usr/bin/env python3
"""Generate CIF files and detailed AMD vectors for three illustrative mechanisms.

Mechanism 1: Fixed-cell helps on structural paths (E9 shear, 3-atom cell)
  - e9s_016541: chemsort δ_chem=0.5, fixed-cell δ_chem=0

Mechanism 2: Fixed-cell fails on chemistry paths (E11, Ti8N5)
  - e11e_000001: chemsort δ_chem≈0, fixed-cell δ_chem=0.5

Mechanism 3: Symmetry translation break (E11, 4-atom cell)
  - e11e_005151: δ_lc_lat=0.5
"""

import sys, numpy as np, json
sys.path.insert(0, '../../src')  # xtaldist-dev/src; run from benchmarks/linearity
sys.path.insert(0, '.')

import pandas as pd
from pymatgen.core import Structure
from common.data_loading import load_selected_structures, row_to_structure
from common.path_generators import chemistry_path, strain_path
from common.pettifor_scale import nearest_valid_substitute
from common.representations import LateFusionRep
from common.delta import compute_deltas
from pathlib import Path

OUT = Path('illustrative_examples')
OUT.mkdir(exist_ok=True)

emb_kwargs = dict(embedding='MATTERVIAL_PCA', pca_dim=15,
                  embedding_composition='MATTERVIAL_NMF', nmf_dim=30)

def save_cifs(structs, prefix, out_dir):
    for x, s in structs.items():
        fname = out_dir / f"{prefix}_x{x:.1f}.cif"
        s.to(filename=str(fname))

def print_chem_vectors(rep, structs, label):
    print(f"\n--- {label} ---")
    for x in [0.0, 0.5, 1.0]:
        blocks = rep.blocks(structs[x])
        chem = blocks['chem']
        print(f"  x={x}: {np.array2string(chem, precision=4, suppress_small=True)}")
        print(f"        n_nonzero={np.sum(chem >= 1e-10)}, n_distinct={len(set(np.round(chem[chem>=1e-10], 6)))}")

# ============================================================
# Mechanism 1: Fixed-cell helps on structural paths
# e9s_016541: shear, 3 atoms, I4/mmm
# ============================================================
print("="*80)
print("MECHANISM 1: Fixed-cell helps on structural paths")
print("="*80)

e9_paths = pd.read_csv('results/e9_strain_paths.csv')
row1 = e9_paths[e9_paths['path_id']=='e9s_016541'].iloc[0]
print(f"Path: {row1['path_id']}, material: {row1['material_id']}, mode: {row1.get('mode','?')}")

# Load parent
needed = pd.DataFrame([[row1['split'], int(row1['row_idx'])]], columns=['split','row_idx'])
heavy = load_selected_structures(needed)
parent1 = row_to_structure(heavy.iloc[0])
print(f"Parent: {parent1.composition.reduced_formula}, n_atoms={len(parent1)}, sg={parent1.get_space_group_info()[0]}")
print(f"Lattice: a={parent1.lattice.a:.4f} b={parent1.lattice.b:.4f} c={parent1.lattice.c:.4f}")

# Build strain path - need to figure out how E9 builds paths
# E9 uses strain_path with mode and amplitude
# Let's check the E9 path info
print(f"Path columns: {e9_paths.columns.tolist()}")
print(f"Path row: {row1.to_dict()}")

# Build structures at x=0, 0.5, 1.0
# E9 uses strain_path(parent, mode, amplitude, x)
from common.path_generators import strain_path
mode1 = row1.get('mode', 'shear')
amplitude1 = float(row1.get('amplitude', 0.1))

structs1 = {}
for x in [0.0, 0.5, 1.0]:
    structs1[x] = strain_path(parent1, mode1, amplitude1, x)
    print(f"  x={x}: {structs1[x].composition.reduced_formula}, lattice a={structs1[x].lattice.a:.4f}")

# Save CIFs
dir1 = OUT / 'mech1_fixedcell_helps_structural'
dir1.mkdir(exist_ok=True)
save_cifs(structs1, 'e9s_016541', dir1)

# Compute AMD_chem for chemsort and fixed-cell
print("\n--- Chemsort (unrestricted) ---")
rep1_cs = LateFusionRep(k=40, chem_sort_by_embedding=True, chem_sort_fixed_cell=False, **emb_kwargs)
print_chem_vectors(rep1_cs, structs1, "Chemsort (unrestricted)")

blocks_cs = {x: rep1_cs.blocks(structs1[x]) for x in [0.0, 0.5, 1.0]}
d_cs = compute_deltas(blocks_cs[0.5], blocks_cs[0.0], blocks_cs[1.0], 0.5)
print(f"  Deltas: δ_chem={d_cs['delta_chem']:.4f}, δ_total={d_cs['delta_total']:.4f}")

print("\n--- Fixed-cell chemsort ---")
rep1_fc = LateFusionRep(k=40, chem_sort_by_embedding=True, chem_sort_fixed_cell=True, **emb_kwargs)
print_chem_vectors(rep1_fc, structs1, "Fixed-cell chemsort")

blocks_fc = {x: rep1_fc.blocks(structs1[x]) for x in [0.0, 0.5, 1.0]}
d_fc = compute_deltas(blocks_fc[0.5], blocks_fc[0.0], blocks_fc[1.0], 0.5)
print(f"  Deltas: δ_chem={d_fc['delta_chem']:.4f}, δ_total={d_fc['delta_total']:.4f}")

# Show which entries change
c0 = blocks_cs[0.0]['chem']
c1 = blocks_cs[1.0]['chem']
print(f"\n  Chemsort: entries that change sort order between x=0 and x=1:")
for i in range(len(c0)):
    if abs(c0[i] - c1[i]) > 0.001 and c0[i] > 0.01 and c1[i] > 0.01:
        print(f"    idx {i}: x=0->{c0[i]:.4f}, x=1->{c1[i]:.4f} (changed position)")

# ============================================================
# Mechanism 2: Fixed-cell fails on chemistry paths
# e11e_000001: Ti8N5, Ti->Ta
# ============================================================
print("\n\n" + "="*80)
print("MECHANISM 2: Fixed-cell fails on chemistry paths")
print("="*80)

e11_paths = pd.read_csv('results/e11ext_chemistry_paths.csv')
row2 = e11_paths[e11_paths['path_id']=='e11e_000001'].iloc[0]
needed2 = pd.DataFrame([[row2['split'], int(row2['row_idx'])]], columns=['split','row_idx'])
heavy2 = load_selected_structures(needed2)
parent2 = row_to_structure(heavy2.iloc[0])

el2, d2 = row2['primary_element'], int(row2['pettifor_distance'])
target2 = nearest_valid_substitute(el2, d2)
print(f"Substitution: {el2} -> {target2}")
print(f"Parent: {parent2.composition.reduced_formula}, n_atoms={len(parent2)}, sg={parent2.get_space_group_info()[0]}")

site_species = [str(list(site.species.keys())[0]) for site in parent2]
sub_map = {el2: target2}
site_mask = np.array([s == el2 for s in site_species], dtype=bool)

structs2 = {}
for x in [0.0, 0.5, 1.0]:
    structs2[x] = chemistry_path(parent2, sub_map, x, site_mask)
    ss = [str(list(site.species.keys())[0]) for site in structs2[x]]
    print(f"  x={x}: {structs2[x].composition.reduced_formula}")

dir2 = OUT / 'mech2_fixedcell_fails_chemistry'
dir2.mkdir(exist_ok=True)
save_cifs(structs2, 'e11e_000001', dir2)

# Compute for all three configs
for label, kwargs in [
    ("Spatial (no sort)", dict(chem_sort_by_embedding=False, chem_sort_fixed_cell=False)),
    ("Chemsort (unrestricted)", dict(chem_sort_by_embedding=True, chem_sort_fixed_cell=False)),
    ("Fixed-cell chemsort", dict(chem_sort_by_embedding=True, chem_sort_fixed_cell=True)),
]:
    rep = LateFusionRep(k=40, **kwargs, **emb_kwargs)
    print(f"\n--- {label} ---")
    for x in [0.0, 0.5, 1.0]:
        blocks = rep.blocks(structs2[x])
        chem = blocks['chem']
        print(f"  x={x}: {np.array2string(chem, precision=4, suppress_small=True)}")
        print(f"        n_nonzero={np.sum(chem >= 1e-10)}, n_distinct={len(set(np.round(chem[chem>=1e-10], 6)))}")

    blocks = {x: rep.blocks(structs2[x]) for x in [0.0, 0.5, 1.0]}
    d = compute_deltas(blocks[0.5], blocks[0.0], blocks[1.0], 0.5)
    print(f"  Deltas: δ_chem={d['delta_chem']:.4f}, δ_total={d['delta_total']:.4f}")

# ============================================================
# Mechanism 3: Symmetry translation break
# e11e_005151: Tl, 4 atoms, P4/mmm
# ============================================================
print("\n\n" + "="*80)
print("MECHANISM 3: Symmetry translation break")
print("="*80)

row3 = e11_paths[e11_paths['path_id']=='e11e_005151'].iloc[0]
needed3 = pd.DataFrame([[row3['split'], int(row3['row_idx'])]], columns=['split','row_idx'])
heavy3 = load_selected_structures(needed3)
parent3 = row_to_structure(heavy3.iloc[0])

el3, d3 = row3['primary_element'], int(row3['pettifor_distance'])
target3 = nearest_valid_substitute(el3, d3)
print(f"Substitution: {el3} -> {target3}")
print(f"Parent: {parent3.composition.reduced_formula}, n_atoms={len(parent3)}, sg={parent3.get_space_group_info()[0]}")
print(f"Lattice: a={parent3.lattice.a:.4f} b={parent3.lattice.b:.4f} c={parent3.lattice.c:.4f}")

# Show structure details
print(f"\nParent structure:")
for i, site in enumerate(parent3):
    print(f"  site {i}: {site.species}, frac={site.frac_coords}, label={site.label}")

site_species3 = [str(list(site.species.keys())[0]) for site in parent3]
sub_map3 = {el3: target3}
site_mask3 = np.array([s == el3 for s in site_species3], dtype=bool)

structs3 = {}
for x in [0.0, 0.5, 1.0]:
    structs3[x] = chemistry_path(parent3, sub_map3, x, site_mask3)
    print(f"\nx={x}: {structs3[x].composition.reduced_formula}")
    for i, site in enumerate(structs3[x]):
        print(f"  site {i}: {dict(site.species)}, frac={site.frac_coords}")

dir3 = OUT / 'mech3_symmetry_break'
dir3.mkdir(exist_ok=True)
save_cifs(structs3, 'e11e_005151', dir3)

# Compute all blocks
rep3 = LateFusionRep(k=40, chem_sort_by_embedding=False, chem_sort_fixed_cell=False, **emb_kwargs)
print(f"\n--- Spatial (no sort) ---")
for x in [0.0, 0.5, 1.0]:
    blocks = rep3.blocks(structs3[x])
    print(f"  x={x}:")
    for name in ['lc_geo', 'geo_shape', 'chem', 'lc_lat', 'lat_shape', 'lc_ratio', 'composition']:
        v = blocks[name]
        print(f"    {name:15s}: {np.array2string(v, precision=4, suppress_small=True)}")

blocks3 = {x: rep3.blocks(structs3[x]) for x in [0.0, 0.5, 1.0]}
d3_res = compute_deltas(blocks3[0.5], blocks3[0.0], blocks3[1.0], 0.5)
print(f"\n  Deltas:")
for k, v in sorted(d3_res.items()):
    print(f"    {k:25s}: {v:.6f}")

# Also show the primitive lattice for each
from xtaldist.lattice import primitive_lattice, lattice_amd
print(f"\n--- Primitive lattice analysis ---")
for x in [0.0, 0.5, 1.0]:
    s = structs3[x]
    try:
        prim = primitive_lattice(s)
        lat_amd = lattice_amd(s, k=10)
        print(f"  x={x}: prim_lattice a={prim.a:.4f} b={prim.b:.4f} c={prim.c:.4f}, lat_amd[:5]={np.array2string(lat_amd[:5], precision=4)}")
    except Exception as e:
        print(f"  x={x}: ERROR: {e}")

print("\n\nDone! CIFs saved in illustrative_examples/")
