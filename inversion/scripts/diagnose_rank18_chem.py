"""Diagnostic: verify chem_loss for rank 18 (TRUE) and rank 4 candidates.

Builds reconstructed structures from log coordinates, assigns species,
computes AMD_chem, and compares to cached target.
"""
import sys
import numpy as np
import h5py
import pandas as pd
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "xtaldist-dev" / "src"))
sys.path.insert(0, str(Path(__file__).parent / "common"))

from pymatgen.core import Structure, Lattice
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
from xtaldist.fusion import compute_amd_late_fusion
from xtaldist.io import structure_site_embeddings
from alexandria_dataset import load_element_embeddings

K = 50
K_CACHE = 200

# Load embeddings with pca_dim=15 (matching cache)
_, element_dict = load_element_embeddings(embedding="mattervial_pca", pca_dim=15)

# Load cached target
with h5py.File("cache/test_full_mattervial_pca_d40_k200_klat200_compmattervial_cache.h5", "r") as f:
    r_vec = f["r_vector"][0].astype(np.float64)
amd_chem_target = r_vec[1+K_CACHE:1+2*K_CACHE]
amd_geom_target = r_vec[1:1+K_CACHE]
lc_geo_cached = r_vec[0]

print(f"AMD_chem target (first 10): {np.round(amd_chem_target[:10], 6)}")

# ── Load GT structure ──
df = pd.read_parquet("data/alex_mp_20/test.parquet")
row = df.iloc[0]
gt_cell = np.vstack(row["cell"]).astype(np.float64)
gt_pos = np.vstack(row["positions"]).astype(np.float64)
gt_az = [int(z) for z in row["atomic_numbers"].tolist()]
gt_prim = Structure(lattice=gt_cell, species=gt_az, coords=gt_pos, coords_are_cartesian=True)
sga = SpacegroupAnalyzer(gt_prim, symprec=0.1)
gt_conv = sga.get_conventional_standard_structure()

print(f"\nGT conventional: {len(gt_conv)} atoms, formula={gt_conv.formula}")
gt_frac = gt_conv.frac_coords

# Compute GT AMD_chem (should match cache)
site_emb_gt = structure_site_embeddings(gt_conv, element_dict)
_, amd_chem_gt = compute_amd_late_fusion(gt_conv, site_emb_gt, 0.0, k=K_CACHE)
gt_loss = np.sum((amd_chem_gt[:K] - amd_chem_target[:K])**2)
print(f"GT AMD_chem loss: {gt_loss:.10f}  (should be ~0)")

# ── Helper to build structure from log coords ──
def build_and_score(lattice, frac_coords, species, label):
    struct = Structure(lattice, species, frac_coords)
    site_emb = structure_site_embeddings(struct, element_dict)
    _, amd_chem = compute_amd_late_fusion(struct, site_emb, 0.0, k=K_CACHE)
    loss = np.sum((amd_chem[:K] - amd_chem_target[:K])**2)
    print(f"\n{label}:")
    print(f"  chem_loss = {loss:.6f}")
    print(f"  AMD_chem (first 10): {np.round(amd_chem[:10], 6)}")
    print(f"  Diff (first 10):     {np.round(amd_chem[:10] - amd_chem_target[:10], 6)}")
    return loss, amd_chem

# ── GT geometry with swapped species ──
species_swapped = ['Mg']*6 + ['Tb']*6 + ['Zn']*45
build_and_score(gt_conv.lattice, gt_frac, species_swapped,
                "GT geometry + swapped species ['Mg','Tb','Zn','Zn','Zn']")

# ── Rank 18 structure from log ──
rank18_lattice = Lattice.from_parameters(8.694180, 8.694180, 12.733021, 90, 90, 120)
rank18_frac = np.array([
    (0.0000, 0.0000, 0.2397), (0.6667, 0.3333, 0.5730), (0.3333, 0.6667, 0.9064),
    (0.0000, 0.0000, 0.7603), (0.6667, 0.3333, 0.0936), (0.3333, 0.6667, 0.4270),
    (0.0000, 0.0000, 0.6411), (0.6667, 0.3333, 0.9744), (0.3333, 0.6667, 0.3077),
    (0.0000, 0.0000, 0.3589), (0.6667, 0.3333, 0.6923), (0.3333, 0.6667, 0.0256),
    (0.5000, 0.0000, 0.5000), (0.1667, 0.3333, 0.8333), (0.8333, 0.6667, 0.1667),
    (0.0000, 0.5000, 0.5000), (0.6667, 0.8333, 0.8333), (0.3333, 0.1667, 0.1667),
    (0.5000, 0.5000, 0.5000), (0.1667, 0.8333, 0.8333), (0.8333, 0.1667, 0.1667),
    (0.7000, 0.0000, 0.0000), (0.3667, 0.3333, 0.3333), (0.0333, 0.6667, 0.6667),
    (0.0000, 0.7000, 0.0000), (0.6667, 0.0333, 0.3333), (0.3333, 0.3667, 0.6667),
    (0.3000, 0.3000, 0.0000), (0.9667, 0.6333, 0.3333), (0.6333, 0.9667, 0.6667),
    (0.3000, 0.0000, 0.0000), (0.9667, 0.3333, 0.3333), (0.6333, 0.6667, 0.6667),
    (0.0000, 0.3000, 0.0000), (0.6667, 0.6333, 0.3333), (0.3333, 0.9667, 0.6667),
    (0.7000, 0.7000, 0.0000), (0.3667, 0.0333, 0.3333), (0.0333, 0.3667, 0.6667),
    (0.5031, 0.4969, 0.8486), (0.1698, 0.8302, 0.1820), (0.8365, 0.1635, 0.5153),
    (0.5031, 0.0063, 0.8486), (0.1698, 0.3396, 0.1820), (0.8365, 0.6729, 0.5153),
    (0.9937, 0.4969, 0.8486), (0.6604, 0.8302, 0.1820), (0.3271, 0.1635, 0.5153),
    (0.4969, 0.5031, 0.1514), (0.1635, 0.8365, 0.4847), (0.8302, 0.1698, 0.8180),
    (0.0063, 0.5031, 0.1514), (0.6729, 0.8365, 0.4847), (0.3396, 0.1698, 0.8180),
    (0.4969, 0.9937, 0.1514), (0.1635, 0.3271, 0.4847), (0.8302, 0.6604, 0.8180),
])

# Rank 18 with GT species ['Tb','Mg','Zn','Zn','Zn']
species_gt = ['Tb']*6 + ['Mg']*6 + ['Zn']*45
build_and_score(rank18_lattice, rank18_frac, species_gt,
                "Rank 18 geometry + GT species ['Tb','Mg','Zn','Zn','Zn']")

# Rank 18 with solver species ['Mg','Tb','Zn','Zn','Zn']
species_solver = ['Mg']*6 + ['Tb']*6 + ['Zn']*45
build_and_score(rank18_lattice, rank18_frac, species_solver,
                "Rank 18 geometry + solver species ['Mg','Tb','Zn','Zn','Zn']")

# ── Rank 4 structure from log (best geom, AMD_error=0.033) ──
# Rank 4 lattice: same as rank 18 (8.694180, 8.694180, 12.733021)
# Rank 4 free params: [0.1809, 0.4012, 0.3084, 0.1795, 0.0]
# Need to read rank 4 coords from the log
# From lines 128-136, rank 4 has 5 orbits, mults=[6,6,9,18,18]
# The "BEST RECONSTRUCTION" in the log (lines 963-1019) shows rank 4 coords

# Rank 4 fractional coordinates from "BEST RECONSTRUCTION" section
rank4_frac = np.array([
    (0.0000, 0.0000, 0.1809), (0.6667, 0.3333, 0.5142), (0.3333, 0.6667, 0.8476),
    (0.0000, 0.0000, 0.8191), (0.6667, 0.3333, 0.1524), (0.3333, 0.6667, 0.4858),
    (0.0000, 0.0000, 0.4012), (0.6667, 0.3333, 0.7345), (0.3333, 0.6667, 0.0679),
    (0.0000, 0.0000, 0.5988), (0.6667, 0.3333, 0.9321), (0.3333, 0.6667, 0.2655),
    (0.5000, 0.0000, 0.0000), (0.1667, 0.3333, 0.3333), (0.8333, 0.6667, 0.6667),
    (0.0000, 0.5000, 0.0000), (0.6667, 0.8333, 0.3333), (0.3333, 0.1667, 0.6667),
    (0.5000, 0.5000, 0.0000), (0.1667, 0.8333, 0.3333), (0.8333, 0.1667, 0.6667),
    (0.3084, 0.0000, 0.5000), (0.9751, 0.3333, 0.8333), (0.6417, 0.6667, 0.1667),
    (0.0000, 0.3084, 0.5000), (0.6667, 0.6417, 0.8333), (0.3333, 0.9751, 0.1667),
    (0.6916, 0.6916, 0.5000), (0.3583, 0.0249, 0.8333), (0.0249, 0.3583, 0.1667),
    (0.6916, 0.0000, 0.5000), (0.3583, 0.3333, 0.8333), (0.0249, 0.6667, 0.1667),
    (0.0000, 0.6916, 0.5000), (0.6667, 0.0249, 0.8333), (0.3333, 0.3583, 0.1667),
    (0.3084, 0.3084, 0.5000), (0.9751, 0.6417, 0.8333), (0.6417, 0.9751, 0.1667),
    (0.1795, 0.8205, 0.0000), (0.8462, 0.1538, 0.3333), (0.5129, 0.4871, 0.6667),
    (0.1795, 0.3591, 0.0000), (0.8462, 0.6924, 0.3333), (0.5129, 0.0257, 0.6667),
    (0.6409, 0.8205, 0.0000), (0.3076, 0.1538, 0.3333), (0.9743, 0.4871, 0.6667),
    (0.8205, 0.1795, 0.0000), (0.4871, 0.5129, 0.3333), (0.1538, 0.8462, 0.6667),
    (0.3591, 0.1795, 0.0000), (0.0257, 0.5129, 0.3333), (0.6924, 0.8462, 0.6667),
    (0.8205, 0.6409, 0.0000), (0.4871, 0.9743, 0.3333), (0.1538, 0.3076, 0.6667),
])

# Rank 4 solver assignment: ['Tb','Mg','Zn','Zn','Zn']
build_and_score(rank18_lattice, rank4_frac, ['Tb']*6 + ['Mg']*6 + ['Zn']*45,
                "Rank 4 geometry + solver species ['Tb','Mg','Zn','Zn','Zn']")

# Rank 4 with swapped species ['Mg','Tb','Zn','Zn','Zn']
build_and_score(rank18_lattice, rank4_frac, ['Mg']*6 + ['Tb']*6 + ['Zn']*45,
                "Rank 4 geometry + swapped species ['Mg','Tb','Zn','Zn','Zn']")

# ── Compare c-coordinate values ──
print("\n── c-coordinate comparison (sorted) ──")
gt_tb_c = sorted(gt_frac[:6, 2])
gt_mg_c = sorted(gt_frac[6:12, 2])
r18_o0_c = sorted(rank18_frac[:6, 2])
r18_o1_c = sorted(rank18_frac[6:12, 2])
r4_o0_c = sorted(rank4_frac[:6, 2])
r4_o1_c = sorted(rank4_frac[6:12, 2])
print(f"GT Tb c:   {[f'{x:.4f}' for x in gt_tb_c]}")
print(f"GT Mg c:   {[f'{x:.4f}' for x in gt_mg_c]}")
print(f"R18 o0 c:  {[f'{x:.4f}' for x in r18_o0_c]}")
print(f"R18 o1 c:  {[f'{x:.4f}' for x in r18_o1_c]}")
print(f"R4 o0 c:   {[f'{x:.4f}' for x in r4_o0_c]}")
print(f"R4 o1 c:   {[f'{x:.4f}' for x in r4_o1_c]}")

# Check orbit matching
print("\n── Orbit matching (max abs diff of sorted c-values) ──")
for label, gt_c, r_c in [
    ("GT_Tb vs R18_o0", gt_tb_c, r18_o0_c),
    ("GT_Tb vs R18_o1", gt_tb_c, r18_o1_c),
    ("GT_Mg vs R18_o0", gt_mg_c, r18_o0_c),
    ("GT_Mg vs R18_o1", gt_mg_c, r18_o1_c),
    ("GT_Tb vs R4_o0",  gt_tb_c, r4_o0_c),
    ("GT_Tb vs R4_o1",  gt_tb_c, r4_o1_c),
    ("GT_Mg vs R4_o0",  gt_mg_c, r4_o0_c),
    ("GT_Mg vs R4_o1",  gt_mg_c, r4_o1_c),
]:
    diff = np.max(np.abs(np.array(gt_c) - np.array(r_c)))
    print(f"  {label}: max_diff = {diff:.4f}")

# ── Summary ──
print("\n" + "="*80)
print("SUMMARY")
print("="*80)
print(f"  GT geom + GT species:          loss = {gt_loss:.10f}  (baseline)")
print(f"  GT geom + swapped species:     loss = {np.sum((compute_amd_late_fusion(Structure(gt_conv.lattice, species_swapped, gt_frac), structure_site_embeddings(Structure(gt_conv.lattice, species_swapped, gt_frac), element_dict), 0.0, k=K_CACHE)[1][:K] - amd_chem_target[:K])**2):.6f}")
