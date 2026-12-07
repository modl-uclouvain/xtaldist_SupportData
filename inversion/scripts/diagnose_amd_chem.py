"""Diagnostic: compare cached AMD_chem target with ground truth structure's AMD_chem."""
import sys
import numpy as np
import h5py
import pandas as pd
from pathlib import Path

# Add XTALDIST to path
sys.path.insert(0, str(Path(__file__).parent / "xtaldist-dev" / "src"))
sys.path.insert(0, str(Path(__file__).parent / "common"))

from pymatgen.core import Structure, Lattice
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
from xtaldist.fusion import compute_amd_late_fusion
from xtaldist.io import structure_site_embeddings
from alexandria_dataset import load_element_embeddings

# --- Config ---
CACHE_PATH = "cache/test_full_mattervial_pca_d40_k200_klat200_compmattervial_cache.h5"
PARQUET_PATH = "data/alex_mp_20/test.parquet"
IDX = 0
K = 50
K_CACHE = 200

print("=" * 80)
print(f"DIAGNOSTIC: AMD_chem comparison for idx={IDX}")
print("=" * 80)

# --- Load element embeddings (same as pipeline) ---
print("\nLoading element embeddings (mattervial_pca, pca_dim=15)...")
_, element_dict = load_element_embeddings(embedding="mattervial_pca", pca_dim=15)
print(f"  {len(element_dict)} elements, dim={next(iter(element_dict.values())).shape[0]}")

# --- Load cached R vector ---
print(f"\nLoading cache: {CACHE_PATH}")
with h5py.File(CACHE_PATH, "r") as f:
    r_vec = f["r_vector"][IDX].astype(np.float64)
    cached_count = int(f["count"][IDX])
    cached_sg = int(f["sg"][IDX])

# Extract AMD targets (same as extract_amd_targets)
amd_geom_target_cached = r_vec[1:1+K_CACHE]
amd_chem_target_cached = r_vec[1+K_CACHE:1+2*K_CACHE]
lc_geo_cached = r_vec[0]
lc_lat_cached = r_vec[1+2*K_CACHE]

print(f"\nCached: count={cached_count}, sg={cached_sg}")
print(f"  lc_geo={lc_geo_cached:.6f}, lc_lat={lc_lat_cached:.6f}")
print(f"  AMD_geom (first 10): {np.round(amd_geom_target_cached[:10], 6)}")
print(f"  AMD_chem (first 10): {np.round(amd_chem_target_cached[:10], 6)}")
print(f"  AMD_chem (first {K}):  {np.round(amd_chem_target_cached[:K], 6)}")

# --- Load ground truth structure from parquet ---
print(f"\nLoading parquet: {PARQUET_PATH}")
df = pd.read_parquet(PARQUET_PATH)
row = df.iloc[IDX]

gt_cell = np.vstack(row["cell"]).astype(np.float64)
gt_pos = np.vstack(row["positions"]).astype(np.float64)
gt_az = [int(z) for z in row["atomic_numbers"].tolist()]
gt_struct_prim = Structure(lattice=gt_cell, species=gt_az, coords=gt_pos,
                           coords_are_cartesian=True)

print(f"\nGround truth (primitive): {len(gt_struct_prim)} atoms")
print(f"  Formula: {gt_struct_prim.formula}")
print(f"  Cell: a={gt_struct_prim.lattice.a:.4f}, b={gt_struct_prim.lattice.b:.4f}, c={gt_struct_prim.lattice.c:.4f}")
print(f"  Angles: alpha={gt_struct_prim.lattice.alpha:.2f}, beta={gt_struct_prim.lattice.beta:.2f}, gamma={gt_struct_prim.lattice.gamma:.2f}")

# --- Compute AMD_chem from primitive structure ---
print("\n--- Computing AMD_chem from PRIMITIVE structure ---")
site_emb_prim = structure_site_embeddings(gt_struct_prim, element_dict)
print(f"  Site embeddings shape: {site_emb_prim.shape}")

# With chem_multiplicity_average=True (default, matches cache)
amd_geom_prim, amd_chem_prim_avg = compute_amd_late_fusion(
    gt_struct_prim, site_emb_prim, 0.0, k=K_CACHE,
    chem_multiplicity_average=True
)
print(f"  AMD_chem (avg=True, first 10): {np.round(amd_chem_prim_avg[:10], 6)}")
print(f"  AMD_chem (avg=True, first {K}):  {np.round(amd_chem_prim_avg[:K], 6)}")
diff_avg = amd_chem_prim_avg[:K] - amd_chem_target_cached[:K]
print(f"  Diff (first {K}): {np.round(diff_avg, 6)}")
print(f"  Max abs diff: {np.max(np.abs(diff_avg)):.10f}")
print(f"  L2 diff: {np.sqrt(np.sum(diff_avg**2)):.10f}")

# With chem_multiplicity_average=False (legacy)
amd_geom_prim_nosort, amd_chem_prim_noavg = compute_amd_late_fusion(
    gt_struct_prim, site_emb_prim, 0.0, k=K_CACHE,
    chem_multiplicity_average=False
)
print(f"\n  AMD_chem (avg=False, first 10): {np.round(amd_chem_prim_noavg[:10], 6)}")
diff_noavg = amd_chem_prim_noavg[:K] - amd_chem_target_cached[:K]
print(f"  Max abs diff (avg=False): {np.max(np.abs(diff_noavg)):.10f}")

# --- Convert to conventional cell ---
print("\n--- Converting to CONVENTIONAL cell ---")
try:
    sga = SpacegroupAnalyzer(gt_struct_prim, symprec=0.1)
    gt_struct_conv = sga.get_conventional_standard_structure()
    print(f"  Conventional: {len(gt_struct_conv)} atoms, SG={sga.get_space_group_number()}")
    print(f"  Formula: {gt_struct_conv.formula}")
    print(f"  Cell: a={gt_struct_conv.lattice.a:.4f}, b={gt_struct_conv.lattice.b:.4f}, c={gt_struct_conv.lattice.c:.4f}")

    site_emb_conv = structure_site_embeddings(gt_struct_conv, element_dict)
    amd_geom_conv, amd_chem_conv_avg = compute_amd_late_fusion(
        gt_struct_conv, site_emb_conv, 0.0, k=K_CACHE,
        chem_multiplicity_average=True
    )
    print(f"  AMD_chem (conv, avg=True, first 10): {np.round(amd_chem_conv_avg[:10], 6)}")
    diff_conv = amd_chem_conv_avg[:K] - amd_chem_target_cached[:K]
    print(f"  Max abs diff (conv vs cached): {np.max(np.abs(diff_conv)):.10f}")

    # Also check geom
    lc_conv = (abs(np.linalg.det(gt_struct_conv.lattice.matrix)) / len(gt_struct_conv)) ** (1/3)
    amd_geom_conv_norm = amd_geom_conv / lc_conv
    diff_geom = amd_geom_conv_norm[:K] - amd_geom_target_cached[:K]
    print(f"  Geom max abs diff (conv vs cached): {np.max(np.abs(diff_geom)):.10f}")

except Exception as e:
    print(f"  Conventional conversion failed: {e}")

# --- Check: what does the exact solver's _score_site_emb compute? ---
print("\n--- Simulating exact solver's AMD_chem computation ---")
print("  (cKDTree-based, with shell averaging fix)")

from scipy.spatial import cKDTree

# Use the conventional structure (57 atoms, same as reconstruction)
cart = gt_struct_conv.cart_coords
cell = np.array(gt_struct_conv.lattice.matrix, dtype=float)
n_atoms = len(cart)
n_images = 3

frac_coords = cart @ np.linalg.inv(cell)
frac_coords = np.mod(frac_coords, 1.0)
cart_wrapped = frac_coords @ cell

images_spatial = []
for dx in range(-n_images, n_images + 1):
    for dy in range(-n_images, n_images + 1):
        for dz in range(-n_images, n_images + 1):
            shift = np.array([dx, dy, dz]) @ cell
            images_spatial.append(cart_wrapped + shift)
all_spatial = np.vstack(images_spatial)

tree = cKDTree(all_spatial)
neighbor_dists, idxs = tree.query(cart_wrapped, k=K + 1)
neighbor_dists = neighbor_dists[:, 1:]  # drop self
target_atom_idxs = (idxs[:, 1:] % n_atoms)

# Shell grouping (matching the fix I applied)
SHELL_TOL = 1e-3
site_shell_groups = []
for i in range(n_atoms):
    d = neighbor_dists[i]
    groups = []
    start = 0
    for s in range(1, K + 1):
        if s == K or (d[s] - d[start]) > SHELL_TOL:
            groups.append((start, s))
            start = s
    site_shell_groups.append(groups)

# Compute AMD_chem with shell averaging
emb_i = site_emb_conv[:, None, :]
emb_j = site_emb_conv[target_atom_idxs]
de = np.sqrt(np.sum((emb_i - emb_j) ** 2, axis=-1) + 1e-16)

chem_rows = np.zeros((n_atoms, K))
for i in range(n_atoms):
    for (start, end) in site_shell_groups[i]:
        chem_rows[i, start:end] = de[i, start:end].mean()

amd_chem_cKDTree_avg = chem_rows.mean(axis=0)
print(f"  AMD_chem (cKDTree, avg=True, first 10): {np.round(amd_chem_cKDTree_avg[:10], 6)}")
diff_cKDTree = amd_chem_cKDTree_avg[:K] - amd_chem_target_cached[:K]
print(f"  Max abs diff (cKDTree vs cached): {np.max(np.abs(diff_cKDTree)):.10f}")

# Without shell averaging (old behavior)
amd_chem_cKDTree_noavg = de.mean(axis=0)
diff_cKDTree_noavg = amd_chem_cKDTree_noavg[:K] - amd_chem_target_cached[:K]
print(f"  Max abs diff (cKDTree no-avg vs cached): {np.max(np.abs(diff_cKDTree_noavg)):.10f}")

# --- Check if embeddings are the same ---
print("\n--- Checking element embeddings ---")
# Check a few elements
for el in ["Tb", "Mg", "Zn"]:
    emb = element_dict[el]
    print(f"  {el}: norm={np.linalg.norm(emb):.6f}, first 5={np.round(emb[:5], 6)}")

# Check if there's a normalization difference
# Compute ratio of cached vs computed for first few shells
print("\n--- Ratio analysis ---")
for i in range(10):
    if amd_chem_prim_avg[i] > 1e-10:
        ratio = amd_chem_target_cached[i] / amd_chem_prim_avg[i]
        print(f"  Shell {i}: cached={amd_chem_target_cached[i]:.6f}, computed={amd_chem_prim_avg[i]:.6f}, ratio={ratio:.6f}")

# Check if the cached values might be normalized by lc_geo
print(f"\n  lc_geo_cached = {lc_geo_cached:.6f}")
print(f"  If cached = computed / lc_geo: first shell would be {amd_chem_prim_avg[0] / lc_geo_cached:.6f} (cached={amd_chem_target_cached[0]:.6f})")

# Check if cached values might be normalized by some other factor
# Try to find the scaling factor
ratios = amd_chem_target_cached[:K] / amd_chem_prim_avg[:K]
print(f"\n  Ratio stats: mean={np.mean(ratios):.6f}, std={np.std(ratios):.6f}, min={np.min(ratios):.6f}, max={np.max(ratios):.6f}")

# --- Check if cache was generated with a DIFFERENT embedding ---
# Try with PETTIFOR embedding (1D)
print("\n--- Trying PETTIFOR embedding (1D) ---")
from xtaldist.embeddings import load_embeddings, Embedding
pettifor_dict = load_embeddings(Embedding.PETTIFOR)
site_emb_pettifor = structure_site_embeddings(gt_struct_prim, pettifor_dict)
_, amd_chem_pettifor = compute_amd_late_fusion(gt_struct_prim, site_emb_pettifor, 0.0, k=K_CACHE)
print(f"  AMD_chem (PETTIFOR, first 10): {np.round(amd_chem_pettifor[:10], 6)}")
diff_pettifor = amd_chem_pettifor[:K] - amd_chem_target_cached[:K]
print(f"  Max abs diff (PETTIFOR vs cached): {np.max(np.abs(diff_pettifor)):.10f}")

# Try with full MATTERVIAL (no PCA)
print("\n--- Trying full MATTERVIAL embedding ---")
mattervial_dict = load_embeddings(Embedding.MATTERVIAL)
site_emb_mattervial = structure_site_embeddings(gt_struct_prim, mattervial_dict)
_, amd_chem_mattervial = compute_amd_late_fusion(gt_struct_prim, site_emb_mattervial, 0.0, k=K_CACHE)
print(f"  AMD_chem (MATTERVIAL full, first 10): {np.round(amd_chem_mattervial[:10], 6)}")
diff_mattervial = amd_chem_mattervial[:K] - amd_chem_target_cached[:K]
print(f"  Max abs diff (MATTERVIAL full vs cached): {np.max(np.abs(diff_mattervial)):.10f}")

# Try with SUBSTITUTION embedding
print("\n--- Trying SUBSTITUTION embedding ---")
subst_dict = load_embeddings(Embedding.SUBSTITUTION)
site_emb_subst = structure_site_embeddings(gt_struct_prim, subst_dict)
_, amd_chem_subst = compute_amd_late_fusion(gt_struct_prim, site_emb_subst, 0.0, k=K_CACHE)
print(f"  AMD_chem (SUBSTITUTION, first 10): {np.round(amd_chem_subst[:10], 6)}")
diff_subst = amd_chem_subst[:K] - amd_chem_target_cached[:K]
print(f"  Max abs diff (SUBSTITUTION vs cached): {np.max(np.abs(diff_subst)):.10f}")

# Try with different PCA dims
for pca_d in [3, 10, 15, 20, 50]:
    try:
        pca_dict = load_embeddings(Embedding.MATTERVIAL_PCA, pca_dim=pca_d)
        site_emb_pca = structure_site_embeddings(gt_struct_prim, pca_dict)
        _, amd_chem_pca = compute_amd_late_fusion(gt_struct_prim, site_emb_pca, 0.0, k=K_CACHE)
        diff_pca = amd_chem_pca[:K] - amd_chem_target_cached[:K]
        print(f"  PCA dim={pca_d}: max diff={np.max(np.abs(diff_pca)):.10f}, first 3={np.round(amd_chem_pca[:3], 6)}")
    except Exception as e:
        print(f"  PCA dim={pca_d}: failed ({e})")

# --- Summary ---
print("\n" + "=" * 80)
print("SUMMARY")
print("=" * 80)
print(f"  Cached AMD_chem (first 10):     {np.round(amd_chem_target_cached[:10], 6)}")
print(f"  XTALDIST prim avg=True (first 10):  {np.round(amd_chem_prim_avg[:10], 6)}")
print(f"  XTALDIST conv avg=True (first 10):  {np.round(amd_chem_conv_avg[:10], 6)}")
print(f"  cKDTree conv avg=True (first 10):   {np.round(amd_chem_cKDTree_avg[:10], 6)}")
print(f"  cKDTree conv avg=False (first 10):  {np.round(amd_chem_cKDTree_noavg[:10], 6)}")
print()
print(f"  Max diff (prim avg=True vs cached):  {np.max(np.abs(diff_avg)):.10f}")
print(f"  Max diff (conv avg=True vs cached):  {np.max(np.abs(diff_conv)):.10f}")
print(f"  Max diff (cKDTree avg=True vs cached): {np.max(np.abs(diff_cKDTree)):.10f}")
print(f"  Max diff (cKDTree avg=False vs cached): {np.max(np.abs(diff_cKDTree_noavg)):.10f}")
