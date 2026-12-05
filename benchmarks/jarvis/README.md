# JARVIS Evaluation Benchmark

This benchmark evaluates the quality of XTALDIST embeddings on the JARVIS DFT 3D dataset with 29 materials properties.

## Overview

The JARVIS evaluation measures how well distance metrics in embedding space correlate with actual property differences. It computes:

- **UMAP visualizations** - Colored by each of 29 properties
- **KNN regression error** - Local predictability of properties
- **Neighborhood variance** - Local spread of property values
- **Moran's I** - Spatial autocorrelation of properties in embedding space
- **Hubness skewness** - Detection of hub structures in high-dimensional space
- **Cluster purity** - Separation of crystal systems in embedding space

## Files

- `jarvis_evaluation.py` - Main evaluation script
- `precompute_gnn_embeddings.py` - Precompute GNN node embeddings
- `combine_gnn_embeddings.py` - Combine ML39 and ORB embeddings
- `run_jarvis_eval.sh` - SLURM script for running evaluation
- `run_precompute_gnn.sh` - SLURM script for precomputing GNN embeddings

## Requirements

Install XTALDIST with evaluation dependencies:

```bash
pip install xtaldist[evaluation,umap]
```

Additional requirements:
- JARVIS DFT 3D dataset (structures CSV)
- MatterVial features for JARVIS structures
- Elemental embeddings (from elemental_embeddings_pipeline)

## Data Preparation

### 1. Download JARVIS Data

You need:
- `jarvis_dft_3d_with_structures.csv` - JARVIS structures with properties
- `jarvis_dft_3d_mattervial_features.csv` - Precomputed MatterVial features

### 2. Precompute GNN Embeddings (Optional but Recommended)

Precompute GNN node embeddings to avoid running live inference during evaluation:

```bash
python precompute_gnn_embeddings.py \
    --jarvis-structures /path/to/jarvis_dft_3d_with_structures.csv \
    --jarvis-features /path/to/jarvis_dft_3d_mattervial_features.csv \
    --output-dir ./gnn_embeddings \
    --models ml39
```

For ORB embeddings:
```bash
python precompute_gnn_embeddings.py \
    --jarvis-structures /path/to/jarvis_dft_3d_with_structures.csv \
    --jarvis-features /path/to/jarvis_dft_3d_mattervial_features.csv \
    --output-dir ./gnn_embeddings \
    --models orb
```

### 3. Combine ML39 and ORB Embeddings (Optional)

For full 832-dimensional embeddings:

```bash
python combine_gnn_embeddings.py \
    --ml39-path ./gnn_embeddings/gnn_embeddings_ml39.h5 \
    --orb-path ./gnn_embeddings/gnn_embeddings_orb.h5 \
    --output-path ./gnn_embeddings/gnn_embeddings_full.h5
```

## Running Evaluation

### Single Fusion Mode

Evaluate a specific fusion mode:

```bash
python jarvis_evaluation.py \
    --jarvis-structures /path/to/jarvis_dft_3d_with_structures.csv \
    --jarvis-features /path/to/jarvis_dft_3d_mattervial_features.csv \
    --static-embeddings-dir /path/to/elemental_embeddings \
    --output-dir ./results \
    --fusion-mode early_fusion \
    --gnn-embeddings-path ./gnn_embeddings/gnn_embeddings_ml39.h5 \
    --w-chem-values 0.0 0.1 0.25 0.5 0.75 1.0 \
    --k-nn 2 5 10 20
```

### Available Fusion Modes

- `early_fusion` - Concatenate geometry and chemistry before AMD
- `late_fusion` - Compute AMD separately for geometry and chemistry, then combine
- `cross_term` - Include cross-terms between geometry and chemistry
- `matrix_fingerprint` - Use matrix fingerprint representation
- `gnn_chamfer` - Pure Chamfer distance on GNN embeddings (no xtaldist)
- `mattervial_features` - Euclidean distance on raw MatterVial features

### Test Mode

Run on a small subset for testing:

```bash
python jarvis_evaluation.py \
    --jarvis-structures /path/to/jarvis_dft_3d_with_structures.csv \
    --jarvis-features /path/to/jarvis_dft_3d_mattervial_features.csv \
    --static-embeddings-dir /path/to/elemental_embeddings \
    --output-dir ./results_test \
    --fusion-mode early_fusion \
    --test \
    --n-test 1000
```

### SLURM Cluster

Submit to a SLURM cluster:

```bash
sbatch run_jarvis_eval.sh
```

Edit `run_jarvis_eval.sh` to set paths and parameters:
```bash
# Required: Set these paths
JARVIS_STRUCTURES="/path/to/jarvis_dft_3d_with_structures.csv"
JARVIS_FEATURES="/path/to/jarvis_dft_3d_mattervial_features.csv"
STATIC_EMBEDDINGS="/path/to/elemental_embeddings"
OUTPUT_DIR="./results"

# Optional: GNN embeddings
GNN_EMBEDDINGS="./gnn_embeddings/gnn_embeddings_full.h5"

# Fusion mode to evaluate
FUSION_MODE="early_fusion"
```

## Output Structure

Results are organized as:

```
results/
├── distance_matrices/
│   ├── early_fusion/
│   │   ├── xtaldist_hull_early_fusion_w0.00.h5
│   │   ├── xtaldist_global_early_fusion_w0.00.h5
│   │   └── ...
│   ├── late_fusion/
│   ├── cross_term/
│   └── matrix_fingerprint/
├── umap_plots/
│   ├── early_fusion/
│   │   ├── formation_energy_peratom/
│   │   │   └── xtaldist_hull_early_fusion_w0.00.png
│   │   └── ...
│   └── ...
└── metrics/
    └── summary_metrics_early_fusion.csv
```

## Interpreting Results

### Summary Metrics CSV

The `summary_metrics_*.csv` files contain:

| Column | Description |
|--------|-------------|
| `metric` | Distance metric name |
| `property` | JARVIS property name |
| `k` | Number of nearest neighbors |
| `mae` | Mean absolute error (KNN regression) |
| `rmse` | Root mean squared error (KNN regression) |
| `neighborhood_variance` | Average variance in k-NN neighborhoods |
| `moran_i` | Moran's I spatial autocorrelation |
| `moran_p` | P-value for Moran's I |
| `hubness_skewness` | Skewness of k-occurrence distribution |
| `cluster_purity` | KNN purity for crystal systems |

### Lower is Better

- **MAE, RMSE** - Lower prediction error indicates better local consistency
- **Neighborhood variance** - Lower variance means similar structures have similar properties

### Higher is Better

- **Moran's I** - Values closer to 1 indicate strong spatial autocorrelation (good)
- **Cluster purity** - Higher purity means better separation of crystal systems

### Context Matters

- **Hubness skewness** - High values indicate "hub" structures; interpret with caution
- **P-values** - Significance test for Moran's I (< 0.05 typically considered significant)

## 29 JARVIS Properties Evaluated

1. `p-powerfact` - P-type power factor
2. `formation_energy_peratom` - Formation energy per atom
3. `optb88vdw_bandgap` - Band gap (OptB88vdW functional)
4. `optb88vdw_total_energy` - Total energy (OptB88vdW)
5. `ehull` - Energy above convex hull (stability)
6. `mbj_bandgap` - Band gap (modified Becke-Johnson)
7. `bulk_modulus_kv` - Bulk modulus (Voigt average)
8. `shear_modulus_gv` - Shear modulus (Voigt average)
9. `magmom_oszicar` - Magnetic moment
10. `slme` - Spectroscopic limited maximum efficiency
11. `spillage` - Spillage factor
12. `kpoint_length_unit` - K-point density
13. `encut` - Plane-wave energy cutoff
14. `epsx`, `epsy`, `epsz` - Dielectric constants
15. `mepsx`, `mepsy`, `mepsz` - Ionic dielectric constants
16. `dfpt_piezo_max_dielectric` - Maximum piezoelectric dielectric constant
17. `dfpt_piezo_max_dij` - Maximum piezoelectric coefficient
18. `dfpt_piezo_max_eij` - Maximum piezoelectric strain
19. `exfoliation_energy` - Exfoliation energy
20. `max_efg` - Maximum electric field gradient
21. `avg_elec_mass` - Average electron effective mass
22. `avg_hole_mass` - Average hole effective mass
23. `n-Seebeck` - N-type Seebeck coefficient
24. `n-powerfact` - N-type power factor
25. `p-Seebeck` - P-type Seebeck coefficient

## Citation

If you use this benchmark in your research, please cite:

- The JARVIS dataset: [Choudhary et al., npj Computational Materials 2020]
- XTALDIST: [Your citation here]
