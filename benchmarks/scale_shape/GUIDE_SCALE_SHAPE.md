# E3: Scale-Shape Crystallographic Discrimination

## Overview

Experiment E3 evaluates which characteristic-length normalisation best preserves
crystallographic structure in AMD space: `a0` (nearest-neighbour distance) or
`Lc = (V/n)^(1/3)` (mean spacing from volume per atom).  The experiment isolates
the 15 most populated space groups in MP-20, computes raw geometric AMDs with
`w_chem=0`, constructs `a0`- and `Lc`-normalised distance matrices (L-infinity
norm), and reports cluster purity, global silhouette, intra/inter distance
ratio, and UMAP projections.

## Directory layout

```
benchmarks/scale_shape/
  GUIDE_SCALE_SHAPE.md                     ← this file
  task1_mp20_cohort/                       ← MP-20 top-15-space-group cohort
    mp20_metadata_top15_sg.csv
    mp20_amd_embeddings_top15_sg.csv
    mp20_full_top15_sg.csv
  task2_scale_shape_metrics/               ← analysis pipeline
    extract_a0_Lc.py                       ← A4: compute a0 and Lc
    compute_distance_matrices.py           ← A5: normalise + L∞ distance matrices
    compute_metrics.py                     ← A6+A7+A8: purity, silhouette, ratio
    plot_umaps.py                          ← A9: UMAP projections
    results/
      mp20_E3_scalars.csv
      mp20_E3_D_a0.npy / mp20_E3_D_Lc.npy  (or .npy.zst)
      mp20_E3_distance_order.csv
      a6_cluster_purity.csv
      a7_global_silhouette.csv
      a8_intra_inter_ratio.csv
      umaps/
        fig_e3_umap_a0.{pdf,png,html}
        fig_e3_umap_lc.{pdf,png,html}
        fig_e3_umap_a0_coordinates.csv
        fig_e3_umap_lc_coordinates.csv
```

## Pipeline

```bash
# 1. Extract characteristic lengths
python benchmarks/scale_shape/task2_scale_shape_metrics/extract_a0_Lc.py

# 2. Compute normalised distance matrices
python benchmarks/scale_shape/task2_scale_shape_metrics/compute_distance_matrices.py

# 3. Compute metrics (purity, silhouette, intra/inter ratio)
python benchmarks/scale_shape/task2_scale_shape_metrics/compute_metrics.py

# 4. Generate UMAP projections
python benchmarks/scale_shape/task2_scale_shape_metrics/plot_umaps.py
```

All scripts accept `--cohort-dir`, `--results-dir`, and `--output-dir` flags
to override default paths.

## Results summary

| Metric                     | a0     | Lc     |
|----------------------------|--------|--------|
| Cluster purity (k=10)      | 0.757  | 0.781  |
| Cluster purity (k=20)      | 0.710  | 0.736  |
| Cluster purity (k=50)      | 0.641  | 0.667  |
| Global silhouette           | -0.092 | -0.006 |
| Intra/inter distance ratio  | 0.719  | 0.689  |

Lc consistently outperforms a0 on cluster purity and silhouette, confirming
that the characteristic length `(V/n)^(1/3)` preserves the crystallographic
skeleton better than the nearest-neighbour distance.

## Paper reference

`Paper/paper_v3.tex`, Section `sec:scale_shape` (experiment E3).
