# E6: ElMD Composition-Only Baseline

## Overview

The Element Mover's Distance (ElMD) is an independent composition-only metric
based on the modified Pettifor scale and earth-mover's distance.  This
directory contains the reproducibility materials and results for adding ElMD
as a baseline in the E6 JARVIS-DFT property-locality benchmark.

All calculations use the canonical locked, stratified 10,000-structure
JARVIS-DFT subset so results are directly comparable with the existing E6
descriptor baselines.

## Directory layout

```
benchmarks/jarvis/elmd_baseline/
  Jarvis_dataset                           ← locked 10K JID list (JSON)
  subset_compositions.csv                  ← jid, formula for the 10K subset
  locked_10k_properties.csv                ← 29-property table for the subset
  jarvis_10k_elmd_labels.csv               ← formula labels for matrix rows
  get_subset_formulas.py                   ← C2: extract formulas for locked JIDs
  compute_elmd_matrix.py                   ← C3: 10K×10K ElMD distance matrix
  property_regression.py                   ← C4: KNN regression (k=10) for 29 properties
  global_monotonicity.py                   ← C5: Spearman correlation per property
  compute_summary.py                       ← C6: mean nMAE + LaTeX table row
  results/
    jarvis_10k_elmd_dist_matrix.npy         ← 10K×10K ElMD distance matrix
    jarvis_10k_elmd_dist_matrix_labels.csv   ← row/column order
    e6_ElMD_mae_per_property.csv
    e6_ElMD_nmae_per_property.csv
    e6_ElMD_spearman_per_property.csv
    e6_ElMD_mean_nmae.csv
    e6_ElMD_table_row.txt
```

## Pipeline

```bash
# 1. Extract formulas for the locked 10K subset
python benchmarks/jarvis/elmd_baseline/get_subset_formulas.py \
    --jarvis-csv /path/to/jarvis_dft_3d_with_structures.csv

# 2. Compute the 10K×10K ElMD distance matrix (slow; supports resume)
python benchmarks/jarvis/elmd_baseline/compute_elmd_matrix.py

# 3. Run KNN regression (k=10) for 29 properties
python benchmarks/jarvis/elmd_baseline/property_regression.py

# 4. Run global monotonicity (Spearman)
python benchmarks/jarvis/elmd_baseline/global_monotonicity.py

# 5. Compute mean nMAE and generate LaTeX table row
python benchmarks/jarvis/elmd_baseline/compute_summary.py
```

## Results

- **Mean nMAE = 0.464** across 29 JARVIS-DFT properties (KNN k=10)
- ElMD metric: `mod_petti` (modified Pettifor scale), normalised
- Per-property nMAE ranges from 0.101 (dfpt_piezo_max_dielectric_ionic) to 0.713 (spillage)
- Spearman correlations are weak (most |ρ| < 0.05), confirming ElMD captures
  composition similarity but not structural locality

## Paper reference

`Paper/paper_v3.tex`, Section `sec:jarvis` (experiment E6), Table `tab:e6_baselines`.
