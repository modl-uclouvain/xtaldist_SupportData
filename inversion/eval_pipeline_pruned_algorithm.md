# Pruned Pipeline Algorithm (`eval_pipeline_pruned.py`)

## Overview

The pruned pipeline is a 4-stage architecture for crystal structure prediction that addresses the combinatorial explosion problem of the original `eval_pipeline.py`. The original pipeline generates up to 750 candidate hypotheses and evaluates all of them through the expensive 3D geometry optimization (~30s per candidate). The pruned pipeline uses **lattice pruning**, **dynamic Wyckoff budgeting**, and **calibrated joint log-likelihood ranking** to reduce the number of candidates sent to 3D reconstruction from 750 to just 3.

### Architecture Summary

```
Input: r_vector (1D invariant AMD fingerprint)
  │
  ▼
Stage 1: N/SG Prediction + Lattice Pruning
  • Predict top-5 N × top-5 SG = 25 (N, SG) pairs
  • Run Stage 1 lattice optimization once per unique SG (5 calls)
  • Prune pairs with lattice AMD L-inf error > threshold (0.05)
  • Output: 1–15 surviving (N, SG) pairs with dynamic Wyckoff budgets
  │
  ▼
Stage 2: Dynamic Wyckoff Enumeration
  • For each surviving pair, enumerate all valid Wyckoff combinations
  • Score with WyckoffRanker model
  • Keep top-K per pair, where K = base(30) + N × multiplier(10), capped at 300
  • Output: ~500–2000 ranked Wyckoff candidates
  │
  ▼
Stage 3: Transport + Calibrated Joint Log-Likelihood
  • Run TransportModel on all candidates to predict element placements
  • Compute calibrated joint score:
      log P(Cand) = log P(N) + log P(SG) + log P(W|N,SG) + log P(Chem|W)
  • Sort all candidates globally by joint score (descending)
  • Output: globally ranked candidate list
  │
  ▼
Stage 4: 3D Reconstruction (top-K)
  • Take top-3 candidates by joint score
  • For each: run Stage 2 Wyckoff parameter optimization (basin hopping)
  • Build full 3D crystal structure, compute geometric AMD error
  • Return candidate with lowest final AMD error
  • Output: reconstructed crystal structure
```

---

## Data Flow: The `r_vector`

The entire pipeline is driven by a single 1D invariant representation vector (`r_vector`) stored in the HDF5 cache. The vector is structured as:

| Component | Index Range | Size | Description |
|-----------|-------------|------|-------------|
| `lc_geo` | `[0]` | 1 | Characteristic length for geometry: `(V/N)^(1/3)` |
| `geo_shape` | `[1:1+k]` | 200 | Geometric AMD (normalized by `lc_geo`) |
| `chem_embedding_dists` | `[1+k:1+2k]` | 200 | Chemical AMD (element-weighted distances) |
| `lc_lat` | `[1+2k]` | 1 | Characteristic length for lattice: `V_prim^(1/3)` |
| `lat_shape` | `[1+2k+1:1+2k+1+k_lat]` | 200 | Lattice AMD (normalized by `lc_lat`) |
| `composition_descriptor` | `[1+2k+1+k_lat:...]` | D | Composition embedding (e.g., PCA d=40) |
| `gaussian_descriptors` | `[...]` | G | Gaussian-smoothed Pettifor embeddings |

The function `extract_amd_targets()` (line 162) parses this vector to extract:
- **`amd_geom_target`**: The 200-element geometric AMD fingerprint (target for Stage 4)
- **`amd_lat_target`**: The 200-element lattice AMD fingerprint (target for Stage 1)
- **`prim_vol`**: The exact primitive cell volume, recovered as `lc_lat^3`
- **`lc_lat`**: The lattice characteristic length

---

## Stage 1: N/SG Prediction + Lattice Pruning

### 1.1 N/SG Prediction

The `phase1_nsg()` function (imported from `eval_pipeline.py`) feeds the `r_vector` and recovered lattice parameters through the trained `NSGModel` to predict:

- **Top-5 N values** (number of atoms in primitive cell): `top_n[0..4]`
- **Top-5 SG values** (space group numbers): `top_sg[0..4]`
- **Probability distributions**: `nsg_outputs["n_probs"]` and `nsg_outputs["sg_probs"]`

This produces 25 (N, SG) pairs as the initial hypothesis space.

### 1.2 Lattice Optimization for Pruning

**Key insight**: The lattice AMD error is **volume-invariant** for a given space group. Because the lattice AMD is normalized by the characteristic length `lc = |det(prim)|^(1/3)`, scaling the volume simply rescales both the AMD and the normalization factor equally. This means we only need to run lattice optimization **once per unique SG** (at most 5 calls), not once per (N, SG) pair (25 calls) — a 5× speedup.

The function `compute_lattice_amd_error()` (line 60) performs:

1. **Determine free parameters**: Based on the SG's crystal system:
   - Cubic (SG 195–230, P): 0 free params — lattice is fully determined by volume
   - Tetragonal (SG 75–142): 1 free param — `c/a` ratio
   - Hexagonal/Trigonal (SG 143–194): 1 free param — `c/a` ratio
   - Orthorhombic (SG 16–74): 2 free params — `b/a`, `c/a` ratios
   - Monoclinic (SG 3–15): 3 free params — `b/a`, `c/a`, `beta` angle
   - Triclinic (SG 1–2): 5 free params — `b/a`, `c/a`, `alpha`, `beta`, `gamma`

2. **Grid search** (coarser than `reconstruct_optimize.py` for speed):
   - 1 free param: 100-point linear grid + L-BFGS-B polish (50 iterations)
   - 2 free params: 30×30 grid + L-BFGS-B polish (100 iterations)
   - 3+ free params: 200 random samples + L-BFGS-B polish (200 iterations)

3. **Objective function**: For each set of free parameters:
   - Build standard-setting lattice parameters via `standard_lattice_params(sg, volume, free_params)`
   - Convert to a 3×3 cell matrix via `lattice_params_to_cell()`
   - Extract the primitive cell using algebraic centering transformations via `get_primitive_cell_from_conventional(sg, cell)`
   - Compute the lattice AMD: `lattice_amd(prim, k=200)` using XTALDIST
   - Normalize by characteristic length: `amd_norm = amd / lc`
   - Loss = L2 distance: `sum((amd_norm - amd_lat_target)^2)`

4. **Error metric**: After optimization, compute the L-infinity distance:
   ```
   error = max(|amd_norm - amd_lat_target|)
   ```

5. **Axis standardization**: After optimization, align axes with ITC conventions:
   - Orthorhombic: sort `a ≤ b ≤ c`
   - Monoclinic: ensure `a ≤ c` (unique axis is `b`)

### 1.3 Pruning Logic

A pair survives pruning if `lat_error < lattice_threshold` (default 0.05). The threshold is strict — only space groups that can produce a lattice shape matching the target AMD spectrum survive. This typically eliminates 40–60% of pairs.

For each surviving pair, a **dynamic Wyckoff budget** is computed:
```
budget = min(max_budget, base_budget + N × multiplier)
       = min(300, 30 + N × 10)
```

Examples:
- N=2: budget = 50
- N=8: budget = 110
- N=12: budget = 150
- N=20: budget = 230
- N=27: budget = 300 (capped)

This ensures that larger structures (which have more possible Wyckoff combinations) get a deeper search budget, addressing the "missing 31" problem where the true Wyckoff was never enumerated for high-N structures.

### 1.4 Volume Recovery

The primitive cell volume is recovered exactly from the `r_vector`:
```
lc_lat = r_vec_raw[1 + 2*k]       # k=200, so index 401
prim_vol = lc_lat^3
```

For centered space groups, the conventional volume is:
```
conv_volume = prim_vol × centering_factor
```

Where `centering_factor` is 1 (P), 2 (I, C, A, B, R), or 4 (F).

---

## Stage 2: Dynamic Wyckoff Enumeration

### 2.1 Enumeration

The function `phase2_wyckoff_pruned()` (line 178) iterates over surviving (N, SG, budget) pairs:

1. **Enumerate all valid Wyckoff combinations** for (N, SG) using `enumerate_wyckoff_candidates()`:
   - Finds all ways to distribute N atoms across the 27 Wyckoff position types for the given SG
   - Respects multiplicity constraints (sum of `orbit_count × multiplicity = N × centering`)
   - Timeout of 30 seconds per pair
   - Maximum 50,000 raw candidates

2. **Score with WyckoffRanker**: The trained `WyckoffRanker` model evaluates each candidate:
   - Input: `r_vector`, `lattice_params`, `N`, `SG`, `wyckoff_histogram` (27-dim vector)
   - Output: scalar score (higher = more likely)
   - Batched in chunks of 4096 for GPU efficiency

3. **Keep top-K per pair**: Sort by score (descending), keep top `budget` candidates.

### 2.2 Candidate Data Structure

Each candidate is a dictionary:
```python
{
    "n": int,                    # Number of atoms in primitive cell
    "sg": int,                   # Space group number
    "wyckoff_hist": np.ndarray,  # 27-dim histogram of Wyckoff orbit counts
    "score": float,              # Raw WyckoffRanker score
    "rank_in_pair": int,         # Rank within this (N, SG) pair
}
```

---

## Stage 3: Calibrated Joint Log-Likelihood

### 3.1 Motivation

The original `eval_pipeline.py` used a naive joint score that added raw WyckoffRanker scores directly to log-probabilities from the N/SG and Transport models. This created a **scaling mismatch**: raw Wyckoff scores are unnormalized and can overpower or be overpowered by the other terms.

The pruned pipeline introduces **Wyckoff score calibration** via log-softmax within each (N, SG) pair, converting the raw scores into proper localized log-probabilities.

### 3.2 The Joint Score Equation

The calibrated joint log-likelihood follows the chain rule of probability:

$$\log P(\text{Cand}) = \log P(N) + \log P(SG) + \log P(W \mid N, SG) + \log P(\text{Chem} \mid W)$$

Each term:

| Term | Source | Computation |
|------|--------|-------------|
| `log P(N)` | NSGModel | `log(nsg_outputs["n_probs"][i] + 1e-12)` |
| `log P(SG)` | NSGModel | `log(nsg_outputs["sg_probs"][j] + 1e-12)` |
| `log P(W\|N,SG)` | WyckoffRanker | **Calibrated log-softmax** (see below) |
| `log P(Chem\|W)` | TransportModel | **Sum of per-site log-softmax at argmax** (see below) |

### 3.3 Wyckoff Score Calibration

For each (N, SG) pair, the raw WyckoffRanker scores `{S_i}` are converted to log-probabilities via temperature-scaled log-softmax:

$$\log P(W_i \mid N, SG) = \log \left( \frac{\exp(S_i / \tau)}{\sum_{j} \exp(S_j / \tau)} \right)$$

Where:
- `τ` (temperature, default 1.0) controls the sharpness of the distribution
- The sum is over all candidates generated for that specific (N, SG) pair
- Lower τ → sharper distribution (more confident ranking)
- Higher τ → flatter distribution (more uniform ranking)

**Implementation** (lines 274–283):
```python
scaled = scores / wyckoff_temp
scaled = scaled - scaled.max()  # numerical stability
log_softmax = scaled - np.log(np.exp(scaled).sum())
```

This ensures the Wyckoff term is on the same logarithmic scale as the N/SG and Transport terms.

### 3.4 Transport Log-Probability

The TransportModel predicts element placement at each Wyckoff site. For each active site (where `row_marginals > 1e-8`), the model outputs a 89-dimensional logit vector (one per element).

The transport log-probability is computed as the **sum** (not mean) of per-site log-softmax values at the argmax element:

$$\log P(\text{Chem} \mid W) = \sum_{\text{active site } s} \log \text{softmax}(\text{logits}_s)_{\arg\max}$$

**Why sum, not mean**: If site assignments are independent, the joint probability is the product of individual probabilities. In log space, products become sums. Using `np.mean` would artificially flatten the score for candidates with more active sites — a candidate placing 1 element at 80% confidence would score higher than one correctly placing 10 elements at 90% confidence. The sum ensures the score scales correctly with structural complexity.

**Implementation** (lines 296–300):
```python
active_logits = transport_logits[active]  # (n_active, 89)
log_softmax_t = active_logits - active_logits.max(axis=1, keepdims=True)
log_softmax_t = log_softmax_t - np.log(np.exp(log_softmax_t).sum(axis=1, keepdims=True))
transport_logp = float(np.sum(log_softmax_t.max(axis=1)))
```

### 3.5 Global Ranking

All candidates across all surviving pairs are sorted globally by `joint_score` in descending order. The rank of the true candidate (matching N, SG, and Wyckoff histogram) is tracked, along with the rank of the true (N, SG) pair (ignoring Wyckoff).

---

## Stage 4: 3D Reconstruction

### 4.1 Candidate Selection

Only the top-K candidates (default K=3) by joint score are selected for 3D reconstruction. This is the key efficiency gain — instead of running expensive geometry optimization on 750 candidates, we run it on only 3.

### 4.2 Reconstruction Process

For each selected candidate, `reconstruct_candidate()` (line 312) performs:

1. **Build orbit specs**: `build_orbit_specs(sg, wyckoff_hist, transport_matrix, num_elements)`
   - Converts the 27-dim Wyckoff histogram + transport matrix into a list of orbit specifications
   - Each orbit spec contains: Wyckoff letter, multiplicity, dominant element, composition

2. **Stage 2 Wyckoff optimization**: `optimize_wyckoff_params(sg, lat_params, orbit_specs, amd_geom_target, k=50)`
   - Optimizes free Wyckoff parameters (e.g., `x`, `y`, `z` in positions like `(x, 0, 1/4)`)
   - Objective: match the geometric AMD of the built structure to `amd_geom_target`
   - Uses random sampling + L-BFGS-B optimization (200 random restarts, 5 polish restarts)
   - AMD computed with `k=50` shells (faster than the full 200)

3. **Build final structure**: `build_conventional_structure(sg, lat_params, orbit_specs, free_values)`
   - Applies space group symmetry operations to generate all atomic positions
   - Produces a pymatgen `Structure` object in the conventional setting

4. **Compute AMD error**:
   - Convert to primitive cell via `SpacegroupAnalyzer`
   - Compute normalized geometric AMD: `fast_amd_normalized(cart_coords, cell, k=50)`
   - Error = L-infinity distance: `max(|amd_final - amd_geom_target[:50]|)`
   - **Critical**: The target is truncated to `[:k]` (50 elements) to match the local evaluation shell count, preventing a shape mismatch with the 200-element target vector.

### 4.3 Best Candidate Selection

Among the K reconstructed candidates, the one with the **lowest geometric AMD error** is selected as the final prediction. The AMD error of the true candidate (if it was in the top-K) is also tracked for comparison.

---

## Lattice Parameter Construction

The `standard_lattice_params()` function (imported from `reconstruct_optimize.py`) constructs the full 6-parameter lattice `[a, b, c, α, β, γ]` from the volume and free parameters, based on the crystal system:

| Crystal System | Free Params | Construction |
|----------------|-------------|--------------|
| Cubic | `[]` | `a = b = c = V^(1/3)`, all angles 90° |
| Tetragonal | `[c/a]` | `a = (V/(c/a))^(1/3)`, `c = a × (c/a)`, angles 90° |
| Hexagonal | `[c/a]` | `a = (V/(c/a))^(1/3)`, `c = a × (c/a)`, γ=120° |
| Orthorhombic | `[b/a, c/a]` | `a = (V/(b/a × c/a))^(1/3)`, `b = a × b/a`, `c = a × c/a` |
| Monoclinic | `[b/a, c/a, β]` | `a = (V/(b/a × c/a × sin(β)))^(1/3)`, unique axis b |
| Triclinic | `[b/a, c/a, α, β, γ]` | Full system, all angles free |

---

## Primitive Cell Extraction

The `get_primitive_cell_from_conventional()` function (imported from `reconstruct_optimize.py`) uses **exact algebraic transformations** based on the space group centering type:

| Centering | Symbol | Transformation Matrix |
|-----------|--------|----------------------|
| Primitive | P | Identity (3×3) |
| Body-centered | I | `[[-½, ½, ½], [½, -½, ½], [½, ½, -½]]` |
| Face-centered | F | `[[0, ½, ½], [½, 0, ½], [½, ½, 0]]` |
| C-centered | C | `[[½, ½, 0], [-½, ½, 0], [0, 0, 1]]` |
| A-centered | A | `[[1, 0, 0], [0, ½, ½], [0, -½, ½]]` |
| B-centered | B | `[[½, 0, ½], [0, 1, 0], [-½, 0, ½]]` |
| Rhombohedral | R | `[[⅔, ⅓, ⅓], [-⅓, ⅓, ⅓], [-⅓, -⅔, ⅓]]` |

The primitive cell matrix is `T @ conv_cell`, followed by Niggli reduction for standard form matching.

---

## Reporting and Statistics

### Per-Sample Records

Each sample records:
- Ground truth: `true_n`, `true_sg`
- Stage 1: `n_top1`, `sg_top1`, `joint_top1`, `true_pair_in_25`, `pairs_after_pruning`, `true_pair_survived`, `true_pair_lattice_error`
- Stage 2: `num_candidates`, `true_wyckoff_in_candidates`
- Stage 3: `true_joint_rank`, `true_pair_joint_rank`
- Stage 4: `true_in_top_k`, `best_recon_amd`, `true_recon_amd`
- Timing: `time_total_s`

### Summary Statistics

The summary report includes:

1. **Stage 1**: N/SG accuracy, pruning rate, true pair survival rate, lattice error distribution
2. **Stage 2**: Mean candidates after pruning, true Wyckoff coverage
3. **Stage 3**: True candidate rank distribution (top-1, top-3, top-5, top-10, top-20, top-50), true pair rank distribution
4. **Stage 4**: True candidate in top-K rate, best reconstruction AMD error, true candidate AMD error
5. **Timing**: Per-stage breakdown (lattice pruning, Wyckoff enumeration, transport, joint scoring, 3D reconstruction)
6. **Per-N breakdown**: All metrics grouped by atom count N

### Output Files

- `pruned_pipeline_results/pruned_pipeline_summary.json` — Aggregate statistics, config, per-N breakdown
- `pruned_pipeline_results/pruned_pipeline_structures.json` — Per-sample detailed records

---

## Configuration Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--top_n` | 5 | Number of N predictions |
| `--top_sg` | 5 | Number of SG predictions |
| `--lattice_threshold` | 0.05 | Lattice AMD L-inf threshold for pruning |
| `--wyckoff_base` | 30 | Base Wyckoff budget per pair |
| `--wyckoff_multiplier` | 10 | Additional budget per N atom |
| `--wyckoff_max` | 300 | Maximum Wyckoff budget per pair |
| `--wyckoff_temp` | 1.0 | Temperature for Wyckoff score calibration |
| `--top_k_reconstruct` | 3 | Number of top candidates to reconstruct in 3D |
| `--limit` | None | Limit number of samples (None = all) |
| `--n_show` | 20 | Number of detailed per-sample reports to print |
| `--device` | cuda | Device for ML inference |

---

## Key Optimizations vs. Original Pipeline

| Aspect | Original (`eval_pipeline.py`) | Pruned (`eval_pipeline_pruned.py`) |
|--------|-------------------------------|-------------------------------------|
| (N,SG) pairs evaluated | All 25 | Only lattice-viable (typically 10–15) |
| Lattice optimization | Not used for filtering | Used as fast pruning filter (~1–4s per SG) |
| Wyckoff budget | Static 30 per pair | Dynamic: `30 + N×10` (up to 300) |
| Wyckoff score | Raw score added to log-probs | Calibrated via log-softmax with temperature τ |
| Transport log-prob | `np.mean` (incorrect) | `np.sum` (correct joint probability) |
| 3D reconstruction | All candidates (750) | Top-3 only |
| AMD target matching | N/A | `amd_geom_target[:k]` truncated to match k=50 |
| Lattice calls | N/A | Cached per unique SG (5 calls, not 25) |

---

## Dependencies

- **Models**: `NSGModel`, `WyckoffRanker`, `TransportModel` (trained checkpoints)
- **Data**: HDF5 cache with `r_vector`, `lattice_params`, `count`, `sg`, `wyckoff_hist`, `composition_histogram`, `assignment_matrix`
- **XTALDIST**: `lattice_amd` for lattice AMD computation
- **pymatgen**: `Structure`, `Lattice`, `SpaceGroup`, `SpacegroupAnalyzer`
- **scipy**: `minimize` (L-BFGS-B optimization)
- **Wyckoff database**: `RealWyckoffDatabase` for position lookup, multiplicities, centering factors
