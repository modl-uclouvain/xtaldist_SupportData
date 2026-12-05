# E5 Completeness Experiments — Progress Notes

## Status: Partial run completed (354/700 Task 1). Updated params for re-run. Ready to resubmit.

## Files

```
xtaldist_experiments/
  common/
    data_loading.py          # Two-pass parquet loading, crystal-system labeling
  E5_completeness/
    submit_e5.sh             # Slurm: shared partition, 16 CPUs, 4h walltime
    task1_schiemann_recovery/
      run_task1.py           # Lattice recovery, k=50, n_random=100, Niggli canonicalization
    task2_density_atom_count/
      run_task2.py           # k-sweep (AMD_lat/AMD)^3 + volume ratio, k_max=1000
    task3_composition_injectivity/
      enumeration/
        generate_formulas.py # Binary/ternary/quaternary, n<=20
      real_sample/
        extract_compositions.py  # 100K real count vectors
      compression_sweep/
        run_compression_sweep.py # embedding × PCA dim × formula source grid
    task4_vacancy_retrieval/
      run_task4.py           # Vacancy-perturbed NN retrieval
```

## Partial Run Results (Job 14929121, debug, 2h walltime)

Task 1 completed 354/700 structures before timeout. Tasks 2–4 never started.

### Task 1: 354/700 structures (k=100, n_random=40)

- **318/354 (90%)** recovered with error < 1e-6 (median: 7.5e-11)
- **36 failures** — all with high residuals (0.5–10.7), meaning `recover_lattice` didn't converge
- Triclinic & trigonal: 100% perfect (err ~1e-11)
- Tetragonal: 18/84 failures (~21%) — worst hit
- Monoclinic/orthorhombic: moderate failure rates
- Hexagonal: only 2 sampled, both failed

**Key finding**: Recovery fails for *more symmetric* lattices, not more complicated ones. This is counterintuitive but explained by the algorithm structure (see below).

## Why Symmetric Lattices Fail — Algorithm Analysis

### How `recover_lattice` works

Given the lattice AMD (sorted lengths of k shortest lattice vectors), recover the 3×3 cell:

1. **Deterministic seeds**: Reconstruct the Gram matrix G from the squared spectrum T = amd². Pick s1=T[0], try s2,s3 from first 20 unique values, deduce cross-terms g12,g13,g23 from spectral constraints. Cholesky → cell. Keep best 12.

2. **Random seeds**: n_random perturbations around a0=√s1 with random offsets.

3. **Optimization**: For each seed, L-BFGS-B minimizes `Σ (lattice_amd(candidate_cell) - target_amd)²`. Return best cell across all seeds.

### Why symmetry causes failures

1. **Degenerate spectrum**: Symmetric lattices (tetragonal a=a, hexagonal a=a, γ=120°) have many identical entries in T. The first 20 unique values (`smalls`) may contain only 2–3 distinct numbers, so the Gram matrix reconstruction is ambiguous — many invalid (s2,s3,g12,g13,g23) combinations pass the spectral constraints and produce bad seeds.

2. **Flat loss landscape**: The loss compares sorted arrays. Degenerate entries create flat directions — perturbing symmetry-breaking parameters doesn't change the loss because degenerate values just reorder. The gradient vanishes, and L-BFGS-B gets stuck.

3. **Sorting instability**: Near-equal values swap positions under small perturbations, making the loss non-smooth. More k → more degenerate entries → more jagged surface.

### Why smaller k helps

- Fewer degenerate constraints in the loss → more gradient signal relative to degenerate noise
- Shorter vectors (early entries) are the most informative — they fix a, b, c, and angles. Longer vectors are redundant harmonics that add misleading degenerate constraints.
- Smoke test confirmed: k=100 → residual 1.5e-7 (perfect), k=200 → residual 8.9 (failed), k=500 → residual 26.7 (worse). Monotonically worse with more k.

### Why more n_random helps

- The loss is non-convex with many local minima. Each random seed lands in a different basin of attraction.
- For symmetric lattices, the correct basin is narrow (flat landscape around it), so more seeds = higher probability of landing in it.

### Parameter changes for re-run

- **k: 100 → 50**: Shorter spectrum, fewer degenerate constraints
- **n_random: 40 → 100**: More basin-of-attraction coverage

## Smoke Test Results (2026-07-30)

- **Task 1**: 14 structures (2/system), k=100. 12/14 recovered with err<1e-9. 2 failures (high residual).
- **Task 2**: 14 structures, k_max=1000. Mean n_amd_error=0.55%. Volume ratio gives exact ground truth. k-sweep shows convergence after k≈200.
- **Task 3a**: 300 formulas generated instantly.
- **Task 3b**: 500 compositions loaded in 3s.
- **Task 3c**: 28 grid points in 20s. Full-D=100% exact recovery. PCA-50=100%. PCA-25=82% synthetic. PCA-5=1%. Clear compression degradation curve.
- **Task 4**: 100 queries, 5 vacancy fractions. Top-1=100% (small ref pool). Full 100K ref will be more discriminating.

## How to Run

```bash
# Submit all tasks via Slurm (shared partition, 4h)
sbatch xtaldist_experiments/E5_completeness/submit_e5.sh

# Or run individually
python xtaldist_experiments/E5_completeness/task1_schiemann_recovery/run_task1.py --n-per-system 100 --k 50 --n-random 100 --resume
```

## Key Design Decisions

- **k=50, n_random=100 for Task 1**: Smaller k reduces degenerate constraints in the loss landscape for symmetric lattices. More random seeds increase probability of finding the correct basin of attraction. Tradeoff: ~2.5s/structure with 100 seeds → 700 structures ≈ 30 min.
- **Two-pass data loading**: Load metadata (~85MB, 2.7s) for sampling, then heavy coordinate columns only for selected rows.
- **Niggli reduction**: Both true and recovered cells are Niggli-reduced before parameter comparison to ensure canonical form.
- **Task 2 k-sweep**: Ratio (AMD_lat/AMD)^3 computed at k=5,10,20,50,100,200,300,500,750,1000 to show convergence. Volume ratio V_cell/V_prim gives exact n_atoms_per_primitive_cell as ground truth.
- **Composition recovery**: pinv for full-D (exact), NNLS for compressed (non-negative constrained).
- **All scripts checkpointed**: CSV writes every 10 structures (Tasks 1-2) or every grid point (Task 3c). `--resume` flag skips completed work.

## Pending

- [ ] Resubmit with updated params (k=50, n_random=100, shared partition, 4h)
- [ ] Generate figures from results CSVs
- [ ] Write E5 section text for paper
