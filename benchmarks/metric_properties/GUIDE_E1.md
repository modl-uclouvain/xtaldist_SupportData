# E1 — Supercell safety of the representation R

Part of the **Metric Properties** benchmark suite (paper_v1.tex, Section
"Theoretical Properties", experiments E1–E4). This guide documents E1.

## What E1 tests and why it matters

A "distance between crystals" is only meaningful if the representation `R` gives
the **same value for a crystal and any supercell of it**. If it did not, the
distance between two materials would change just because someone chose a larger
unit cell to describe one of them.

`R = ( s, AMD_crystal(k)/s, a0_lat, AMD_lat(k_lat)/a0_lat )` has two geometry
blocks with different behaviour:

| block | supercell-safe? | why |
|-------|-----------------|-----|
| crystal AMD | **yes, for free** | a supercell has the same per-atom neighbour environment (Widdowson 2022) |
| lattice AMD | **no** | a 2×2×2 supercell has lattice vectors 2× longer → totally different raw lattice-AMD |

The fix is **Algorithm 1** (`xtaldist.lattice.primitive_lattice`): recover the
primitive lattice by pure linear algebra (candidate same-species translations →
LLL reduction → volume-matched basis), *then* take its AMD. E1 proves this fix is
**necessary** and **sufficient**, and that it is **robust** at scale.

## Tasks

| task | question | metric |
|------|----------|--------|
| **T1** invariance | is R identical for a crystal and 4 supercell variants? | ‖ΔR‖∞ < 1e-8 for every pair |
| **T2** ablation | how badly does the lattice block break without Algorithm 1? | median + tail of ‖ΔR‖∞ with recovery OFF |
| **T3** robustness | how often does recovery fail on real data? | failure rate (exception or non-invariant) |
| **T4** noise robustness | is recovery robust to DFT-level coordinate noise, and does the tolerance help? | % of noisy supercells collapsed to the primitive, vs σ and tol |

Supercell variants per structure (T1–T3): `2×1×1`, `2×2×2`, `3×1×1`, and one
**random non-diagonal** integer supercell with |det| ∈ {2,3,4}.

T4 (companion script `e1_t4_noise_robustness.py`) perturbs an exact `2×2×2`
supercell with Gaussian coordinate noise σ and sweeps the recovery tolerance.

## How to run

```bash
# activate an env with pymatgen + numpy + scipy + pyarrow (e.g. fairchem-env)
SRC=../../src            # xtaldist source on PYTHONPATH

# quick 1,000-structure run (interactive, ~11 s on 64 cores)
srun -A <account> -p <partition> -c 64 --mem 64G --time 00:20:00 \
  bash -c "PYTHONPATH=$SRC OMP_NUM_THREADS=1 python e1_supercell_safety.py \
           --n-structures 1000 --n-jobs 64"

# full 10,000-structure run (the manuscript number)
sbatch run_e1_10k.sh

# plots (reads figures/e1_supercell_safety.json)
python e1_make_plots.py

# T4 — noise/tolerance robustness sweep (~3 s on 64 cores)
srun -A <account> -p <partition> -c 64 --mem 64G --time 00:20:00 \
  bash -c "PYTHONPATH=$SRC OMP_NUM_THREADS=1 python e1_t4_noise_robustness.py \
           --n-structures 400 --n-jobs 64"
```

Key args: `--parquet` (default: local Alex-MP-20 `test.parquet`), `--n-structures`,
`--k` / `--k-lat` (AMD orders, default 100), `--tol` (recovery coincidence
tolerance, default 1e-4), `--n-jobs`, `--tag` (output filename suffix).

## Outputs

- `figures/e1_supercell_safety.json` — config, summary (T1/T2/T3), per-supercell
  stats, raw ΔR arrays, and a list of any failures.
- `figures/e1_hist_deltaR.{png,svg}` — headline: ΔR distribution with vs without recovery.
- `figures/e1_per_supercell.{png,svg}` — median ΔR per supercell type.
- `figures/e1_fig2a_combined.{png,svg,pdf}` — two-panel manuscript Figure 2(a).
- `figures/e1_t4_noise_robustness.json` + `.{png,svg,pdf}` — T4 noise/tolerance
  robustness (manuscript Fig. `fig:e1_noise`).

## Result (10,000 structures, 40,000 variant pairs, Alex-MP-20 test split)

| | median ‖ΔR‖∞ | p99 | max | fraction < 1e-8 |
|--|--------------|-----|-----|-----------------|
| **with recovery (Alg. 1 ON)** | 2.7e-15 | 1.4e-14 | 3.6e-14 | **100.0 %** |
| **without recovery (Alg. 1 OFF)** | 1.8e+00 | 8.1e+00 | 1.1e+01 | 0.0 % |

**T3 robustness:** 40000 / 40000 ok · 0 exceptions · 0 invariance failures ·
**failure rate 0.000 %** (target < 0.1 %).

(A 1,000-structure run gives statistically identical numbers; use
`--n-structures 1000` for a ~11 s interactive check. The 10,000-structure
result above is the manuscript number, produced by `run_e1_10k.sh`.)

### T4 — noise robustness (400 structures, exact 2×2×2 supercell + Gaussian noise σ)

| σ (Å) | outcome at default tol=1e-4 (collapsed / kept-distinct / failure) |
|-------|------------------------------------------------------------------|
| 0 (exact) | **100 %** / 0 % / 0 % |
| ≥ 1e-4 (any noise) | 0 % / **100 %** / 0 % |

- **Exact supercells collapse to the primitive for every tolerance** → supercell
  safety is unconditional.
- **Recovery is exact and sharp:** a noise-perturbed supercell is a genuinely
  lower-symmetry crystal, so recovery faithfully keeps it distinct rather than
  force-collapsing it. It is not a denoiser.
- **Loosening the tolerance does not denoise** — collapse stays ~0 % for σ>0 at
  every tolerance, and larger tolerances only raise the numerical-failure rate
  (default tol=1e-4 never fails). This is why T3 saw 0 failures on 10,000 real
  DFT structures.
- **Practical guidance:** if a pipeline may emit noisy near-supercells that should
  be identified with their primitive, canonicalise (symmetry-reduce or round to a
  consistent precision) before computing R, rather than enlarging the tolerance.

Interpretation: with Algorithm 1, R is invariant to the choice of unit cell to
machine precision (~10⁻¹⁵), ~15 orders of magnitude below the 10⁻⁸ tolerance.
Without it, R changes by O(1) — the metric is meaningless. Recovery never failed.

Maps to the manuscript's Figure 2(a) placeholder and the Proposition on supercell
safety in Section `sec:supercell`.
