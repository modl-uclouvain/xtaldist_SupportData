# E2 — Continuity and Lipschitz behaviour of R

Part of the **Metric Properties** benchmark suite (paper_v1.tex, Section
"Theoretical Properties", experiments E1–E4). This guide documents E2.

## What E2 tests and why it matters

E1 proved `R` is invariant to *relabelling* the unit cell. E2 must prove `R` is
*stable* to small **physical** changes:

> If atoms move a little, does `R` move only a little?

Without this, two structures differing only by DFT-level coordinate noise could
land arbitrarily far apart, and `R` would be useless for near-duplicate
detection (E7) or retrieval. E2 also verifies that under uniform dilation
**only** the scale components move — the exact scale/shape split.

### Why continuity is not automatic — and where it breaks

| block | behaviour | mechanism |
|-------|-----------|-----------|
| scale (`lc_geo`, `lc_lat`), lattice shape | **exactly invariant** | moving atoms inside a fixed cell changes neither the volume nor the recovered primitive lattice |
| geometry shape | **Lipschitz** | AMD sorts *scalar* distances; order statistics are 1-Lipschitz, so a shell crossing changes *which* atom fills slot j but not the continuity of the *value* |
| Gaussian block | **smooth** | a lattice sum of Gaussians — no sorting, no truncation |
| chemical (`AMD_chem`) | **piecewise Lipschitz** | indexed by neighbour *identity*, so an equidistant swap jumps by ‖e_a − e_b‖ regardless of ε |

*Multiplicity averaging* (shell completion + shell-mean assignment) is the
correction for the last row.

## Tasks

| task | question | metric |
|------|----------|--------|
| **A** Lipschitz sweep | is ‖ΔR‖/ε bounded per block? | flat vs ε ⇒ Lipschitz; rising as ε→0 ⇒ jump |
| **B** multiplicity averaging | does the correction remove the chemical-block jumps? | before/after, stratified by symmetry + isometry control |
| **C** dilation | is the scale/shape split exact? | δ of normalised blocks; scale-scalar tracking error |

Protocol: 1,000 structures × 10 log-spaced ε ∈ [1e-4, 5e-2] × 20 seeds =
**200,000 perturbations**; dilation over η ∈ ±5%, both `a0` and `Lc`.

> **Spec note.** The manuscript says "10 log-spaced steps" over η ∈ [−5%, +5%],
> but log spacing is undefined through zero. We use 10 log-spaced *magnitudes*
> symmetric about zero (5 negative + 5 positive), which honours both intents.

> **Implementation note.** `chem_multiplicity_average` is not exposed by
> `structure_to_rep_late_fusion`, so the "before" curve is unreachable through the
> public API. `compute_blocks()` calls `compute_amd_late_fusion` directly (the same
> ablation idiom as `e1_supercell_safety`). **No library change is required.**
> We also never use `calculate_distance(standardize_cells=True)`: it runs
> SpacegroupAnalyzer, whose symprec would make the cell jump discontinuously
> under perturbation and swamp the measurement.

## How to run

```bash
SRC=../../src   # xtaldist source on PYTHONPATH; use an env with pyarrow (fairchem-env)

# full protocol (~6 min on 128 cores)
sbatch run_e2.sh

# or interactively
srun -A <account> -p <partition> -c 128 --mem 128G --time 01:00:00 \
  bash -c "PYTHONPATH=$SRC OMP_NUM_THREADS=1 python e2_continuity.py \
           --n-structures 1000 --n-seeds 20 --n-jobs 128 --shell-tol-sweep"

# plots
python e2_make_plots.py

# combined E1+E2 deck
python build_deck.py
```

Key args: `--n-structures`, `--n-seeds`, `--k`/`--k-lat` (default 100),
`--tol-shell` (shell-grouping tolerance, default 1e-3), `--gaussian-subsample`
(default 200; the Gaussian block costs ~14× the other blocks), `--shell-tol-sweep`,
`--dilation-structures`.

## Outputs

- `figures/e2_continuity.json` — config + all three tasks, incl. per-symmetry split.
- `figures/e2_lipschitz.{png,svg,pdf}` — per-block ratio + absolute change.
- `figures/e2_multiplicity.{png,svg,pdf}` — before/after by symmetry + isometry control.
- `figures/e2_dilation.{png,svg,pdf}` — shape invariance + scale tracking.
- `figures/e2_continuity_combined.{png,svg,pdf}` — 3-panel manuscript figure
  (`fig:continuity`).

## Results (1,000 structures, 200,000 perturbations, Alex-MP-20 test split)

### Task A — continuity

| block | median ‖ΔR‖∞ / ε | verdict |
|-------|------------------|---------|
| scale (crystal & lattice) | **0** at every ε | exactly invariant |
| lattice shape | **0** at every ε | exactly invariant |
| geometry shape | **3.3 – 3.7** (flat over 3 decades) | **Lipschitz** |
| Gaussian block | 0.08 – 0.12 (flat) | smooth |
| chemical, averaging ON | 172 → 7 (rises as ε→0) | piecewise Lipschitz |
| chemical, averaging OFF | 255 → 7 (rises as ε→0) | piecewise Lipschitz, worse |

Physical Lipschitz constant of the geometry block: **0.33 Å/Å**.
Primitive-recovery fallbacks: **0 / 200,000**.

### Task B — multiplicity averaging

- Overall reduction of the chemical-block change at ε=1e-4: **33 %** (0.0255 → 0.0172).
- Stratified: **39 %** for high-symmetry crystals vs **17 %** for low-symmetry ones —
  consistent with degenerate shells being the mechanism.
- **Isometry control** (rigid rotation of the perovskite CIFs, where *any* change is
  pure artefact): max|ΔAMD_chem| = **0.482 → exactly 0**.

> **Honest wording.** The correction **removes** the artefact *exactly for
> isometries* and **strongly suppresses** it under perturbation — it does not make
> the chemical block Lipschitz. The manuscript text was written to match.

### Task C — dilation

| quantity | worst case over ±5 % strain, both normalisations |
|----------|--------------------------------------------------|
| normalised shape blocks | **4.9e-15** (invariant) |
| scale-scalar tracking error | **6.7e-16** (exact linear tracking) |
| neighbour-search failures | **0** |

The scale/shape decomposition is exact in implementation as well as in algebra.

Maps to manuscript `fig:continuity`, `fig:e2_multiplicity`, the red
*Block-wise continuity* Proposition and the *Results (E2)* paragraph.
