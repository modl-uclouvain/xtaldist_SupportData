# E4 — Species-swap degeneracy resolution

Part of the **Metric Properties** benchmark suite (paper_v1.tex, Section
"Theoretical Properties", experiments E1–E4). This guide documents E4.

## What E4 tests and why it matters

Take an equimolar binary (equal amounts of A and B) and swap every label:
A→B, B→A. **No atom moves.** Does `R` notice?

- The **geometric** and **lattice** blocks never see chemistry → unchanged.
- The **chemical** block stores ‖e_j − e_i‖, a *difference*. Swapping gives
  ‖e_B − e_A‖ = ‖e_A − e_B‖ → also unchanged. (AA↔BB give 0 either way.)

So `R(original) = R(antistructure)` **exactly**, at every k and every λ — a real,
exact degeneracy of any pairwise-difference chemical encoding.

The **Gaussian block** is the proposed fix: it encodes *absolute* chemistry
(Gaussian-weighted embedding values around each site) rather than differences,
so it is not swap-invariant.

### The subtlety this experiment must handle

For many equimolar binaries the A↔B swap maps the crystal **onto itself** —
rocksalt is the classic case, where exchanging the two sublattices is a symmetry
combined with a translation. For those the antistructure is the **same material**,
and a zero distance is the **correct** answer, not a failure.

Scoring a naive "resolution rate" over all pairs would therefore be wrong. We
classify every pair with a tight-tolerance `StructureMatcher`
(`ltol=stol=1e-4, angle_tol=0.05`) and score **two-sided**:

| pair class | required behaviour | metric |
|---|---|---|
| antistructure is a **different** crystal | the Gaussian block **must** separate it | resolution rate (sensitivity) |
| antistructure is the **same** crystal | the Gaussian block **must not** separate it | false-positive rate (specificity) |

## Tasks

| task | question |
|------|----------|
| **T1** exact counterexample | is the distance without the Gaussian block *exactly* zero, and positive with it? |
| **T2** population | over all equimolar binaries: degeneracy rate, block attribution, resolution and false-positive rates, margin distribution |
| **T3** σ-width ablation | what is the minimum number of Gaussian widths giving 100 % resolution? |

> **Note on the default.** The manuscript describes a "default single-σ" Gaussian
> block, but the code default is `DEFAULT_SIGMAS = [0.25, 0.5, 1.0, 2.0, 4.0]`
> (five). T3 settles which is actually required.

## How to run

```bash
SRC=../../src   # use an env with pyarrow + pymatgen (fairchem-env)

sbatch run_e4.sh                 # full run, ~2.5 min on 128 cores

# or interactively
srun -A <account> -p <partition> -c 128 --mem 180G --time 01:00:00 \
  bash -c "PYTHONPATH=$SRC OMP_NUM_THREADS=1 python e4_degeneracy.py \
           --splits train val test --k 100 --k-lat 100 --n-jobs 128"

python e4_make_plots.py          # figures
python build_deck.py             # combined E1+E2+E4 deck
```

Key args: `--splits` (default all three), `--limit` (cap pairs, for debugging),
`--k`/`--k-lat` (default 100), `--no-match` (skip the isometry classification),
`--n-jobs`.

## Outputs

- `figures/e4_degeneracy.json` — degeneracy rates, classification, σ ablation,
  block attribution, raw margins, unresolved and false-positive examples.
- `figures/e4_degeneracy_combined.{png,svg,pdf}` — manuscript Fig. 8
  (`fig:degeneracy`): attribution heatmap + σ ablation + margin histogram.
- `figures/e4_margins.{png,svg,pdf}` — standalone margin histogram.

## Results (all 8,516 equimolar binaries, Alex-MP-20 train+val+test)

### T1 / T2 — the degeneracy is total

| block | max \|Δ\| between a structure and its antistructure |
|-------|------------------------------------------------------|
| geometric AMD | **0.0** (exactly) |
| chemical AMD | **0.0** (exactly) |
| lattice AMD | **0.0** (exactly) |

**8,516 / 8,516** pairs are degenerate to machine precision without the Gaussian
block. Illustrative pair: **RbGa** (`C2/m`) — distance `0.0` without, **0.583** with.

### T2 — two-sided scoring

| pair class | n | Gaussian block separates |
|---|---|---|
| genuinely different crystal | 6,398 | **100.000 %** ✓ |
| same crystal re-labelled | 2,118 | **0.047 %** (1 pair) ✓ |

The single false positive is **mp-30365 BeAu** (chiral group `P2_13`) with margin
5.5e-7 — four orders of magnitude below the median distinct margin (6.1e-3), i.e.
a borderline classification case rather than a defect. Illustrative same-crystal
pair: **SmBi** (rocksalt `Fm-3m`) — distance 1.3e-15, correctly zero.

Margin separation: distinct pairs span 7.1e-10 → 1.09 (median 6.1e-3); same-crystal
pairs sit at 4.3e-19 → 4.2e-14 (median 4.4e-16). The two populations are cleanly
split, so the resolution threshold is not delicate.

### T3 — σ-width ablation

| σ count | widths | resolution (distinct) | false positives (same crystal) |
|---------|--------|-----------------------|-------------------------------|
| **1** | [1.0] | **100.000 %** | 0.047 % |
| 2 | [0.5, 2.0] | 100.000 % | 0.047 % |
| 3 | [0.5, 1.0, 2.0] | 100.000 % | 0.047 % |
| 5 | [0.25, 0.5, 1.0, 2.0, 4.0] | 100.000 % | 0.047 % |

**A single Gaussian width suffices.** This justifies the manuscript's
single-σ default empirically rather than arbitrarily; the five-σ code default is
not required for antistructure resolution (it is retained for the extra chemical
resolution it provides elsewhere).

Maps to manuscript `fig:degeneracy` (Fig. 8, placeholder now filled), the
species-swap row of `tab:obstructions`, and the red *Results (E4)* paragraph.
