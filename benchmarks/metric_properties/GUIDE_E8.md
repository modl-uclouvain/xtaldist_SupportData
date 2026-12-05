# E8 — Chemical-hierarchy statistics at scale

Part of the **Metric Properties** benchmark suite. This guide documents E8
(paper_v1.tex, Section `sec:hierarchy`).

## What E8 tests

Given a reference crystal and two modified versions, does R put the **smaller**
change closer? E8 answers this across ~100 structure families.

The key methodological point: **triplets are constructed, not extracted.** Random
real polymorphs differ in many variables at once (lattice, composition,
coordination), so the "correct" ordering is ambiguous. By building both variants
from a single base structure, the ground truth is unambiguous and the experiment
tests only whether R recovers it.

### Part 1 — the six-perovskite worked example
Verifies the manuscript's three ordering inequalities on the MP structures in
`tests/cifs/` (MatterVial Global, w_chem = 0.5, k = 50), **for both fusion
modes**, because the outcome depends on that choice.

### Part 2 — the scaled experiment (~100 families)

A *family* is the pair (anonymised stoichiometry, space group) — a reproducible
prototype proxy. Curated prototypes are taken first, then the most populated
remaining classes, capped per space group so the selection stays diverse.

| triplet type | S_mid | S_far | generalises | varies |
|---|---|---|---|---|
| **(a)** controlled distortion | same mode @ 1 % amplitude | same mode @ 5 % amplitude | ineq. II | geometry only |
| **(b)** single substitution | element → chemically **near** | element → chemically **far** | ineq. I | chemistry only |
| **(c)** double vs single | substitute one element | that same one **plus** a second | ineq. III | chemistry only |

Ground truth `d(S0,S_mid) < d(S0,S_far)` holds by construction: (a) is a strictly
larger perturbation along the *same* mode (monotone in amplitude — the Lipschitz
behaviour measured in E2); (b) has a strictly smaller elemental embedding
displacement; (c) is a strict subset of the double substitution.

**Distance:** the paper's late-fusion combination with λ = w_chem,
`D(λ) = (1-λ)·‖ΔAMD_geom‖∞ + λ·‖ΔAMD_chem‖∞`, swept over
λ ∈ {0, 0.25, 0.5, 0.75, 1}. The primitive-lattice block is deliberately excluded:
every constructed triplet holds the cell fixed, so that block is identical across
the triplet and contributes nothing.

**Statistics:** pass rate with bootstrap 95 % CIs, stratified by triplet type and
λ. The bootstrap resamples **families**, not individual triplets, because triplets
built from the same base structure are correlated. **Ties count as failures**
(the inequality is strict) and are reported separately.

> Substituted variants are synthetic probes of the metric's ordering, not claims
> of thermodynamic stability. The ground truth comes from the embedding distance
> used by the metric itself, so the test is self-consistent.

## How to run

```bash
sbatch run_e8.sh                 # full run, ~90 s on 128 cores

# sensitivity: moderately-far instead of maximally-far substitution
python e8_hierarchy.py --splits train --n-families 100 --n-reps 3 \
       --far-percentile 75 --skip-worked-example --tag _p75 --n-jobs 128

python e8_make_plots.py          # figures
python build_deck.py             # combined E1+E2+E4+E7+E8 deck
```

Key args: `--n-families`, `--n-reps` (triplets per type per family), `--k`,
`--embedding`/`--descriptor`, `--far-percentile`, `--max-sites`, `--n-boot`,
`--skip-worked-example`, `--n-jobs`.

## Outputs

- `figures/e8_hierarchy.json` — worked example (both fusion modes), pass rates
  with CIs by triplet type and λ, the supplementary Gaussian-channel table, the
  family list and every individual triplet.
- `figures/e8_hierarchy_combined.{png,svg,pdf}` — manuscript Fig. `fig:hierarchy`.
- `figures/e8_pass_table.{png,svg,pdf}` — pass-rate heatmap with CIs.

## Results

### Part 1 — worked example
All three inequalities **pass under late fusion** (the paper's default for
distance computation): I 0.049 < 0.175 · II 0.368 < 0.484 · III 0.520 < 0.627.

Under **early fusion only 1/3 pass** — I and III fail by margins under 1 %
(0.0123 vs 0.0122; 0.2027 vs 0.2011). This is independent support for late fusion
as the default, and worth stating rather than hiding.

### Part 2 — 872 triplets from 100 families (17 named prototypes + 83 classes)

Pass rate (%) with bootstrap 95 % CI:

| triplet type | λ=0 | λ=0.25 | λ=0.5 | λ=0.75 | λ=1 |
|---|---|---|---|---|---|
| (a) controlled distortion | **100.0** | 99.7 | 99.0 | 99.0 | 89.0 |
| (b) single substitution | 0.0 | 82.9 | 82.9 | 82.9 | 82.9 |
| (c) double vs single | 0.0 | 69.6 | 69.6 | 69.6 | 69.6 |
| **overall** | 34.4 | **84.3** | **84.1** | **84.1** | 80.6 |

**The headline: the optimal λ is interior.** The two triplet families constrain λ
from opposite ends — distortion needs λ<1 (chemistry alone cannot see a
displacement), substitution needs λ>0 (geometry is held fixed, so at λ=0 both
distances are exactly 0 → all ties → 0 %). Neither endpoint is admissible; any
interior λ is. This **empirically justifies w_chem ≈ 0.5** rather than assuming it,
and answers the manuscript's question — yes, the preferred chemical weight depends
on the triplet type.

Why (b)/(c) are flat for λ>0: with geometry fixed the geometric term vanishes
identically, so `λA < λB` ⟺ `A < B`, independent of λ.

### Why substitution plateaus below 100 %
Not a construction flaw — a descriptor property. The chemical block averages over
sites and is then compared with an L∞ norm, so its response is *bounded by* (not
proportional to) the elemental embedding displacement: a large substitution can
leave the pairwise neighbour distances nearly unchanged when the new element sits
at a similar distance from the neighbours in a different direction.

Swapping in the **absolute-chemistry Gaussian block** (E4's fix) raises the
double-substitution rate **69.6 % → 83.6 %** and distortion at λ=1
**89.0 % → 99.3 %** — the same pairwise-vs-absolute distinction E4 isolates.

### Robustness to the "far" choice
Repeating the sweep with the far element at the **75th percentile** of embedding
distance instead of the maximum leaves the aggregate rates unchanged to three
decimals (82.87 %, 69.58 %) — even though **46 of 286** individual
single-substitution triplets flip outcome (23 each way, verified). The aggregate
is a stable property of the descriptor; individual triplet outcomes are not. (The
exact tie in the aggregate is a coincidence, not determinism.)

Maps to the manuscript's E8 placeholder part (a) — now filled by
Table `tab:e8_passrates` and Fig. `fig:hierarchy`. Parts (b) and (c) of that
placeholder (AAMD-vs-GNN-Chamfer scatter, static-vs-dynamic isometry leak) were
already reported in the manuscript from the Phase-5 embedding benchmark
(`fig:reconstruction`), so they are not duplicated.
