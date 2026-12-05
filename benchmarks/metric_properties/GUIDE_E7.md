# E7 — Well-posed polymorph tasks

Part of the **Metric Properties** benchmark suite. This guide documents E7
(paper_v1.tex, Section "Well-posed polymorph tasks", `sec:polymorphs`, Fig. 6).

## Why these tasks

Framing polymorph discrimination as a binary "same vs different" ROC problem is
**ill-posed**: structure distance is continuous and there is no natural threshold.
E7 replaces it with three tasks that have well-defined success criteria.

| task | question | metric |
|------|----------|--------|
| **T1** near-duplicate detection | is a strained + noisy copy of a crystal closer to it than a real polymorph of the same formula is? | precision/recall, average precision (AP) |
| **T2** energy correlation | does R-distance to the ground state track ΔE_hull? *(exploratory)* | Spearman ρ, per-formula and pooled |
| **T3** retrieval | perturb a crystal, then find it again in a large database | MRR, top-1, top-10 |

### Distances compared

- **d_R** — canonical R: the **unweighted mean** over the four scale-normalised
  blocks (geometric AMD, chemical AMD, primitive-lattice AMD, Gaussian) of the
  per-block L∞ difference. Equal weights are deliberate: no weight is tuned on the
  task. Per-block APs are reported separately so the mechanism is visible.
- **d_geo** — geometry-only AMD (the scale-normalised geometric block alone).
- **d_XRD** — XRD-like: L∞ difference of the leading 40 `d_hkl` spacings, each
  normalised by the largest (scale-invariant peak positions), from
  `xtaldist.reciprocal.compute_dhkl` with extinctions applied.

### Two methodological safeguards

1. **T1 negatives are screened.** Two entries sharing a reduced formula are *not*
   automatically different structures — the dataset contains re-relaxations,
   supercells and duplicates. Candidate negatives are checked with a
   `StructureMatcher` and **discarded when the two "polymorphs" are actually the
   same structure**. Without this the negatives would be polluted with true
   positives and the task would be ill-posed in a different way.
2. **T2 per-formula ρ is restricted.** A formula with exactly 3 polymorphs leaves
   only **2** non-ground-state points, and Spearman ρ on 2 points is *always*
   exactly ±1 — meaningless. Per-formula ρ is therefore reported only for formulas
   with ≥ 4 comparison points (≥ 5 polymorphs); all formulas with ≥ 3 still
   contribute to the **pooled** statistic.

## How to run

```bash
sbatch run_e7.sh          # full run: ~25 min on 128 cores (T3 DB dominates)

# or interactively, smaller
srun -A <account> -p <partition> -c 128 --mem 200G --time 02:00:00 \
  bash -c "PYTHONPATH=../../src OMP_NUM_THREADS=1 python e7_polymorph.py \
           --splits train val test --tasks t1 t2 t3 --k 100 --k-lat 100 \
           --t1-formulas 1500 --t2-formulas 4000 \
           --t3-db 100000 --t3-queries 300 --n-jobs 128"

python e7_make_plots.py   # figures
python build_deck.py      # combined E1+E2+E4+E7 deck
```

Key args: `--tasks` (any of `t1 t2 t3`), `--t1-formulas`, `--t2-formulas`,
`--t3-db`, `--t3-queries`, `--no-screen` (disable duplicate screening),
`--k`/`--k-lat`, `--n-jobs`.

## Outputs

- `figures/e7_polymorph.json` — PR curves + AP per distance and per block, T2 ρ
  distributions and scatter, T3 MRR/top-k per perturbation level, plus all
  caveats recorded inline.
- `figures/e7_polymorph_combined.{png,svg,pdf}` — manuscript Fig. 6
  (`fig:polymorph`): PR curves + energy scatter + retrieval curves.
- `figures/e7_block_ap.{png,svg,pdf}` — per-block average precision for T1.

## Results (Alex-MP-20, all splits: 675,204 structures, 539,489 reduced formulas)

### T1 — near-duplicate detection
1,500 positives (strain ≤ 2 % volume + σ_pos = 0.01 Å) vs 2,032 true-polymorph
negatives; **86 candidate negatives discarded** as dataset duplicates.

| distance | average precision | best F1 |
|----------|-------------------|---------|
| **canonical R** | **0.944** | 0.899 |
| geometry-only AMD | 0.836 | 0.923 |
| XRD (d_hkl) | 0.680 | 0.635 |

Canonical R gives the best **ranking** (AP 0.944 vs 0.836 vs 0.680). Note the
honest nuance: geometry-only AMD attains a marginally higher F1 **at its single
best threshold** (0.923 vs 0.899) — AP is the threshold-free summary and is where
R dominates, which matters because in practice no threshold is known in advance.

Per-block AP: lattice 0.923 · geometric 0.836 · Gaussian 0.639 · chemical 0.558.
**No single block matches the combination**, so the gain is genuinely from fusing
blocks. The primitive-lattice block is the strongest single signal here: a ≤ 2 %
strain barely moves it, whereas a different polymorph has a genuinely different
primitive lattice.

**6 "geometry-blind" negatives** were found where the geometric AMD distance is
≈ 0 (< 1e-10) — two genuinely different polymorphs that pure geometry cannot
separate at all — yet canonical R separates them via its other blocks. This is a
direct, measured illustration of why the extra blocks exist (the "averaging loss"
row of the obstruction matrix).

### T2 — energy-above-hull correlation (exploratory)
4,000 formulas with ≥ 3 polymorphs; 14,532 polymorph pairs pooled.

- **pooled Spearman ρ = +0.259** (p ≈ 4e-222, n = 14,532)
- per-formula ρ (n = 1,206 formulas with ≥ 4 points): mean **+0.231**,
  median **+0.300**, IQR [−0.100, +0.600], **68.1 %** positive
- 2,794 formulas excluded from the per-formula aggregate as statistically
  degenerate (2 points → ρ = ±1)

**Reading:** a weak but highly significant positive correlation — geometric
proximity to the ground state carries *some* energetic signal, but R is **not** a
thermodynamic proxy. This is exactly the "weak correlation" outcome the manuscript
anticipates. Two caveats are recorded in the JSON: Alex-MP-20 **clips E_hull to
[0, 0.1] eV/atom** (so every structure is already near the hull and the energy
axis is compressed, attenuating the correlation), and for same-formula polymorphs
the chemical block is identical, so the distance is essentially geometric.

### T1 extended baselines (added at a reviewer's request)

`e7_baselines.py` re-scores the **identical** T1 pairs with three further
baselines — SOAP, the sine Coulomb matrix, and a random null. It reproduces R,
AMD and XRD exactly, which proves the pairs are the same ones.

| descriptor | average precision | supercell error¹ | valid crystal metric? |
|---|---|---|---|
| Sine Coulomb matrix | **0.952** | 5.4e+04 | **no** |
| Canonical R | 0.944 | 2.0e-15 | ✓ |
| AMD (geometry only) | 0.836 | 5.1e-15 | ✓ |
| SOAP | 0.836 | 0 | ✓ |
| XRD (d_hkl) | 0.680 | 2.3e-01 | **no** |
| Random null | 0.424 | — | — (chance = 0.425) |

¹ distance from a crystal to a supercell of **itself**, worst of 2×1×1 and
2×2×2, median over 200 structures. A crystal distance must return 0.

**The ranking alone misleads.** The sine Coulomb matrix wins on average precision
but is not a crystal distance: it rates a crystal and a supercell of itself as
~14,500× more different than two genuine near-duplicates, because its
eigenspectrum length and magnitude both grow with cell size. XRD fails the
**anisotropic** 2×1×1 case (a uniform dilation cancels in the normalised d_hkl
list; an anisotropic one does not). Only **R, AMD and SOAP** are invariant to
machine precision — and among those three, **R wins by a clear margin** (0.944 vs
0.836 for both). The random null landing on chance confirms the pipeline confers
no accidental advantage.

Implementation notes: SOAP via `dscribe` (periodic, `average="inner"`, r_cut=5.0,
n_max=8, l_max=6, sigma=0.5), compared with the standard normalised-kernel
distance √(2−2k). The sine Coulomb matrix is implemented directly (~15 lines,
Faber et al. 2015) rather than via `dscribe.SineMatrix`, which is incompatible
with the installed ASE version; its periodic-image invariance was verified to be
exactly 0.

### T3 — retrieval against 100,000 structures (300 queries)

| σ_lat / σ_pos (Å) | MRR | top-1 | top-10 |
|-------------------|-----|-------|--------|
| unperturbed | **1.000** | **100.0 %** | **100.0 %** |
| 0.005 / 0.01 | 0.888 | 85.0 % | 95.3 % |
| 0.010 / 0.02 | 0.739 | 65.3 % | 89.0 % |
| 0.020 / 0.05 | 0.537 | 43.3 % | 72.7 % |

An unperturbed query is retrieved at rank 1 for **every** query — R is injective
enough to index a 100K database. Performance then degrades smoothly; even in the
deliberately extreme last regime the correct structure stays in the top 10 for
nearly three quarters of queries. (Database construction dominates the runtime:
~18 min for 100,000 descriptors on 128 cores.)

Maps to manuscript `fig:polymorph` (Fig. 6, placeholder now filled) and the red
*Results (E7)* paragraph.
