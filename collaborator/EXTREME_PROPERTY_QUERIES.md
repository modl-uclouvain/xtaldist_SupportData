# Extreme-property query materials for the top-20 neighbourhood analysis

Companion to `REXT_GUIDE.md` (E15: Pettifor / STR vs `R^ext`). This document
specifies, for each of the 29 JARVIS-DFT-3D properties, **which materials
count as "extreme"** for the neighbourhood comparison, and why the literal
CSV min/max is often the wrong choice. (The separate local-metrics / nMAE
deliverable for Table 1 is unaffected by anything in this document.)

## Protocol (what to compute)

For each query material below:

1. Compute the **top-20 nearest neighbours** under `R^ext` (configuration per
   `REXT_GUIDE.md`: k=40, AMD_chem = MatterVial PCA-15, composition = NMF-30,
   Gaussian block = modified Pettifor) and under **Pettifor⊕STR** (and bare
   STR if cheap — it isolates the chemical contribution).
2. Report per list: jid, formula, space group, the query's property value,
   and the distance.
3. Compare lists with:
   - **overlap@20** (set intersection),
   - **RBO (rank-biased overlap)** — more informative than raw overlap when
     both lists contain sensible but differently-ordered materials,
   - **tail purity**: fraction of the top-20 that sits in the same property
     tail as the query (e.g. same decile, or above/below a physical
     threshold stated per property below). This is the number that answers
     "do neighbours share the extreme property", which is the point of the
     analysis — overlap can be near zero while both lists are physically
     correct.

## Database scope

- The **reference database for the top-20 retrieval is the whole
  JARVIS-DFT-3D set** (75,993 structures), or as much of it as each
  property covers — the neighbour list is only meaningful if the database
  is as large as possible. This task only needs one distance row per
  query (query → all database structures), not a full pairwise matrix.
- Property coverage in the dataset (non-NaN counts):
  `exfoliation_energy` 813; `dfpt_piezo_max_dij` 3,347; `dfpt_piezo_max_dielectric`
  4,706; `dfpt_piezo_max_eij` 4,799; `slme` 9,770; `spillage` 11,377;
  `max_efg` 11,871; `avg_*_mass` 17,645; `meps*` 18,293; `mbj_bandgap`
  19,805; `powerfact`/`Seebeck` 23,218; elastic moduli 23,824; `eps*`
  52,168; `magmom_oszicar` 71,320; `kpoint_length_unit`/`encut` ~75,670;
  everything else all 75,993. The coverage restriction only affects which
  structures get a *defined property value* (needed to judge whether
  neighbours share the extreme) — all structures can still appear in the
  neighbour list.
- Some picks are marked **[10K]** only as incidental information (they sit
  inside the locked E6 subsample); it has no bearing on this task.

## General selection rules (read first)

1. **Degenerate endpoints are not informative.** Many JARVIS properties pile
   up at 0: `optb88vdw_bandgap` (53K metals), `ehull` (24K on-hull),
   `magmom_oszicar` (54K non-magnetic), `dfpt_piezo_max_*` (centrosymmetric
   entries: 53% of `dij`, 45% of `eij`), `slme` (2.7K), `spillage`,
   `avg_*_mass` (14K metals), `max_efg` (642 cubic-site zeros). A "minimum"
   query drawn from the degenerate class tests nothing — either skip that end
   or use a *named canonical member* (listed below as "degenerate rep").
2. **The literal min/max rows are frequently artefacts**: noble-gas solids
   (He at 18 eV optB88 gap / 32 eV mBJ gap; Ne tops p-Seebeck), unphysical
   negative elastic constants (277 bulk / 1951 shear entries), dielectric
   clamping (all 499 entries with `epsx ≥ 300` are gap-0 metals, piled at
   ~399.5), `max_efg` piling at ~200, `encut` = 6300 (an outlier — typical
   hard end is ~1400), and positive `optb88vdw_total_energy` outliers
   (HgF3 +5.5) that look unconverged. Prefer **robust extremes**: top ~1%
   entries that are also real, relaxed (`ehull` ≤ ~0.1), and recognisable.
3. **Polymorph near-duplicates**: JARVIS-DFT-3D contains many re-relaxed
   copies of the same material (e.g. ~20 entries each for diamond-Si, h-BN,
   MoS2, BaTiO3). Expect them to fill a top-20 list. Decide and state whether
   duplicates are kept (tests degenerate resolution — cf. E7) or collapsed
   by formula; report both if feasible.
4. **`n-Seebeck`/`p-Seebeck` signs**: the physically meaningful extreme is
   the expected-sign tail (negative for n-, positive for p-). The
   opposite-sign tails exist (n-Seebeck up to +1196, p-Seebeck down to
   −3409) and are anomalies, not "p-type n-Seebeck" materials.
5. **Metal-query caveat**: `optb88vdw_total_energy`, `encut`,
   `kpoint_length_unit` are dominated by composition/protocol rather than by
   a physical property — treat their neighbourhoods as chemistry-channel
   controls, not as physics tests.

## Per-property picks

Values are from `data/jarvis_dft_3d_with_structures.csv` (75,993 rows).
jids marked **[10K]** are in the locked subset.

### Energetics

| Property | Extreme end | Pick | Why / caveat |
|---|---|---|---|
| `formation_energy_peratom` | most stable | LaF3 `JVASP-97965` (−4.42 eV/atom, the dataset min); alt CaF2 `JVASP-20800` (−4.17) **[10K]** | strongly-bound ionic crystal; neighbours should be other fluorides/oxides |
| | most unstable | cubic N allotrope `JVASP-21212` (+5.28) or BMo `JVASP-135476` (+5.36, the max) | high end = metastable elemental/prototype phases |
| | caveat | Ef ≈ 0 is degenerate (all elemental ground states) — not a query | |
| `ehull` | most metastable | TiN `JVASP-116349` (6.25, the max) or Cs2LiNdF6 `JVASP-103182` (5.78) **[10K]** | tests whether distance correlates with instability |
| | degenerate | ehull = 0 has 24K entries; use a named stable rep only if a second query is wanted (e.g. NaCl `JVASP-23862`) | |
| `optb88vdw_total_energy` | heavy end | W `JVASP-79561` (−10.5) or Pu `JVASP-25254` (−10.5) | property ≈ mean atomic energy → proxy for mean Z; neighbourhood should be other heavy-element compounds — this is a *chemistry-channel control*, not a physics test |
| | light end | solid H2 `JVASP-21214` (≈ −1) | do **not** use the literal max rows (HgF3 +5.5, Cd +3.4): unconverged outliers |
| | optional | consider dropping from the interpretive analysis; keep in nMAE table | |

### Electronic structure — band gap family

| Property | Extreme end | Pick | Why / caveat |
|---|---|---|---|
| `optb88vdw_bandgap` | "Si-like" low-gap semiconductor | Si `JVASP-1002` (0.73 eV) **[10K]**; alt GaAs `JVASP-1174` (0.085) **[10K]** | the non-metallic low end; optB88vdW underestimates, so "Si-like" = ~0.1–1.5 eV |
| | high-gap insulator | diamond-C `JVASP-91` (4.46) — `JVASP-25306` is the same material **[10K]**; wider: LiF `JVASP-120284` (9.30) | literal max is solid He (~18) — optional oddball query, flag as such |
| | degenerate | gap = 0 is 70% of the dataset; optional metal rep: bcc Fe `JVASP-882` | |
| `mbj_bandgap` | same picks | Si `JVASP-1002` (mBJ 1.28) **[10K]**; diamond `JVASP-91` (5.03); LiF `JVASP-120284` (12.3); small-gap end InSb `JVASP-1189` (0.13) | n = 19,805 only; He max = 32.6 flag as artefact-adjacent |

### Electronic structure — transport / topology / mass

| Property | Extreme end | Pick | Why / caveat |
|---|---|---|---|
| `slme` | best absorber | 2H-MoS2 `JVASP-54` (33.99, the max); alt GaAs `JVASP-1174` (33.73) **[10K]**, Si `JVASP-1002` (33.23) **[10K]** | SLME exists only for gap > 0 (n = 9,770) |
| | low end | 0 is degenerate (2,728 entries, mostly wide-gap): use LiF `JVASP-1130` or NaI `JVASP-1996` | |
| `spillage` | high (topological) | URh3 `JVASP-7714` (4.00, the max); interpretable picks: SnTe `JVASP-19726` (2.11) **[10K]**, Bi2Te3 `JVASP-25` (2.09) | high spillage = strong SOC band inversion / topological metals; n = 11,377 |
| | low end | 0 degenerate: rutile TiO2 `JVASP-5` | |
| `avg_elec_mass` | heaviest | Sm4S3N2 `JVASP-8030` (3.0) | nonzero only for 3,568 entries; 0 conflates metals and uncomputed — restrict interpretation to the gapped set |
| | lightest | Li2FeO2F `JVASP-42398` (0.0033); canonical light-mass refs: SnTe `JVASP-7860` (0.01), InSb `JVASP-1189`; moderate ref: Si `JVASP-1002` (0.31) **[10K]** | |
| `avg_hole_mass` | heaviest | Li2SiO3 `JVASP-21530` (3.0, gap 5.5 eV — heavy holes in a wide-gap oxide) | |
| | lightest | same smallest-nonzero pool (~0.0033); canonical refs as above (SnTe 0.01, Si 0.45) | |
| `n-Seebeck` | most negative (strong n-type) | elemental S `JVASP-7562` (−1440 µV/K, the min) or canonical WSe2 `JVASP-28453` (−667) | positive tail (+1196, Sr4Al6WO16) is a sign anomaly — optional third query |
| `p-Seebeck` | most positive (strong p-type) | Na2O `JVASP-50029` (594) or CaSe `JVASP-36165` (594); literal max is Ne (639) — flag | most negative is again elemental S `JVASP-7562` (−3409) — S is the extreme of *both* wrong-sign tails |
| `n-powerfact` | best n-type PF | Ta2TcW `JVASP-38964` (6940, the max; contains radioactive Tc — caveat) or CeAl2Zn2 `JVASP-15181` (6933), CeTe2 `JVASP-26865` (6896) | PF = S²σ; tops are f-electron/heavy-fermion-type compounds |
| `p-powerfact` | best p-type PF | CeAl2Zn2 `JVASP-15181` (6984, the max) | zero end degenerate (~10 entries at 0 + metals) — rep: Na `JVASP-7517` |

### Magnetism

| Property | Extreme end | Pick | Why / caveat |
|---|---|---|---|
| `magmom_oszicar` | max | K4MnMo4O15 `JVASP-97499` (10 µB, gapped insulator — cleaner pick than the metals at the cap); UO2 `JVASP-1222` (10); canonical ferromagnets: CrO2 `JVASP-94423` (4.0), bcc Fe `JVASP-882` (2.17) | **per-cell moment, not per-atom** — confounded with cell size; JARVIS uses collinear FM alignment, so AFM oxides appear as large FM moments |
| | degenerate | 0 for 54K entries; rep: MgO `JVASP-116` or Na `JVASP-7517` | |

### Mechanical

| Property | Extreme end | Pick | Why / caveat |
|---|---|---|---|
| `bulk_modulus_kv` | hardest | diamond-C `JVASP-91`/`JVASP-25306` **[10K]** (437); literal max PuCdRh2 `JVASP-42012` (471) | |
| | softest | solid H2 `JVASP-21214` (K = 1.26); alt molecular N `JVASP-149788` (7.0) | do **not** use the 277 negative entries (mechanically unstable configs / fit failures); the ~0.03-GPa positive floor entries are also artefacts — H2 is the physical soft extreme |
| `shear_modulus_gv` | hardest | diamond `JVASP-91` (523) / hex-C `JVASP-8067` (529, the max) | |
| | softest | solid H2 `JVASP-21214` (G = 0.63) | 1951 negative entries — same caveat |
| `exfoliation_energy` | hardest to exfoliate | CdS `JVASP-28393` (949, the max) or AlN `JVASP-39` (627) **[10K]**; mid ref Bi2Te3 `JVASP-25` (251) | only **813 entries** — strongly prefer full-76K retrieval here |
| | easiest | SiS `JVASP-28397` (0.03) or NbS2 `JVASP-78893` (0.95); canonical ref graphite `JVASP-48` (70.4) **[10K]** | |

### Dielectric / piezoelectric / EFG

For `eps*` and `meps*`, **both literal ends are corrupted**: ε < 1 is
unphysical, and ε ≥ ~300 is a clamp on metals (verified: all 499 epsx ≥ 300
rows have gap 0). Use the physical extremes below; optionally add one
clamped metal (bcc Fe `JVASP-882`, epsx ≈ 219) as a class-representative
query.

| Property | Extreme end | Pick | Why / caveat |
|---|---|---|---|
| `epsx` / `epsy` / `epsz` | high-ε insulator | SnTe `JVASP-7860` (~50); Ge `JVASP-890` (27.5); GaAs `JVASP-1174` (34.4) **[10K]**; max among gap > 1: Mn4OF6 `JVASP-46672` (203) | narrow-gap polar semiconductors are the physical high-ε end |
| | low-ε | solid H2 `JVASP-7406` (1.00); LiF `JVASP-1130` (2.04); NaCl `JVASP-23862` (2.73) | vacuum-like dielectrics |
| `mepsx` / `mepsy` / `mepsz` | high-ε | VO2 `JVASP-30589` (85.4, gap 1.6); InSb `JVASP-1189` (57.1); SnTe `JVASP-7860` (42.9) | mBJ-level dielectric, n = 18,293 |
| | low-ε | LiF `JVASP-1130` (1.69); solid H2 `JVASP-79621` (1.39) **[10K]** | |
| `dfpt_piezo_max_dielectric` | high | robust insulator: MnI2 `JVASP-2035` (939, ehull 0) or SbOF `JVASP-38028` (957); literal max VBrO `JVASP-4167` (1177) is metallic — flag; note canonical ferroelectrics do *not* top this field (BaTiO3 P4mm `JVASP-110` = 22, SrTiO3 = 10) | JARVIS DFPT values do not reproduce experimental giant-ε ferroelectrics; the top of the field is likely soft-mode/unstable-phonon artefacts — say so in the text |
| | low | solid H2 `JVASP-25379` (1.57, the min — physical); N solid `JVASP-25172` (1.67) | n = 4,706 |
| `dfpt_piezo_max_dij` | strong piezo | SnP2S6 `JVASP-29284` (1528, gap 1.04, ehull 0 — known ferroelectric; best pick); CrHO2 `JVASP-8639` (2412); literal max NiP3O9 `JVASP-34182` (2646) is metallic — flag | units pC/N; JARVIS overestimates vs experiment |
| | weak-but-nonzero | AlN `JVASP-39` (2.94) **[10K]**; ZnO `JVASP-7923` (12.3) | 0 = centrosymmetric (53% of entries) — degenerate, skip |
| `dfpt_piezo_max_eij` | strong piezo | top insulator Li3MnF7 `JVASP-48948` (2.77, gap 1.9); InAgTe2 `JVASP-8532` (14.5, gap 0.03 semimetal); canonical refs GaAs `JVASP-1174` (6.0) **[10K]**, ZnO `JVASP-7923` (0.80) | literal max LiCuO `JVASP-36290` (18.0) is metallic — flag; C/m² |
| `max_efg` | high | SbN `JVASP-30632` (199.9, the max); AgI `JVASP-29714` (199.6) | values pile up at ~199.8–200 → suspected reporting cap, flag; heavy nuclei in low-symmetry sites |
| | low | 0 = high-symmetry cubic sites (642 entries): AlAs `JVASP-1372`, MgO `JVASP-116` | |

### Protocol fields (controls, not physics)

| Property | Pick | Caveat |
|---|---|---|
| `encut` | max `JVASP-910` La (6300 — anomalous outlier); typical hard end ~1400 (N/O/F/early-TM semicore compounds); min = 500 (soft pseudopotentials, ~half the dataset) | plane-wave cutoff = convergence setting, not a materials property. Neighbourhoods will cluster by *element hardness* — a useful control for "does the metric just read chemistry" |
| `kpoint_length_unit` | max `JVASP-106254` LaMgO3 (245); floor 10 (many) | k-mesh density setting; same control framing |

Recommendation: keep both in the nMAE table (for consistency with the
29-property benchmark) but present their neighbourhoods explicitly as
protocol-field controls — or drop them from the figure and say why.

## Suggested minimal query set

If 2 queries per property is too many, the highest-value single picks
(covering different physical regimes) are:

- Si `JVASP-1002` **[10K]** — low-gap semiconductor (gap, masses, SLME all nonzero)
- diamond-C `JVASP-25306` **[10K]** — hardest + widest canonical gap
- LiF `JVASP-1130`/`JVASP-120284` — ionic wide-gap, low-ε
- SnTe `JVASP-7860` or `JVASP-19726` **[10K]** — high-ε narrow-gap + topological spillage
- LaF3 `JVASP-97965` — most stable (Ef min)
- Cs2LiNdF6 `JVASP-103182` **[10K]** — highest ehull inside 10K
- bcc Fe `JVASP-882` + K4MnMo4O15 `JVASP-97499` — canonical FM metal / max magmom insulator
- SnP2S6 `JVASP-29284` — strong *real* piezoelectric
- solid H2 `JVASP-21214` — softest + lowest-ε physical extreme
- elemental S `JVASP-7562` — extreme of both Seebeck tails
- CeAl2Zn2 `JVASP-15181` — top power factor
- W `JVASP-79561` — total-energy heavy end
- 2H-MoS2 `JVASP-54` — top SLME + canonical layered material
- graphite `JVASP-48` **[10K]** — canonical exfoliable
- URh3 `JVASP-7714` or Bi2Te3 `JVASP-25` — spillage extreme
- LaMgO3 `JVASP-106254` / La `JVASP-910` — protocol-field extremes (control)

## Files / provenance

- Property stats and extremes computed from
  `xtaldist_experiments/jarvis_evaluation/data/jarvis_dft_3d_with_structures.csv`
  (75,993 rows; only the property columns were loaded).
- Locked subset: `collaborator/jarvis_evaluation/data/locked_subset_jids.json`
  (key `jids`, n = 10,000).
- 29-property list: `benchmarks/jarvis/jarvis_evaluation.py::JARVIS_PROPERTIES`.
