## E9-E11 Linearity Experiments

### Core Question (all three)

**Does the crystal representation R change linearly along interpolation paths?**

If R is a good representation, then for a structure S_x that is a linear blend of two endmembers S_0 and S_1, we expect:

> R(S_x) ≈ (1−x)·R(S_0) + x·R(S_1)

We measure the **linearity error** per block of R:

> δ(x) = ‖R(S_x) − [(1−x)·R(S_0) + x·R(S_1)]‖ / ‖R(S_1) − R(S_0)‖

δ=0 means perfectly linear. δ=1 means the deviation is as large as the total change. We compute this at 11 points (x = 0, 0.1, ..., 1.0) for each pair, separately for each block of the late-fusion representation (geo_shape, lat_shape, chem, composition, etc.).

---

### E9: Solid-Solution Path

**What**: Interpolate between two isostructural crystals that differ by **one element substitution** (e.g., SrTiO₃ → PbTiO₃, same spacegroup, same atom count).

**How**: 
- Lattice: Vegard's law (linear interpolation of lattice vectors)
- Substituted site: fractional occupancy {elem₀: 1−x, elem₁: x}
- Other sites: fixed coordinates and species
- This is the physical path a real solid solution follows

**What we prove**: That R changes **linearly for geometry** (lattice and coordinates don't move) but **non-linearly for chemistry** — the chemical block (embedding distances) should deviate from linear because AMD-based chemical distances don't interpolate linearly with occupancy. The composition descriptor should be exactly linear (δ=0) since it's a weighted sum of embeddings.

**Expected**: δ_composition ≈ 0, δ_lc_geo ≈ 0 (Vegard), δ_geo_shape ≈ 0 (same positions), δ_chem > 0 (nonlinear mixing).

---

### E10: Distortion Path

**What**: Interpolate between two **polymorphs** of the same composition (same atoms, different spacegroup, e.g., Cmmm-H₂ → I4/mmm-H₂).

**How**:
- Lattice: linear interpolation of lattice vectors
- Fractional coordinates: linear interpolation per atom (with periodic wrapping)
- Species: fixed (same composition throughout)
- Atom mapping: Hungarian algorithm on Niggli-standardized fractional coordinates (StructureMatcher can't map different polymorphs)

**What we prove**: That R captures **geometric nonlinearity** during distortions. A linear interpolation of coordinates may pass through unphysical intermediate structures (atoms too close, bonds broken), and the AMD-based geometric blocks should show large δ(x) — revealing that the representation is sensitive to structural changes that linear blending doesn't capture. This tests whether R is a **faithful nonlinear embedding** of structure space.

**Expected**: δ_composition = 0 (same atoms), δ_chem = 0 (same species → same embedding distances), δ_geo_shape >> 0, δ_lat_shape >> 0 (large — genuinely different polymorphs).

---

### E11: Alchemical Path

**What**: Interpolate between two isostructural crystals where **all elements are different** (e.g., NaCl → KBr, same SG, same atom count, no shared elements).

**How**:
- Lattice: linear interpolation of lattice vectors
- Fractional coordinates: fixed (from S_0)
- Species: fractional occupancy {elem₀: 1−x, elem₁: x} per site — every site is alchemically transformed
- This is an **alchemical** path (no real physical analogue, but tests the representation's linearity under chemical substitution at fixed geometry)

**What we prove**: That R separates **geometry from chemistry cleanly**. Since coordinates and lattice are fixed (only the chemical identity changes), the geometric blocks should be nearly linear (δ ≈ 0), while the chemical block should show nonlinearity. The composition descriptor should be exactly linear (δ=0) since it's a weighted sum of embeddings.

**Expected**: δ_composition ≈ 0, δ_geo_shape ≈ 0 (fixed positions), δ_lat_shape ≈ 0 (lattice changes linearly), δ_chem > 0 (nonlinear embedding mixing).

---

### Summary Table

| Experiment | What changes | What stays fixed | Expected δ≈0 | Expected δ>0 |
|---|---|---|---|---|
| **E9** Solid solution | 1 element occupancy + lattice (Vegard) | coordinates, other species | composition, lc_geo | chem |
| **E10** Distortion | coordinates + lattice | species (same composition) | composition, chem | geo_shape, lat_shape |
| **E11** Alchemical | all element occupancies + lattice | coordinates | composition, geo_shape | chem |

### What the paper shows with these results

The δ(x) curves across hundreds of pairs demonstrate which blocks of R are **inherently nonlinear** — this is a feature, not a bug. It shows that R is not just a linear projection but captures physically meaningful nonlinearities in structure space. The per-block decomposition lets us attribute nonlinearity to specific aspects (geometry vs. chemistry vs. lattice shape).


>>>
Good question — this is exactly where a reviewer will push. Let me lay out how I'd frame it, then what concrete baselines we could add.

# What we're actually claiming

The implicit claim of E9–E11 is **not** "R should be linear everywhere." That would be a bad property — a purely linear embedding of structure space would throw away exactly the nonlinear physics (polymorph barriers, chemical mixing) we want to capture. The claim is more precise:

**R should be linear where the underlying physics is linear, and nonlinear only where the physics is nonlinear — and the per-block decomposition should localize that nonlinearity to the correct block.**

So the "success criterion" is a **block × experiment agreement matrix**, not a single δ threshold:

- **E9**: composition must be δ≈0 (weighted embedding sum — linear by construction). lc_geo ≈ 0 (Vegard). chem > 0 (AMD chemical neighborhoods change nonlinearly with occupancy).
- **E10**: composition = 0, chem = 0 (species fixed — any nonzero value here is a bug/artifact), geo_shape/lat_shape >> 0.
- **E11**: geo_shape ≈ 0 (positions fixed), composition = 0, chem > 0.

If the pattern matches, we've shown R is **disentangled**: each block responds to the physical degree of freedom it encodes, and only that one. That's the property that matters for downstream use — latent-space interpolation in `xtaldist_inv`/generative decoding assumes latent arithmetic ↔ structure arithmetic.

# The baseline question, concretely

A reviewer asking "what's the baseline?" is really asking three things:

## 1. Baseline for δ magnitude — how do we know δ=0.2 is "small"?
δ is normalized by `‖R(S₁)−R(S₀)‖`, so it's scale-free but has no absolute meaning. Cheap baselines we can compute from the same pipeline:

- **Random-embedding null**: replace R with random Gaussian vectors of the same block dimensions, run the same δ computation over the same pairs. Any arbitrary embedding will show *some* apparent linearity/nonlinearity structure — this gives the null distribution. Our blocks should beat the null in the "expected linear" cells and the *pattern contrast* (linear where expected, nonlinear where expected) should be far stronger than for random vectors.
- **Alternative-representation baseline**: run the same E9–E11 protocol on an existing embedding (e.g., compositional-only descriptor, or the MEGNet/ORB-style embeddings you already have in `jarvis_evaluation/`). Claim: R shows *cleaner* disentanglement — e.g., a GNN embedding typically entangles chemistry and geometry, so its E10 chem-block δ won't be ≈0.
- **Degenerate/noise-floor baseline**: run S₀ vs. a tiny numerical perturbation of S₀. This measures the numerical noise floor of δ itself (AMD neighbor-list discontinuities, floating point). Any reported δ must be interpreted relative to this floor.

## 2. Baseline for δ *shape* — what curve do we expect along x?
This is the stronger, more quantitative answer. For any **smooth** map, a Taylor argument gives:

> R(S_x) ≈ (1−x)R(S₀) + xR(S₁) + C·x(1−x) + O(Δ³)

So a smooth-but-nonlinear block should produce δ(x) shaped like **x(1−x)** — symmetric, peaking at x=0.5, vanishing at endpoints. Deviations from that shape are diagnostic:

- **Kinks/spikes mid-path** → non-smoothness, e.g., AMD nearest-neighbor topology swaps at some critical x. Expected and interesting in E10.
- **Spikes near endpoints** → sensitivity/instability of the encoder, a red flag.
- **Flat nonzero offset** → systematic bias in the block.

So the baseline isn't just a scalar, it's a **functional form**: fit `a·x(1−x)` and report both the amplitude `a` (degree of nonlinearity) and the residual (degree of non-smoothness). That directly answers "what are we looking for": amplitude tells you the block's intrinsic curvature, residual tells you its smoothness.

## 3. Why linearity at all — what's the motivating use case?
This needs one sentence in the paper, something like: *"Inverse design with R operates by moving in representation space and decoding back to structures. This is only well-posed if the map from structure space to representation space preserves the geometry of physically meaningful paths. E9–E11 test this on the three canonical interpolation paths (compositional, configurational, alchemical)."* Framed that way, linearity is an **isometry/faithfulness** property, and the per-block δ is a diagnostic of which encoder component limits it.

---

## SUPERSEDED (v1): pair-mined E9/E10/E11 -> single-DOF redesign (v2)

The pair-mined design above (`common/pair_search.py`, `common/interpolation.py`
standardize_pair, `common/runner.py`) conflates multiple degrees of freedom
per path (E9 varies lattice + chemistry; E10 varies lattice + coordinates;
E11 varies lattice + chemistry), so a nonzero δ can never be attributed to
a single cause. E10 in particular mines same-composition/different-SG pairs
with **no StructureMatcher validation**, which admits reconstructive
transitions; linear coordinate interpolation between unrelated polymorphs
passes through geometries with no chemical meaning (see sample pair
`e10_00250`: P1 α=90.37°,β=91.02°,γ=118.81° interpolated into P-3m1
90°/90°/120° -- the midpoint cell is neither phase). The extreme δ outliers
in the v1 E10 results (lc_geo up to 16803, geo_shape up to 4.2e5) are this
artifact, not physics.

**v2 replaces all three with synthetic single-DOF paths** built from ONE
parent structure each, with exact atom correspondence by construction (no
StructureMatcher, no Hungarian mapping, no arbitrary atom mapping):

| v2 task | Module | DOF varied | Held fixed | Hard-zero blocks |
|---|---|---|---|---|
| **E9'** strain | `task_e9_strain/` | lattice strain (hydro/uniaxial/shear) | coords, species | composition (always); chem, lc_geo, lc_lat, lc_ratio, geo_shape, lat_shape exactly 0 **under `hydro` only** (verified numerically, see below) |
| **E10'** displacement | `task_e10_displacement/` | atomic positions | lattice, species | lat_shape, lc_lat, composition |
| **E11ext** chemistry | `task_e11ext_chemistry/` | species (occupancy), via modified Pettifor scale (Glawe 2016) | lattice, coords | geo_shape, lat_shape, lc_geo, lc_lat, composition (verified exactly 0 in smoke test) |

**Important correction (found by smoke-testing, not assumed):**
`chem_embedding_dists` (`xtaldist-dev/src/xtaldist/representation.py:153-154`) is
*"chemical embedding distances for **spatially nearest neighbors**"* -- it
depends on which atoms rank as k-NN geometrically, not on species alone.
So `delta_chem` is **not** chemistry-only: under `hydro` strain it is
exactly 0 (isotropic scaling preserves neighbor rank order everywhere,
verified both analytically and numerically on synthetic + real
structures), but under `uniaxial`/`shear` strain or the E10' displacement
path it is legitimately **nonzero** (anisotropic distortion can reorder
the k-NN list even though species never change) -- real physics, not a
bug. State this explicitly in the paper as a property of this block
(a joint geometry-chemistry descriptor), not a disentanglement failure.

Shared infrastructure: `common/path_generators.py` (strain/displacement/
chemistry builders + physicality gate), `common/single_dof_runner.py`
(generic parallel runner, reuses `common.delta.compute_deltas` unchanged),
`common/parent_search.py` (1000 stratified parents shared across all three
tasks), `common/pettifor_scale.py` (modified Pettifor table).

Every sweep is parameterized identically to the old pair grid (x in
[0,1], 11 points) so **no downstream code changes were needed**: x=0/x=1
are the extreme swept structures (signed ±amplitude for strain/
displacement, unsigned original/substituted for chemistry), used as R(0)/
R(1) exactly as before. Amplitude tiers include a 1e-5 **noise-floor**
tier in every task (numerical floor any reported δ must be compared
against).

**E10' displacement** uses two tiers of direction: Tier 1 (`build_paths.py`,
random seeded directions, all 1000 parents, translation projected out,
unit-normalized, amplitude = fraction of the parent's minimum interatomic
distance) is the headline result; Tier 2 (`build_phonon_paths.py`, real
Gamma-point phonon eigenvectors via ASE `Phonons` + the ORB v3 MLIP, ~50
small parents, requires `orb_env`) is the control confirming Tier 1's
random-direction average is not an artifact of the draw.

**E11ext chemistry** substitutes elements via distance `d` on the modified
Pettifor scale (`common/pettifor_scale.py`); `scope="single_element"`
substitutes only one element's sites (n_sub_sites controlled, unlike v1
E9/E11 which substituted every site of one element type uncontrolled);
`scope="all_elements"` is the composite/uncontrolled variant kept for
comparison. Lattice and coordinates are exactly fixed (v1 E11 let the
lattice vary via Vegard's law, contaminating geo_shape/lat_shape even
though "only chemistry" was supposed to change).

Analysis: `analysis/single_dof_analysis.py` reports, per (amplitude tier,
block), median δ(0.5) across paths -- the amplitude-vs-curvature curve --
plus a **linear-regime radius** (smallest amplitude at which a block's δ
first exceeds a threshold) and a noise-floor check for hard-zero blocks.

Known follow-ups (not yet implemented): E11 real-solid-solution external-
validity check (salvaged v1 E9 with Wyckoff-orbit + standardized-SG
fixes), E11ext additivity/composite test (two DOFs varied simultaneously,
checking whether δ is predicted by the elementary single-DOF curves).

Run: `sbatch submit_single_dof.sh` (mirrors `submit_all.sh`'s structure:
parent selection -> path building -> per-task run -> random-null baseline;
Roost/ORB baselines follow the same env pattern as
`submit_baselines_ml39.sh` / `submit_baselines_orb.sh`).

## 3. Why linearity at all — what's the motivating use case?
This needs one sentence in the paper, something like: *"Inverse design with R operates by moving in representation space and decoding back to structures. This is only well-posed if the map from structure space to representation space preserves the geometry of physically meaningful paths. E9–E11 test this on the three canonical interpolation paths (compositional, configurational, alchemical)."* Framed that way, linearity is an **isometry/faithfulness** property, and the per-block δ is a diagnostic of which encoder component limits it.
