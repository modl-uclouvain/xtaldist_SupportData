# Rext — the paper-tested extended representation

This guide explains how to compute **Rext** (`R^ext`, written `\Rfull` in the
paper) exactly as defined and validated in `Paper/paper_v3.tex`, so that the
representation you use in the E15 (Pettifor / STR vs Rext) comparison matches
the one the paper proves and benchmarks.

## 1. What Rext is

Rext is the **extended** representation. Unlike the compact metric
representation `R` (which fuses geometry and chemistry into one distance),
Rext keeps the chemical information in *separate blocks*, so it is independent
of the chemical weight `λ`:

```
Rext = ( s,  AMD(k)/s,  a_lat,  AMD_lat(k)/a_lat,   g_Pettifor(σ*),
         c,                              # embedding composition (NMF-30)
         AMD_chem(k) )                    # spatial chemical info (PCA-15)
```

Reference: `Paper/paper_v3.tex`, Section "Extended representation"
(`\label{sec:Rfull}`, Eq. `eq:Rfull`).

## 2. The paper-tested configuration (the one you must match)

The exact configuration used in the paper's E5 (completeness) and E9–E11
(linearity) benchmarks is stated in `paper_v3.tex` (line ~1633) and encoded in
`benchmarks/linearity/submit_pca15_nmf30_linearity.sh`:

| Block | Paper-tested choice |
|---|---|
| `k` (neighbours) | **40** |
| `AMD_chem` | **MatterVial PCA-15** (`MATTERVIAL_PCA`, `pca_dim=15`) |
| composition `c` | **MatterVial NMF-30** (`MATTERVIAL_NMF`, `nmf_dim=30`) |
| Gaussian `g_Pettifor(σ*)` | **modified Pettifor scale** (1-D) |
| `descriptor` (h5 key) | `global_mean` |
| `geo_multiplicity_average` | `True` (shell-completed geometric AMD) |
| `chem_sort_mode` | `"off"` (spatially ordered) |

> **Important — three different embeddings.** Rext uses *three different*
> elemental embeddings at once: PCA-15 for `AMD_chem`, NMF-30 for the
> composition vector `c`, and the 1-D Pettifor scale for the Gaussian
> antistructure block. Do **not** feed a single embedding into all blocks.

## 3. ⚠️ The default trap

The low-level builder `structure_to_rep_late_fusion(structure)` called with
**no arguments does NOT give you the paper Rext.** Its defaults are the 1-D
Pettifor embedding for `AMD_chem` and the full 832-D MatterVial embedding for
the composition block. That is the legacy/development default, not the
paper-tested one.

Use the dedicated helper instead (added for this task):

```python
from xtaldist import structure_to_rext

rep = structure_to_rext(structure)        # paper defaults baked in
Rext_vector = rep.vector()                # flat vector
```

## 4. The blocks

`structure_to_rext` returns a `CrystalRepLateFusion` with these fields:

| Field | Shape | Meaning |
|---|---|---|
| `lc_geo` | scalar | crystal characteristic length `s` |
| `geo_shape` | `(k,)` | `AMD(k)/s` — purely geometric |
| `chem_embedding_dists` | `(k,)` | `AMD_chem(k)` — PCA-15, unnormalised |
| `lc_lat` | scalar | primitive-lattice characteristic length `a_lat` |
| `lat_shape` | `(k_lat,)` | `AMD_lat(k)/a_lat` — primitive lattice |
| `composition_descriptor` | `(30,)` | `c` — NMF-30 composition vector |
| `gaussian_descriptors` | `(5,)` | `g_Pettifor(σ*)` — 5-σ Pettifor block |

`rep.vector()` concatenates these in order:
`[lc_geo, geo_shape, chem_embedding_dists, lc_lat, lat_shape,
composition_descriptor, gaussian_descriptors]`.

## 5. Distances for the E15 comparison

E15 compares **shape-only** vs **composition-aware** nearest-neighbour
prototype assignment. Rext keeps the blocks separate precisely so you can do
this:

- **Shape-only** (geometry + lattice, chemistry-blind): use `lc_geo`,
  `geo_shape`, `lc_lat`, `lat_shape`.
- **Composition-aware**: add `composition_descriptor` and `chem_embedding_dists`
  (and optionally the Gaussian block).

A block-weighted Euclidean distance is a reasonable default (the paper uses
per-block `L∞`/`L2` norms depending on the experiment — choose per your task).
See `compute_rext.py` for a ready-to-use `rext_distance()` helper with
configurable block weights.

## 6. Options

```python
# Single-sigma Gaussian (paper's recommended compact config)
rep = structure_to_rext(structure, sigmas=[1.0])

# Without the Gaussian antistructure block (matches the linearity benchmark,
# which isolates geometric/chemical blocks)
rep = structure_to_rext(structure, with_gaussian=False)

# Chemically-sorted AMD_chem variants (also evaluated in the paper)
rep = structure_to_rext(structure, chem_sort_mode="unrestricted")   # or "fixed_cell"

# Richer lattice spectrum (helps lattice recovery)
rep = structure_to_rext(structure, k=100)
```

## 7. Reproducing the paper exactly

The paper benchmarks live in:
- `benchmarks/completeness/` — E5 (Schiemann lattice, atom count, composition injectivity)
- `benchmarks/linearity/` — E9–E11 (single-DOF linearity), driven by
  `submit_pca15_nmf30_linearity.sh`

`structure_to_rext()` reproduces the configuration in
`submit_pca15_nmf30_linearity.sh` (PCA-15 + NMF-30, `k=40`,
`geo_multiplicity_average=True`), with the Gaussian antistructure block added
on top (Pettifor, 5-σ) since that block is part of the full Rext definition.

## 8. Quick start

```bash
cd <XTALDIST root>
export PYTHONPATH="$(pwd)/src:${PYTHONPATH}"
python collaborator/compute_rext.py --cif1 path/to/struct1.cif --cif2 path/to/struct2.cif
```

See `collaborator/compute_rext.py` for a runnable example.
