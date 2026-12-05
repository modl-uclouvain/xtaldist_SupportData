# Phase 9 – Compression-Method RQ and Property Sweep

## Overview

Phase 9 extends the representational quality (RQ) and property correlation benchmarks—previously run only for PCA—to **all** compression methods studied in the E5 completeness experiments: PCA, Johnson–Lindenstrauss (dense and sparse), NMF, and the coherence-optimised projection.

This directly addresses the caveat in Supplementary Section E5:

> "Non-PCA methods are evaluated only for composition recovery. They have *not* been evaluated on the full elemental-embedding-quality battery (RQ1–4)."

Three scripts cover the full evaluation:

| Script | Tests | Scope |
|--------|-------|-------|
| `phase9_compression_rq_sweep.py` | RQ1, RQ2, RQ3, RQ4 | 2 embeddings × 5 methods × 10 dims |
| `phase9_compression_amd_correlation.py` | AMD-vs-Chamfer Pearson r | MatterVial × 5 methods × 10 dims |
| `phase9_compression_property_correlation.py` | Band gap r, metal/insulator accuracy | 2 embeddings × 5 methods × 10 dims |

---

## Compression Methods

| Method | Key property | Loader |
|--------|-------------|--------|
| PCA | Variance maximization | `xtaldist.embeddings.Embedding.MATTERVIAL_PCA` |
| JL (dense) | Distance preservation | `xtaldist.embeddings.Embedding.MATTERVIAL_JL` |
| JL-sparse | Same, Achlioptas {-1,0,+1} | `Embedding.MATTERVIAL_JL(sparse=True)` |
| NMF | Non-negativity, parts-based | `xtaldist.embeddings.Embedding.MATTERVIAL_NMF` |
| Coherence-opt | Minimizes mutual coherence | Pre-computed `.npz` from E5 Task 3d |

Dimensions: $k \in \{5, 10, 15, 20, 25, 30, 35, 40, 45, 50\}$

Embeddings: MatterVial (832-D) and Substitution (98-D)

---

## Script 1: `phase9_compression_rq_sweep.py`

### Tests

- **RQ1 – Linear Probing**: Logistic regression (5-fold CV) on 4 chemical classification tasks (metal/non-metal, period, block s/p/d/f, transition metal). Reuses `rq1_linear_probing()` from Phase 1.
- **RQ2 – k-NN Jaccard**: Neighborhood overlap (k=5) between embedding space and chemical property space (electronegativity, atomic radius, period, group). Reuses `rq2_knn_jaccard()` from Phase 1.
- **RQ3 – UMAP Trustworthiness**: Trustworthiness of 2D UMAP projection at k=5 neighbors. Reuses `rq3_trustworthiness()` from Phase 1.
- **RQ4 – Chemical Analogy**: Vector arithmetic retrieval (B − A + C ≈ D) on 25 periodic-trend analogy pairs. Reuses `rq4_analogy()` from Phase 1.

### Outputs

- `phase9_rq_sweep_{embedding}.png/pdf` — 4-panel line chart (one panel per RQ, one line per method)
- `phase9_rq_bars_{embedding}.png/pdf` — 4-panel grouped bar chart
- `phase9_rq_detail/` — Per-RQ bar charts (from Phase 1 functions)
- `phase9_rq_sweep.json` — Full results
- `phase9_rq_sweep.csv` — Flat summary table

### Usage

```bash
python phase9_compression_rq_sweep.py
# Skip slow RQ3:
python phase9_compression_rq_sweep.py --skip-rq3
# Only MatterVial, only PCA + NMF:
python phase9_compression_rq_sweep.py --embeddings mattervial --methods pca nmf
```

---

## Script 2: `phase9_compression_amd_correlation.py`

### Test

For each (method, k), computes pairwise AMD distances using compressed embeddings at $w_{chem} = 0.5$ and correlates with ground-truth symmetric Chamfer distances from full 832-dim dynamic GNN node matrices. Polymorph pairs (same reduced formula) are used to isolate geometric effects.

This mirrors the Phase 6 protocol but extends it beyond PCA.

### Outputs

- `phase9_amd_correlation_{embedding}.png/pdf` — Pearson r vs k, one line per method
- `phase9_amd_correlation.json` — Full results
- `phase9_amd_correlation.csv` — Flat summary table

### Usage

```bash
python phase9_compression_amd_correlation.py --n-pairs 200
# Only MatterVial:
python phase9_compression_amd_correlation.py --embeddings mattervial
```

---

## Script 3: `phase9_compression_property_correlation.py`

### Tests

- **T3.1 – Band gap correlation**: Pearson r between PC1 of structure-level embeddings (mean of elemental vectors) and `band_gap_ind`.
- **T3.2 – Metal/insulator classification**: 5-fold CV balanced accuracy of 5-NN classifier (band gap ≤ 0.01 eV = metal).

Structure-level embeddings are computed as the mean of constituent elemental vectors (bag-of-atoms), mirroring the Phase 3 protocol. A balanced sample of 2,000 structures (1,000 metals + 1,000 non-metals) is used.

### Outputs

- `phase9_property_{embedding}.png/pdf` — 2-panel line chart (band gap r + classification accuracy)
- `phase9_property_correlation.json` — Full results
- `phase9_property_correlation.csv` — Flat summary table

### Usage

```bash
python phase9_compression_property_correlation.py --n-structures 2000
```

---

## Expected Findings

Based on the compression theory:

- **RQ1 (Linear Probing)**: PCA should dominate — it preserves variance directions that linear classifiers exploit. NMF may also perform well due to non-negative features. JL and coherence-opt may lose linear separability.
- **RQ2 (k-NN Jaccard)**: JL should perform well — it preserves pairwise distances by design. NMF may distort neighborhoods due to non-negativity. Coherence-opt optimizes for worst-case angle, not neighborhood structure.
- **RQ3 (Trustworthiness)**: All methods should degrade similarly as k decreases, since UMAP trustworthiness depends on local neighborhood preservation.
- **RQ4 (Analogy)**: NMF may struggle — vector subtraction (B − A + C) can produce negative components that don't exist in NMF space. PCA and JL should preserve analogy structure better.
- **AMD Correlation**: JL may outperform PCA here since AMD is a distance metric and JL preserves distances. NMF's non-negativity could distort the augmented R^{3+d} space.
- **Property Correlation**: All methods should show similar band gap correlation since the bag-of-atoms representation is robust to compression. Classification accuracy may favor PCA at low k.

---

## Scientific Conclusion

Phase 9 closes the evaluation gap for non-PCA compression methods. The results determine whether methods that excel at composition recovery (NMF, coherence-opt) also preserve the chemical structure and geometric reasoning that make the embeddings useful for downstream materials science tasks. If non-PCA methods underperform on RQ tests despite superior composition recovery, this reveals a trade-off between composition injectivity and representational quality that should be discussed in the paper.
