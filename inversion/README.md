# Inversion: decoding R_ext back to the crystal

Code for the manuscript inversion section and Methods
"Inversion decoder". This directory is the canonical copy of the inversion code. The run
directory `xtaldist_inv` (sibling of `xtaldist-dev/` on Lucia, branch `tripartite-manneback`) holds
the run outputs, decoder state, caches and model weights. The code written there after 2026-11-23
(final decoder flags, `final_cc`, `latent`, `heldout`, `t3_generated`, `midpoint`, `repeat_t4`,
retrieval index builder) was copied here on 2026-11-28.

## Pipeline

| Step | Input → output | Code | Runs on |
|---|---|---|---|
| 1. (N, SG) classifier | R_ext + recovered cell parameters → top-5 atom counts × top-5 space groups | `n_sg/train_n_sg.py` | GPU |
| 2. Lattice | primitive cell recovered from the lattice block (`common/lattice_recovery.py`), conventional setting of its lattice symmetry; per-SG fit to AMD_lat as fallback and for pruning | `eval_pipeline_pruned.py` | CPU |
| 3. Wyckoff ranker | enumerated Wyckoff assignments (cap 50,000, 30 s) scored per (N, SG) pair; K-negative curriculum 16 → 256 | `wyckoff/train_wyckoff_ranker.py`, `wyckoff/wyckoff_enumerator.py` | GPU |
| 4. Transport head | site–species assignment (Sinkhorn, 20 iterations) | `transport/train_transport.py` | GPU |
| 5. Joint ranking | calibrated joint score, top 25 candidates | `eval_pipeline_pruned.py` | CPU |
| 6. Reconstruction | free coordinates fitted to AMD_geom(50) (random sampling + JAX polish, optionally seeded by retrieval), species by AMD_chem residual | `reconstruct_optimize.py`, `jax_polish.py`, `coord_diffusion/retrieval.py` | CPU |

Composition is recovered from the composition block by non-negative least squares
(`common/composition_recovery.py`; MatterVial-832 for k = 200, NMF-30 for k = 50), or taken from
the label.

## Final decoder

The paper's numbers come from `eval_pipeline_pruned.py` with the k = 50 models
(`n_sg/checkpoints_n_sg_k50`, `wyckoff/checkpoints_wyckoff_ranker_k50_kcurr`,
`transport/checkpoints_transport_k50`), the k = 50 NMF cache, and the flags `--lattice_fixes
--cell_check_either`. Two reconstruction configurations are reported, coordinate search alone
("search") and search seeded by the retrieval index ("retr", `--retrieval_index
common/cache/retrieval_index_k50.pkl`). The index is built by `coord_diffusion/retrieval.py` from
the labels extracted by `coord_diffusion/extract_dataset.py` (see `coord_diffusion/README.md`).

`eval_pipeline_pruned.py --stage nsg|lattice|rank|recon` caches each stage per row in
`<save_dir>/state`, so the GPU stages run once and both reconstruction configurations reuse them.

## Experiments

| Folder | Content | Runner |
|---|---|---|
| `final_cc/` | final decoder on every row of the evaluation set (950 rows), the held-out structure types and the generated crystals (T3); row lists in `final_cc/rows/` | `run_staged_cc.sh`, `submit_cc_chain.sh`, `make_rows.py` |
| `latent/` | L1 noise on R_ext, L2 straight-line interpolation, L3 sampling of new vectors (Gaussian, local mixing, flow generator in `latent/flow/r_flow.py`), distance to training data on one scale (`common_dnn_ratio.py`), LeMat novelty and UMA hull (`uma_lemat.py`) | `run_staged.sh` with `DECODER_FLAGS`, `submit_latent_final.sh`, `submit_l*_*.sh` |
| `heldout/` | held-out structure-type sets (`ht_make_sets.py`, rows in `eval_sets/ht/`), oracle fits (`heldout/oracle/`), (N, SG) inclusion grid and candidate-breadth run (`heldout/wide/`) | decoded by `final_cc/` |
| `t3_generated/` | encoding of MatterGen, DiffCSP and Chemeleon crystals (`t3_build.py`), oracle fits (`t3_generated/oracle/`) | decoded by `final_cc/` |
| `midpoint/` | M1 morph paths between interpolation endpoints, M2 decoding of the morph images, M3 lattice projection (no paper number) | `run_mid.sh`, `jobs/` |
| `repeat_t4/` | repeat of the retrieval reconstruction stage on 100 rows, row-by-row comparison | `submit_t4.sh`, `compare_t4.py` |
| `diagnostics/` | ranker K curriculum and full-candidate ranking, lattice recovery, cell check, retrieval baseline and train/test overlap, coordinate-fit diagnosis (`recon_fit/d1`, `d2a`, `d3`), failure categories, graded recovery | per-folder `submit*.sh` |

L1 rows are in `eval_sets/l1/`. The earlier staged runner `run_i4_staged.sh` with
`submit_i4_pipeline.sh` produced the results of 2026-11-21 (k = 200 and k = 50 before the final
flags).

The run scripts in these folders were written for the run directory. They `cd` into
`xtaldist_inv` or resolve caches, states and outputs relative to their own folder, so they are run
from `xtaldist_inv` (the code there is identical to this copy as of 2026-11-28).

## Results and summary scripts

- `results/<date>/` holds the summary JSONs cited by `reproducibility/claims.toml` (section
  "Inversion"); `results/20261121/README.md` lists the producing script and job for each file
  of that date.
- `results/raw/` holds the small run outputs that the summary scripts read, under the same
  relative paths as in `xtaldist_inv`. These are the `records.jsonl` of the final runs
  (`final_cc`, `latent/results_*_final*`, earlier runs used for comparison), the L2 and L3 analysis
  tables, the oracle fits, the T3 row table and sets, the midpoint tables and the repeat comparison.
  Decoder state, CIFs, caches (`*.h5`), pickles and weights are not copied.
- The summary scripts in `scripts/*_2026112*.py`, `repeat_t4/compare_t4.py` and the diagnostics
  read run outputs from `$XTALDIST_INV`, which defaults to `results/raw`. Set
  `XTALDIST_INV=<path>/xtaldist_inv` for scripts that need caches, the retrieval index, model
  weights or decoder state (`heldout_summary_20261126.py`, `prototype_rarity_20261125.py`, the
  ranker, cell-check and graded-recovery diagnostics; each says so in its docstring).
- `scripts/recon_summary.py` and `diagnostics/failure_modes/failure_modes.py` take run directories
  as arguments, so they run on `results/raw/<run>` directly.

## Models and data

Model weights and caches are not in git. `model_metadata/MANIFEST.md` lists paths, sizes and
SHA-256 of the weights used in the paper; each model's config, training history and test metrics
are in `model_metadata/<model dir>/`.

Older material in this directory (`monolithic/`, `predictions_cifs/`, July reports) documents
earlier approaches and is not used by the paper.
