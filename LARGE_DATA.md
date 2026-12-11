# Data needed to reproduce the paper

This file lists every data item that the paper's numbers, tables and figures depend on and that is not
stored in git. It has three groups.

1. Artefacts produced in this project, deposited on Zenodo (https://doi.org/10.5281/zenodo.25093884).
2. Public inputs, to be downloaded from their upstream source and cited (not redeposited).
3. Items that are deliberately excluded (intermediates, superseded runs, decoder state).

Small result files (JSON, CSV, `records.jsonl`) that the claim checker reads are in git under
`benchmarks/`, `collaborator/` and `inversion/results/` and are not listed here.

Conventions used in the tables.

- Locations are on the Lucia cluster. `S` is `/path/to/xtaldist_workspace`, `DEV` is
  `S/xtaldist_development`, `INV` is `DEV/xtaldist_inv` (the inversion run directory) and `XE` is
  `DEV/xtaldist_experiments`. The environment variables that point the code at these folders are described in
  the "Paths" section of `README.md`.
- Sizes are apparent sizes (`du --apparent-size`) in binary units (MiB, GiB), measured on 2026-11-28.
- Checksums are SHA-256 of the file, computed on 2026-11-28. The values for the decoder weights agree with
  `inversion/model_metadata/MANIFEST.md` (the three k=50 files were re-hashed and match). For files of several GiB
  the checksum will be written when the deposit is made.
- "Claims" refers to `id` prefixes or `section` values in `reproducibility/claims.toml`.

## 1. Our artefacts (Zenodo deposit)

Deposit decision of 2026-12-07: the first deposit is the bundle `xtaldist-decoder-k50` (1.9 GiB), assembled by
`tools/make_zenodo_bundle.py` with `SHA256SUMS.txt` and `MANIFEST.json`. It holds the three k=50 decoder weights and
their metadata, the retrieval index as `retrieval_index_k50.npz` (flat arrays, no pickled objects; converted from the
pickle below with `inversion/coord_diffusion/retrieval.py --to-npz`, identical on reload), the k=50 R_ext test cache
and the 950 evaluation rows, together with the smaller items of the table below: the R_ext flow generator, the
R-canonical caches, the R vs R_ext common test subset, the 10k JARVIS GNN embeddings and the completeness Task 3
inputs. With it the final decoder runs and the evaluation can be repeated without refeaturising. The k=50 train and
validation caches, the JARVIS MatterVial features and the linearity raw results are not in the first deposit; each is
regenerated with the script named in its row.

Lattice-recovery rerun (December 2026, `inversion/latfix_20261207/README.md`). The test cache in the deposit is
`INV/latfix_20261207/test_cache_k50_latfix.h5`, written by `inversion/latfix_20261207/make_test_cache_latfix.py`: the
cache below with `lattice_params` replaced on the 44 evaluation and held-out rows whose recovered cell changes with
the revised `recover_lattice` (cell volume from R_ext), i.e. the cells behind the paper's evaluation and held-out
numbers; every other dataset and row is identical. SHA-256
`4b8fd9d789f9de1ac9107ba2e55081fddb492bf4308ead8707b2b8fac9676bc5` (1,073,958,746 B, checked 2026-12-10).

Full list, about 16.3 GiB (10.0 GiB of it the k=50 R_ext caches). It holds what is needed to run the final decoder,
the latent-space experiments and the property-locality and linearity summaries without retraining or refeaturising.

| item | location on Lucia | size | how it is produced | used by | SHA-256 |
|---|---|---|---|---|---|
| N/SG classifier, k=50 (`best_model.pt`) | `INV/n_sg/checkpoints_n_sg_k50/best_model.pt` | 44.5 MiB | `inversion/n_sg/train_n_sg.py` via `inversion/n_sg/submit_train_n_sg_k50.sh`; config and history in `inversion/model_metadata/checkpoints_n_sg_k50/` | final decoder (`inversion/final_cc/run_staged_cc.sh`); claims "Inversion", "Inversion / final decoder", held-out, T3, latent, midpoint | `a603eb1e65c5f5165177f663b3b3aac15c400dc454daaa7a8217ee1bf5fde4e5` |
| Wyckoff ranker, k=50 with K-curriculum (`best_model.pt`) | `INV/wyckoff/checkpoints_wyckoff_ranker_k50_kcurr/best_model.pt` | 44.5 MiB | `inversion/wyckoff/train_wyckoff_ranker.py` via `inversion/scripts/submit_train_k50.sh wyckoff`; metadata in `inversion/model_metadata/` | final decoder; same claims as above | `7b4a8b8a7b1770be2b305646270cd0ae0c741747220562830f07ba51c751b78f` |
| Transport head, k=50 (`best_model.pt`) | `INV/transport/checkpoints_transport_k50/best_model.pt` | 58.5 MiB | `inversion/transport/train_transport.py` via `inversion/scripts/submit_train_k50.sh transport`; metadata in `inversion/model_metadata/` | final decoder; same claims as above | `24e6c6a237fe2e3ab29634ef4b57c9a8d744b5425aed807b9b3d134dddd9842d` |
| R_ext flow generator (`best.pt`, plus `train_log.csv`, 1.5 KiB) | `INV/latent/flow/ckpt/best.pt` | 53.9 MiB | `inversion/latent/flow/r_flow.py` (`submit_flow.sh`) | flow samples `flow_t0.4`, `flow_t0.4_s1`, `flow_t1.0`; claims "Inversion / latent space, generator", `l3_flow_dnn_ratio_t10` | `f13d1c5dda5a783535da06b4cbf5902d8e66f2b5bd7cc7d2d8406ac66eff748c` |
| k=50 R_ext caches, train / val / test (`*_full_mattervial_pca_d40_k50_klat50_compmattervial_nmf_cache.h5`) | `INV/common/cache/` | 8.0 GiB + 1.0 GiB + 1.0 GiB (10,739,419,644 B) | `inversion/scripts/rebuild_cache.py` via `inversion/scripts/submit_build_rext_k50_cache.sh`, from Alex-MP-20 | decoder training and every decoding run, retrieval index, midpoint, latent and held-out sets; all inversion claims | written at deposit time |
| Retrieval index, k=50 | `INV/common/cache/retrieval_index_k50.pkl` | 148.5 MiB | `inversion/coord_diffusion/retrieval.py` (`submit_retrieval.sh`) from `INV/coord_diffusion/data` | runs with the retrieval initialiser (`RETR=1`); `inversion/scripts/heldout_summary_20261126.py` | `6184ea1ff45f269d3d6918688c6617db618ee80b0737fbaa03e44f59c979266c` |
| R vs R_ext common test subset | `INV/common/cache/test_common_subset.npz` | 1.0 MiB | writer not identified; read by `inversion/n_sg/eval_common_subset.py` and `eval_common_subset_k200.py` | `common_subset_eval` claims (R vs R_ext comparison) | `a15a6f9a406f4b5101edb50bb8f89a7d5f734c8fa5d6f6a4274df5862fa88403` |
| R-canonical caches, train / val / test (`*_r_canonical_k50_cache.h5`) | `INV/cache/` | 237.3 + 15.0 + 14.9 MiB | `inversion/scripts/build_r_canonical_cache.py` (`submit_build_r_canonical_cache.sh`) | N/SG model on the reference R formulation (`checkpoints_n_sg_canonical`); `common_subset_eval` claims | train `ad6666114e0fc3fa7cef5a9c600afdcc1b4ace163f85f80d321b552301c0bfb5`, val `4084d9a7f099754b39532334a3dfb5262a94db9a9d4245b7a7ca50d33ff663bf`, test `d20fa62c955b13988d9b2162cfe40b6070f0218cad584609bb2ca46e212be677` |
| JARVIS-DFT MatterVial features | `XE/jarvis_evaluation/data/jarvis_dft_3d_mattervial_features.csv` | 3.5 GiB | MatterVial featurisation of the JARVIS-DFT 3D structures (May 2026; the producing script is not in this repository) | every property-locality run (`collaborator/jarvis_evaluation/`, `benchmarks/jarvis/`); claims `jarvis_*`, `e3_mae_gain` | written at deposit time |
| GNN node embeddings, 10k JARVIS subset | `XE/jarvis_evaluation/gnn_embeddings/gnn_embeddings_10k.h5` | 275.6 MiB | `collaborator/jarvis_evaluation/subset_gnn_embeddings.py` from the full embeddings (`benchmarks/jarvis/precompute_gnn_embeddings.py`) | "GNN Chamfer" row of the property-locality table, Wilcoxon tests | `cbf85e9775c3afce89cf28a66e2230eab9d461e9f3bae79d6987958c44bfc84a` |
| Linearity raw results (60 CSV) | `XE/E_linearity/task_{e9_strain,e10_displacement,e11ext_chemistry}/results/` | 576 + 599 + 567 MiB | `benchmarks/linearity/submit_*_linearity.sh` | `benchmarks/linearity/summarise_by_file.py` (writes `linearity_medians_by_file.csv`), `make_fig_linearity.py`; claims `linearity_paths`, `linearity_table` | written at deposit time |
| Completeness Task 3 inputs | `XE/E5_completeness/task3_composition_injectivity/results/{synthetic_formulas,real_compositions}.npz` | 77.0 + 73.9 MiB | `benchmarks/completeness/task3_composition_injectivity/enumeration/generate_formulas.py`, `real_sample/extract_compositions.py` (regenerable) | Tasks 3 and 4 of `benchmarks/completeness/`; claims in "Completeness and degeneracies" | synthetic `0dc72b273de2afd6f741c917cd49b2ecbe144d868df389a69d4bef870604d678`, real `ce93317208310a60240af467d61a9d8d48b846621c4d4fb992e6b0a0b9bd7549` |

Optional additions (comparison claims only, or intermediates that save compute).

| item | location on Lucia | size | how it is produced | used by | SHA-256 |
|---|---|---|---|---|---|
| k=200 R_ext caches, train / val / test (`*_full_mattervial_pca_d40_k200_klat200_compmattervial_v20261117_cache.h5`) | `INV/cache/` | 11.4 + 1.4 + 1.4 GiB (15,335,179,804 B) | `inversion/scripts/rebuild_cache.py` | k=200 (1,439-d) decoder comparison; results under `inversion/results/20261121/` | written at deposit time |
| k=200 N/SG classifier | `INV/n_sg/checkpoints_n_sg_v20261117/best_model.pt` | 76.2 MiB | `inversion/n_sg/` | k=200 comparison claims | `017875077fd8ae995ef5fa73c48a67349a4ca9d7110839604174602736023022` (MANIFEST) |
| k=200 Wyckoff ranker | `INV/wyckoff/checkpoints_wyckoff_ranker_v20261117_kcurr/best_model.pt` | 76.2 MiB | `inversion/wyckoff/` | k=200 comparison claims | `637d199efb550237c7a1bd4b2ff3a03ce35935c4175c4b72dc8eac6441662dc3` (MANIFEST) |
| k=200 transport head | `INV/transport/checkpoints_transport_v20261117/best_model.pt` | 90.2 MiB | `inversion/transport/` | k=200 comparison claims | `6abbd1d7931ab67ab283816eaa8d49857ffbc157498d1ffa444b2b78e316cb14` (MANIFEST) |
| N/SG classifier without lattice input (k=200) | `INV/n_sg/checkpoints_n_sg_v20261117_nolattice/best_model.pt` | 76.2 MiB | `inversion/n_sg/` | lattice ablation claims (`nsg_nolattice_test_metrics`) | `46e0020866edf6c06f450fd2d65868d22e3739ffef4b99e980e4cf6f828e9b11` (MANIFEST) |
| N/SG classifier on reference R | `INV/n_sg/checkpoints_n_sg_canonical/best_model.pt` | 7.0 MiB | `inversion/n_sg/train_n_sg_canonical.py` | `common_subset_eval` claims | `0a331269fb0392c96607118f46d35e24a14b5ad306df60cc27f9eed9c875bab4` (MANIFEST) |
| UMA / LeMat-Bulk intermediates | `INV/latent/l3/uma_lemat/refs.pkl`, `relax/` | 148.1 MiB + 159 MiB | `inversion/latent/uma_lemat.py` (stages `refs`, `relax`), `uma_relax.sh` | claims "Inversion / latent space, UMA and LeMat"; the small outputs (`summary.json`, `novelty.csv`, `uma_hull.csv`, `control.json`) are in git | refs.pkl `980626811e7d3cad7919497adf4d39e1afe6d008bf261ac410c2538c4865d341`; relax/ at deposit time |
| Wyckoff negative samples for ranker training | `S/manneback_xtaldist_inv/xtaldist_inv/cache/wyckoff_neg_{train,val,test}_full_mattervial_pca_d40_k200_klat200_compmattervial_cache_ma20_mc50000_to30.0_km256.pkl` (the k=50 names in `INV/cache/` are symlinks to these files) | 893 + 282 + 274 MiB | built on Manneback by the ranker training code (`inversion/wyckoff/`) | retraining the Wyckoff rankers only | written at deposit time |
| Retrieval source labels | `INV/coord_diffusion/data/` | 1.6 GiB | `inversion/coord_diffusion/extract_dataset.py` (`submit_extract.sh`) | input of the retrieval index builder (regenerable) | written at deposit time |
| L1 noisy caches | `INV/common/cache/l1/` | 4.1 GiB | `inversion/latent/l1_make_noisy_cache.py` (regenerable) | claims "Inversion / latent noise" (inputs) | written at deposit time |
| Lattice-recovery rerun caches | `INV/latfix_20261207/cache_eval_latfix.h5`, `heldout/cache_latfix.h5`, `t3/cache_latfix.h5`, `l1/test_l1_sigma*_k50_cache.h5`, `flow/<set>/l3_cache_latfix.h5` | 1.0 + 1.0 GiB + 6.9 MiB, L1 and sampled-set caches | copies of the original caches with the cells of the changed rows replaced (`make_cache.py`, `prep_l1_rerun.py`, `prep_flow_rerun.py` in `inversion/latfix_20261207/`; regenerable) | inputs of the rerun decodes; claims repointed to `inversion/results/20261209c/`, `20261209b/`, the graded and oracle results of December 2026 | written at deposit time |
| T3 generated-crystal cache and oracle fits | `INV/t3_generated/data/` (43 MiB, incl. `t3_cache.h5`), `INV/t3_generated/oracle/t3o_fit_final.jsonl` (28 MiB) | 71 MiB | `inversion/t3_generated/t3_build.py`, `oracle/` | claims "Inversion / generated crystals" (`t3_oracle_summary`) | written at deposit time |

## 2. Public inputs (download and cite)

| item | location on Lucia | size | upstream source | used by | SHA-256 of the local copy |
|---|---|---|---|---|---|
| Alex-MP-20 train / val / test parquet | `INV/data/alex_mp_20/` | 148.7 + 19.8 + 19.8 MiB | Alex-MP-20 split released with MatterGen (github.com/microsoft/mattergen, `datasets/alex_mp_20`), converted to parquet | all R_ext caches and decoder ground truth; `benchmarks/common/data_loading.py` (completeness, linearity); `ndutils/paths.py: ALEX_MP20_DIR`; claims `n15b_*`, e1/e4 and novelty claims | train `81eca8a6dd1e3e99a30f3efb94d23fb733bc6d5e0d62c6e082e21e4727f76e0d`, val `001dee2a0f799fecf167f5d4b5d02e6b875e0b7f6aef88dea2e997f60973df76`, test `ed2d62a3102b40b2a91f94f8e351d1d875f35305026d439b1a755a0727846a03` |
| MP-20 train / val / test CSV | `DEV/data/mp20/` | 129 MiB | MP-20 split of CDVAE / DiffCSP (github.com/txie-93/cdvae, `data/mp_20`); fetched with `scripts/download_mp20.py` of TransportNoveltyDistance | `ndutils/paths.py: MP20_DIR`; `b14_copy_fair.py`, `b15_formulations.py`, `b21_copy_exhaustive.py`, `b21_paper_numbers.py` | train `9c5a34b3684ff4b86d87a86c1c42298d1d28322ea0f03059d9e80ab6a2b729a7`, val `68e101e777c168429d84feb5bf1c5432f1a1b625884f72499c54c4d68e7ee73a`, test `6d63e5d7a607866d94014b3e8ae34f0b9f4d6a2b2332bbc50fd3ec976f487231` |
| xtalmet generated sets (ADiT, CDVAE, Chemeleon, DiffCSP, DiffCSP++, MatterGen; 10k structures each) | `DEV/data/xtalmet_models/*.pkl` | 90 MiB | Hugging Face dataset `masahiro-negishi/xtalmet` (fetched with `scripts/download_xtalmet_models.py` of TransportNoveltyDistance) | `ndutils/paths.py: XTALMET_DIR`; `run_prep_gensets.sh` builds `benchmarks/novelty_distance/data/gen_sets`; claims "Evaluation of generated crystals", b13/b14 | listed below the table |
| xtalmet MP phase diagram (`ppd-mp_all_entries_uncorrected_250618.pkl.gz`) | `DEV/data/xtalmet_phase_diagram/` | 167 MiB | xtalmet release (same Hugging Face dataset) | `benchmarks/novelty_distance/b13_pilot.py` (`PPD_PATH`), `b13_analyze.py`; b13 claims and `b14_summary.py` inputs | `5db50305a47fd3f312e43bf750ab88accf8ab3b9b95ce72f9e893ae3da1069c5` |
| JARVIS-DFT 3D structures and properties | `XE/jarvis_evaluation/data/jarvis_dft_3d_with_structures.csv` | 253.6 MiB | JARVIS-DFT 3D (`dft_3d`, jarvis-tools / figshare), exported to CSV with structures (75,993 entries; the export script and the exact release tag are not recorded in this repository) | every property-locality run; claims `jarvis_*`, "Property locality and linearity" | `563c1a8d19abb0e0224db1abff548de1e5d295b16895e73ced1e1d52e0abbae8` |
| LeMat-BulkUnique, PBE subset (16 parquet shards) | `S/ProtoCSP_priv/lemat_parquet_files/unique_pbe/` | 2.8 GiB | Hugging Face dataset `LeMaterial/LeMat-BulkUnique`, configuration `unique_pbe` | `inversion/latent/uma_lemat.py` (novelty against LeMat); claims "Inversion / latent space, UMA and LeMat" | not computed (public, versioned upstream) |
| Alexandria structures and energies (parquet) | `S/alexandria_full_db/alexandria_mv1_featurized/alexandria_parquet/` | 158.6 GiB | Alexandria database (alexandria.icams.rub.de), converted to parquet in the MatterVial project | `ndutils/paths.py: ALEX_PARQUET_DIR`; `b5_polymorph_stability.py`; claims `abs_polymorph_rho_R`, b5 | not computed |
| Alexandria per-atom MatterVial features | `S/alexandria_full_db/alexandria_mv1_featurized/alexandria_atomic_features/` | 125.7 GiB | MatterVial AtomicFeaturizer applied to Alexandria (MatterVial project, not public upstream; regenerable with MatterVial) | `ndutils/paths.py: ATOMIC_FEATURES_DIR`; `benchmarks/elemental_embeddings_benchmarking/run_all_phases.sh`, `run_t5_3_regen.sh`; `benchmarks/jarvis/run_*.sh`; the MatterVial-832 element embeddings of the reference R | not computed |
| UMA checkpoint `uma-m-1p1.pt` (UMA medium, version 1.1) | `S/vibroml_runs/01_codebase/VibroML/fairchem_models/uma-m-1p1.pt` | 10.0 GiB | Hugging Face `facebook/UMA` (gated, FAIR Chemistry licence) | `inversion/latent/uma_lemat.py` relaxations; claims "Inversion / latent space, UMA and LeMat" | not computed |
| eSEN-30M-OMAT checkpoint `esen_30m_omat.pt` | `S/vibroml_runs/01_codebase/VibroML/fairchem_models/esen_30m_omat.pt` | 345.6 MiB | Hugging Face `facebook/OMAT24` (gated) | `benchmarks/novelty_distance/b13_energy.py` (`ESEN_CKPT`), `run_b17_esen.sh`; b13_energy and b17 claims | not computed |
| MACE-MP-0b3 medium | `/path/to/user_home/.cache/mace/macemp0b3mediummodel` | 76 MiB | github.com/ACEsuit/mace-mp releases (`mace-mp-0b3-medium.model`), downloaded by `mace.calculators.mace_mp(model="medium")` | `b13_pilot.py`, `b13_energy.py`, `b12_gen_force_check.py`, `e14_mace_energies.py`; b13 claims | not computed |
| ecumetric model (`ecumetric_model.pt`, `ecumetric_scaler.npz`) | `xtaldist-dev/benchmarks/novelty_distance/data/ecumetric/` (git-ignored) | 51 MiB | Hugging Face `lab-cosmo/ecumetric` | `benchmarks/novelty_distance/featurize_ecumetric.py`, `run_b22_ecu.sh`; `b22_ecu` claims | model `317861b0075e656bb0af47ae0efa4e0b21523f71d28b22b5834c3c5265d4b3a2`, scaler `237079d15ec591949cb5831ec33d132b879dd1111ffcba081aea8d679fbbd7ee` |
| CFTD code and GNN checkpoint `checkpoints/gcn_mp20_petti.pt` | `DEV/external/cftd/` | 3.2 MiB | github.com/BAMeScience/cftd at commit `5bd0a8f64cdf1f144d0bc8f2bdc297a40020f23e` (2026-08-01); the checkpoint is tracked in the upstream repository | `ndutils/paths.py: CFTD_REPO, CFTD_GNN_CKPT, PETTIFOR_JSON`; `ot_metrics.py`, `featurize_learned.py`, `b14_score.py`, `b2_rescore.py`; claims "Generative evaluation CFTD" | checkpoint `b92c2ebfffb361e7e1014376bb9629dd19a422c72c5c925a1fee427ec7cd07a4` |
| TransportNoveltyDistance code and GNN checkpoint `checkpoints/gcn_mp20_hidden32.pt` | `DEV/external/TransportNoveltyDistance/` | 0.5 MiB | github.com/BAMeScience/TransportNoveltyDistance at commit `bfffcffedf0bcc201f18254c4c39ec0acb373813` (2026-08-10); the checkpoint is tracked in the upstream repository | `ndutils/paths.py: TNOVD_REPO, TNOVD_GNN_CKPT`; `ot_metrics.py`, `b1_*tnovd*`, `b11_*`, `b14_score.py`; TNovD claims | checkpoint `6f821754258fd9c2c5704833e8d25191cbacadcfc56748953b418e1474d9ced1` |
| MatterVial (package, editable install) | `S/MatterVial` | 2.3 GiB | github.com/rogeriog/MatterVial | `src/xtaldist/embeddings.py` (`Embedding.MATTERVIAL`), `src/xtaldist/baselines/learned.py`, `benchmarks/jarvis/precompute_gnn_embeddings.py`, `benchmarks/elemental_embeddings_benchmarking/phase5_dynamic_embeddings.py` | not applicable |

SHA-256 of the local xtalmet sets.

- adit.pkl `7aff7387d5c80dc6abca384c3832653f2b5263f1ab7e947be30d518039404a5b`
- cdvae.pkl `e89f8dc49d9b604bb2f57c14d37056f840845c5918be6dcd0cd5f187822488fe`
- chemeleon.pkl `6e5e4751f7012a6788164c547ee21df409cfb46422771d9017f7f62bfe781705`
- diffcsp.pkl `752a3163ab8a63ecf30ad7a4704d3b534e6fe040fe586caf51ba48036f742fed`
- diffcsppp.pkl `5634c56fe8277c6dc4c462a816841665dbc719701476f6b6a7a837733feda048`
- mattergen.pkl `03f5a20115b7fd35942374c80c0dc44cd9ffb8d94b87962af8ae495c95ede77e`

To place the public inputs on another machine, keep the relative layout below `DEV` (`data/mp20`,
`data/xtalmet_models`, `data/xtalmet_phase_diagram`, `external/cftd`, `external/TransportNoveltyDistance`,
`xtaldist_inv/data/alex_mp_20`) or set the environment variables listed in `README.md`.

## 3. Excluded

These items exist on Lucia but are not needed to check or regenerate a paper number, or are cheap to regenerate.

| item | location on Lucia | size | reason |
|---|---|---|---|
| Per-row decoder state of the final runs (`state_*`) | `INV/final_cc/state_{eval,heldout,t3}`, `INV/latent/state_*_final`, `INV/latent/results_l{1,2}_final*` (state part), `INV/midpoint/m2` (state part) | about 380 GiB (final_cc total), 160 GiB, 170 GiB, 29 GiB | rerun shortcut only; the `records.jsonl` outputs that the summaries read are in git under `inversion/results/raw/` |
| Superseded decoder runs and caches | `INV/pipeline_results_paper_*` state, `INV/heldout/wide/state_515`, `INV/diagnostics/lattice_fixes`, `INV/midpoint/m3`, `INV/old_cache`, `INV/common/cache/k50_mattervial832_comp`, untagged k=200 caches in `INV/cache/` | about 1 TiB | no claim depends on them (see `reports/repo_audit_20261128/B_inv.md`) |
| Superseded and debug checkpoints | other `INV/{n_sg,wyckoff,transport}/checkpoints_*`, epoch files inside the final checkpoint folders, `INV/checkpoints/`, `DEV/diagnostics/ranker_kcurr/run_*/*.pt` | several GiB | only `best_model.pt` of the models above is used |
| Manneback-built caches for the ranker diagnostics | `S/manneback_xtaldist_inv/xtaldist_inv/cache/` (other than the negative-sample pickles) | 16.6 GiB in total | read by `inversion/diagnostics/ranker_select/ranker_select.py`, whose JSON outputs are in git |
| Full 75,993 x 75,993 JARVIS distance matrices | `XE/jarvis_evaluation/results/distance_matrices/` | 112 GiB | May 2026 full-set run; no claim, figure or table uses them |
| 10k JARVIS distance matrices | `xtaldist-dev/benchmarks/jarvis/results/distance_matrices/` | 2.7 GiB | regenerable intermediates of the 10k evaluation (`benchmarks/jarvis/jarvis_evaluation.py`, `jarvis_r_eval.py`, `pettiforstr_eval.py`) |
| Full GNN embeddings | `XE/jarvis_evaluation/gnn_embeddings/gnn_embeddings_{full,ml39,orb}.h5` | 4.4 GiB | intermediates of `gnn_embeddings_10k.h5` |
| Novelty benchmark caches | `xtaldist-dev/benchmarks/novelty_distance/data/` (git-ignored part, including `gen_sets` 845 MiB, `features/`, `n13_full/`) | 6.0 GiB | regenerable from the xtalmet sets and MP-20 with the `run_*.sh` scripts in that folder; the result JSONs are in git |
| Polymorph metadata cache | `XE/elemental_embeddings_pipeline/elemental_embeddings/polymorph_metadata_cache.parquet` | 53 MiB | cache built from Alexandria by `b5_polymorph_stability.py` |
| Completeness duplicates file | `XE/E5_completeness/task1_schiemann_recovery/results_kseed50/task1_results.csv.with_duplicates` | 1.4 GiB | intermediate |
| Lattice-recovery rerun state and overlays | `INV/latfix_20261207/` (`flow/` 111 GiB, `l1/` 56 GiB, mostly decoder state; `merged_inv/`, `flow_inv/`: overlays of the run directory made of links and merged `records.jsonl` files, 0.3 GiB; superseded overlays `merged_inv_evalonly_20261208`, `merged_inv_noL1_20261209`) | about 170 GiB | rerun shortcut and assembly only; the summaries and results files that the claims read are in git |
| SLURM logs | `INV/logs_*`, `INV/*.out`, `XE/*/logs*`, `DEV/logs_e5/` | about 1.5 GiB | job records only |

## Notes

- The decoder weights listed under group 1 are the only checkpoints the final decoder loads
  (`inversion/final_cc/run_staged_cc.sh` passes `--nsg_checkpoint`, `--wyckoff_checkpoint` and
  `--transport_checkpoint` with these paths, relative to the run directory `INV`).
- The R_ext representation used by the decoder is the late-fusion k=50 / NMF-30 vector of 187 dimensions;
  the k=200 caches hold the 1,439-dimensional comparison representation.
- The `pca_d40` part of the cache file names refers to the per-site decoder target, not to the chemical
  AMD descriptor, which is PCA-15.
