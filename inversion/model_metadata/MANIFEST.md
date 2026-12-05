# Model weights used in the paper (not in git)

Weights live on Lucia under `/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv`; copy them to the same relative paths to run the decoder. Each model's config, training history and test metrics are in `inversion/model_metadata/<model dir>/`.

| Model | Path (relative to xtaldist_inv working copy) | Size | SHA-256 of best_model.pt |
|---|---|---|---|
| checkpoints_n_sg_v20261117 | n_sg/checkpoints_n_sg_v20261117/best_model.pt | 77M | 017875077fd8ae995ef5fa73c48a67349a4ca9d7110839604174602736023022 |
| checkpoints_n_sg_k50 | n_sg/checkpoints_n_sg_k50/best_model.pt | 45M | a603eb1e65c5f5165177f663b3b3aac15c400dc454daaa7a8217ee1bf5fde4e5 |
| checkpoints_n_sg_canonical | n_sg/checkpoints_n_sg_canonical/best_model.pt | 7.1M | 0a331269fb0392c96607118f46d35e24a14b5ad306df60cc27f9eed9c875bab4 |
| checkpoints_n_sg_v20261117_nolattice | n_sg/checkpoints_n_sg_v20261117_nolattice/best_model.pt | 77M | 46e0020866edf6c06f450fd2d65868d22e3739ffef4b99e980e4cf6f828e9b11 |
| checkpoints_wyckoff_ranker_v20261117_kcurr | wyckoff/checkpoints_wyckoff_ranker_v20261117_kcurr/best_model.pt | 77M | 637d199efb550237c7a1bd4b2ff3a03ce35935c4175c4b72dc8eac6441662dc3 |
| checkpoints_wyckoff_ranker_k50_kcurr | wyckoff/checkpoints_wyckoff_ranker_k50_kcurr/best_model.pt | 45M | 7b4a8b8a7b1770be2b305646270cd0ae0c741747220562830f07ba51c751b78f |
| checkpoints_transport_v20261117 | transport/checkpoints_transport_v20261117/best_model.pt | 91M | 6abbd1d7931ab67ab283816eaa8d49857ffbc157498d1ffa444b2b78e316cb14 |
| checkpoints_transport_k50 | transport/checkpoints_transport_k50/best_model.pt | 59M | 24e6c6a237fe2e3ab29634ef4b57c9a8d744b5425aed807b9b3d134dddd9842d |

Data caches (not in git, 53 GB): `xtaldist_inv/cache/*_v20261117_cache.h5` (k=200), `xtaldist_inv/common/cache/*_k50_klat50_compmattervial_nmf_cache.h5` (k=50), `xtaldist_inv/common/cache/test_common_subset.npz`, negative-sample pickles `xtaldist_inv/cache/wyckoff_neg_*.pkl`. Pipeline per-row state (`pipeline_results_paper_*/**/state`, ~350 GB) is not kept in git; records and summaries are in `inversion/results/`.
