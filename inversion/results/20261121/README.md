# Inversion results copied into the repository (2026-11-21)

Copies of result files produced outside this repository, so the numbers registered in
`reproducibility/claims.toml` can be checked from the repository alone. Producers
(scripts in the `xtaldist_inv` repository, branch `tripartite-manneback`, or in the
`diagnostics/` working directory next to it):

| File | Producer | Job |
|---|---|---|
| ranker_select_kcurr.json | inversion/diagnostics/ranker_select/ranker_select.py --sets k200_kcurr k50_kcurr | 17114332 |
| ranker_select.json | inversion/diagnostics/ranker_select/ranker_select.py (pre-fix rankers) | 17062595 |
| eval_k200.json, eval_k50.json | inversion/diagnostics/ranker_kcurr/eval_k_compare.py | 17100615 |
| lattice_recovery_test.json | inversion/diagnostics/lattice_recovery/check_lattice_recovery.py | 17114853 |
| common_subset_eval_k200.json | inversion/n_sg/eval_common_subset_k200.py | 17114605 |
| common_subset_eval.json | inversion/n_sg/eval_common_subset.py (k=50 R_ext and R) | 17039170 |
| retrieval_baseline.json, train_test_overlap.json | inversion/diagnostics/retrieval/inv_retrieval_overlap.py | 17116844 |
| recon_strat_*_t900, recon_summary_*_t900.json | inversion/run_i4_staged.sh STAGE=recon TIMEOUT=900 STATE_FROM=pipeline_results_paper_v20261117 | 17127129 |
| diag_fit_n11_n12.json (DIAGNOSTIC: settings truelat* use the true cell; not a pipeline result) | inversion/diagnostics/recon_fit/diag_fit.py | 17127185 |
