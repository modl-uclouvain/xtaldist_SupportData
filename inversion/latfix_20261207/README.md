# Lattice-recovery rerun (December 2026)

The decoder recovers the primitive cell from the lattice block of `R_ext` with `xtaldist.lattice.recover_lattice`.
In December 2026 this function was replaced by a revised version (successive-minima seeds, exact adaptive
enumeration, polish) and the cell volume stored in `R_ext` (`lc_lat**3`) is now passed to it. The revised function
returns a cell for every vector tested, where the previous one returned none for some, and returns a different
(correct) cell for some elongated lattices.

Every result of the paper that depends on recovered cells was brought up to date by rerunning only the rows whose
recovered cell changes, and merging those reruns into the original runs. A row whose cell does not change (same
lattice, possibly in another basis) decodes to the same structure; this was checked on ten control rows per set,
which were rerun and reproduced the original outcome (40 of 40 flow controls identical, 79 of 80 noise-test controls,
the remaining one failing in both runs).

## Steps

All scripts run from the run directory (the root that holds `latent/`, `final_cc/`, `heldout/`, ...).

1. **Which rows change.** `recompute_lattice.py` / `score_and_select.py` (evaluation, held-out and generated-crystal
   sets) and `census_l1_l3.py` (noise test and sampled sets) recover every cell with the revised function and classify
   each row as unchanged, changed, newly recovered or lost. `census_from_latres.py` builds the same census from the
   cells of `lat_residual_all.py`.
2. **Rerun caches.** `make_cache.py`, `prep_l1_rerun.py`, `prep_flow_rerun.py` copy each cache with the cells of the
   changed rows replaced, and write the row lists (changed rows plus ten controls).
3. **Decoder reruns.** `submit_rerun.sh` / `run_rerun.sh` (evaluation, held-out, generated crystals),
   `submit_l1_rerun.sh` (noise test) and `submit_flow_rerun.sh` (sampled sets) run the decoder of the paper on those
   rows.
4. **Merge.** `build_merged.py` builds an overlay of the run directory in which the records of the changed rows are
   replaced by the reruns; every other file links to the original. `overlay_oracles.py` adds the oracle refits
   (true space group and Wyckoff assignment given; `heldout/oracle/t1_fit.py`, `t3_generated/oracle/t3o_fit.py`,
   `stage2_solver/rows_latfix.py` with `oracle_ours.py` / `oracle_relax.py` / `oracle_polish.py`, using the
   `--cache`, `--state-root` and `--transport` options for the rerun cells and the transport recomputed on them).
   The summaries of the paper are then produced unchanged on the overlay
   (`inversion/scripts/run_inversion_summaries.sh` and the summary scripts named in `reproducibility/claims.toml`).
5. **Sampled sets (generation).** `build_flow_overlay.py` (and `add_set_overlay.py` for the Gaussian baseline) build
   the corresponding overlay for the flow and sampler sets; `run_flow_analysis.sh` runs the analysis on the changed
   rows only: `latent/l3_analyse_reuse.py` (per-row analysis of the changed rows, original values for the others,
   uniqueness recomputed on the merged set; validated by reproducing the original analysis when the control rows are
   treated as changed) and `latent/seed_hard.py` (site hardening and solid-solution orderings of the changed rows;
   pool structures already scored and relaxed are reused by exact identity), followed by the unchanged
   `g1_generators.py` and `mp20_score.py` stages. `lat_residual_all.py` recomputes the lattice residual of every sampled
   vector.

`JOBS.txt` records the SLURM jobs of the rerun.
