# Attribution

Origin. `xtaldist_GM_stage2_solver.tar.gz`, received from G.-M. Rignanese (UCLouvain) by e-mail on
2026-11-29 and kept in `GM_feedback_29-11/` of the development tree. Author of the code, the
analysis scripts, the cell list and the raw results in this directory is G.-M. Rignanese.
Copied into this repository on 2026-11-30. Licence and credit line to be confirmed with the author
(DESIGN_solver.md, open question 1).

Files and their source in the bundle.

| here | bundle |
|---|---|
| `src/gm_xtaldist/{__init__,amd,augmented,core,embeddings,io,lattice,projection,representation}.py` | `Code/src/xtaldist/` |
| `src/gm_xtaldist/jax/{__init__,bridge,descriptor,invert}.py` | `Code/src/xtaldist/jax/` |
| `ablation_analysis.py`, `heldout_analysis.py`, `heldout_cells.csv`, `heldout_ablation.jsonl` | `Experiments/jax/` |
| `data/mod_petti.json`, `data/substitution.dat`, `data/substitution.dat.element_count` | `xtaldist-dev/data/` (the bundle's `Code/data/*` are dangling symlinks; `mod_petti.json` is byte-identical to the bundle's original) |

Change. The file contents are verbatim. The only change is the package directory name
(`xtaldist` to `gm_xtaldist`), so that it does not shadow the `xtaldist` package of this
repository. The package uses relative imports only, so no line was edited.

Not copied. `blueprint_reconstruct.py` and `blueprint_ablation.py` (the functions used are ported to
`../gm_port.py` with line references), `mace_motif_solver.py` (builds a CPU calculator at import;
replaced by `../mace_calc.py`), `heldout_select.py`, the development-set files and `DECODER_NOTES.md`.
