# Reproducibility of the reported numbers

`claims.toml` lists every headline number of `Paper/paper_v6.tex` and `Paper/supplementary_v6.tex`
(field `v6` gives where the number is printed) with the data
file that holds it, the extraction rule, the expected value, the script that
writes the file, the command and arguments that produced it, the Python
environment, and the SLURM job when known.

| Task | Command (repository root) |
|---|---|
| Re-extract and check every number from the existing outputs (seconds) | `python reproducibility/check_claims.py` |
| Check a subset | `python reproducibility/check_claims.py e4_ e5_` |
| Check that every printed value is in the v6 text | `python reproducibility/check_claims.py --tex` |
| Regenerate the provenance table (`provenance_table.md`, `.csv`) | `python reproducibility/make_provenance_table.py` |
| Regenerate one result | run the `run` command of that claim, then `check_claims.py <id>` |

Data marked `external = true` lives outside the repository (resolved against
`$XTALDIST_EXTERNAL_ROOT`, default the parent of the repository) and is to be
deposited with the data. `status` records whether the paper text currently
matches the data (`match`), differs (`mismatch`), or has no identified source
(`untraced`); `check_claims.py` lists every non-matching claim with the value
to print.

Environments are those of `AGENTS.md` (`xtaldist_env` for CPU benchmarks,
`ML39` / `orb_env` for model-based featurisation).
