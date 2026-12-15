# xtaldist_SupportData

Supporting data and reproducibility material for the AAMD crystal-distance paper.

This repository is the paper-facing companion to the code repository:

```text
https://github.com/modl-uclouvain/xtaldist
```

It contains the machine-readable provenance registry, experiment scripts, small and intermediate result files needed by the registry, and environment specifications. Large caches, feature matrices, distance matrices, trained decoder weights, and bulky raw inputs are not committed here yet; their deposition strategy is still being finalised.

## Provenance registry

The central registry is:

```text
reproducibility/claims.toml
```

Each claim records a paper quantity, the file from which it was extracted, the extraction expression, the expected numerical value, and its manuscript location. The checker re-evaluates the extraction expressions rather than trusting copied values.

Run the data-backed checks from the repository root:

```bash
python reproducibility/check_claims.py
```

The manuscript text check (`--tex`) is intentionally not self-contained here because the manuscript remains in the private development repository until submission.

## Layout

| path | contents |
|---|---|
| `reproducibility/` | claims registry, checker, provenance table generator, registration utilities |
| `benchmarks/` | benchmark scripts and claim-referenced result files |
| `inversion/` | decoder evaluation, inversion, latent-space, generation, and solver scripts/results |
| `collaborator/` | small collaborative comparison scripts/results used by registered claims |
| `envs/` | conda/pip environment specifications used for regeneration |

## Large data

`LARGE_DATA.md` lists every data item behind the paper's numbers that is not stored in git: our artefacts, the public
inputs to download from their upstream sources, and the intermediates that are deliberately excluded, each with its
size, producing script, dependent claims and checksum. The first Zenodo deposit, `xtaldist-decoder-k50` (DOI
10.5281/zenodo.25093884), holds the decoder weights and metadata, the retrieval index, the k = 50 `R_ext` test cache, the
950 evaluation rows, the flow generator, the R-canonical caches, the 10k JARVIS GNN embeddings and the completeness
inputs; every other item is regenerated with the script named in its row. No file in this repository
exceeds 30 MB.

## Lattice-recovery rerun

The decoder recovers each cell from the lattice block of `R_ext` with `xtaldist.lattice.recover_lattice`, which was
revised in December 2026 (successive-minima seeds, exact enumeration of lattice vectors, the cell volume stored in
`R_ext` passed to the fit). Every result that depends on recovered cells was brought up to date by rerunning the rows
whose cell changes and merging them into the original runs; unchanged rows were checked with control reruns. The
scripts and the order in which they run are described in `inversion/latfix_20261207/README.md`. The results files
of the paper are the merged ones (for example `inversion/results/20261209c/`); earlier dated folders are kept for the
record.

## Relationship to the code repository

The reusable package and reference decoder implementation live in `modl-uclouvain/xtaldist`. This repository intentionally contains experiment scripts and outputs, not the package source. Install `xtaldist` first, then run the scripts here with the environment variables and input locations documented by the scripts.

## How this repository is produced

The scripts and results are exported from the authors' development repository by an export script with explicit
include and exclude rules. Cluster paths and the SLURM account are replaced by placeholders (`/path/to/...`,
`YOUR_SLURM_ACCOUNT`); set them to local values before running a submission script. Paths ending in `xtaldist-dev/src`
refer to the source directory of a checkout of the code repository; with `xtaldist` installed (`pip install .` in
that checkout) the `PYTHONPATH` lines can be dropped. Element tables are read through `xtaldist.embeddings.DATA_DIR`.

## Citation

If you use these scripts or data, please cite the paper (citation metadata in `CITATION.cff`):

> R. Almeida Gouvêa, A. Babu, A. Anjum and G.-M. Rignanese, An Interpretable and Invertible Structure–Chemistry Distance for Crystals, arXiv:2612.22052 (2026). https://arxiv.org/abs/2612.22052

```bibtex
@misc{almeidagouvea2026xtaldist,
  title         = {An Interpretable and Invertible Structure--Chemistry Distance for Crystals},
  author        = {Almeida Gouv{\^e}a, Rog{\'e}rio and Babu, Anand and Anjum, Anfal and Rignanese, Gian-Marco},
  year          = {2026},
  eprint        = {2612.22052},
  archivePrefix = {arXiv},
  primaryClass  = {cond-mat.mtrl-sci},
  doi           = {10.48550/arXiv.2612.22052},
  url           = {https://arxiv.org/abs/2612.22052}
}
```

The decoder and generator weights are cited as the Zenodo deposit https://doi.org/10.5281/zenodo.25093884.

## License

Scripts are released under the MIT License; data, results and documentation under CC BY 4.0. See `LICENSE`.
