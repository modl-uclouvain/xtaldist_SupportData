# xtaldist_SupportData

Supporting data and reproducibility material for the AAMD crystal-distance paper.

This repository is the paper-facing companion to the code repository:

```text
https://github.com/rogeriog/xtaldist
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

## Current data policy

Files directly referenced by `claims.toml` are included when they are ordinary GitHub-sized files. The largest such file is below 30 MB. Large reproducibility artefacts are currently excluded pending a Zenodo/Git-LFS decision, including:

- full feature and distance matrices;
- representation caches;
- trained decoder weights;
- large raw generated-structure sets;
- large externally distributed datasets and model checkpoints.

The regeneration scripts identify these inputs. Before publication, this README should point to immutable archives or download instructions for each remaining artefact.

## Relationship to the code repository

The reusable package and reference decoder implementation live in `rogeriog/xtaldist`. This repository intentionally contains experiment scripts and outputs, not the package source. Install `xtaldist` first, then run the scripts here with the environment variables and input locations documented by the scripts.
