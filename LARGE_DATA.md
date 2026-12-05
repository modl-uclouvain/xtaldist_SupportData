# Large-data deposition plan

This file is a placeholder for the public deposition plan. The detailed inventory is maintained in the private development workspace until the public deposit is finalised.

The following artefact classes are not yet included in this repository:

1. trained decoder weights;
2. `R_ext` representation caches;
3. full and partial distance matrices;
4. large generated-structure sets;
5. raw per-structure decoder state;
6. large public input datasets that should be downloaded from upstream sources;
7. proprietary or gated machine-learning-potential checkpoints.

Before public release, each class should be assigned one of three treatments:

- regenerate with scripts in this repository;
- download from the original upstream source;
- download from an immutable archive with a DOI.

Do not commit files over GitHub's ordinary 100 MB file-size limit without an explicit Git-LFS or external-archive decision.
