# Cross-check against the reference AMD package

`amd_reference_check.py` compares `xtaldist`'s geometric AMD with the `average-minimum-distance` package
(Widdowson et al., MATCH 2022), which is used for the AMD and PDD baselines of the paper (version 1.6.1, see `envs/`).

| check | result with amd 1.6.1 | result with amd 2.0.0a1 |
|---|---|---|
| 1. `compute_amd` at chemical weight 0 vs `amd.AMD`, xtaldist test CIFs + 3 random cells, k = 20 and 100 (20 cases) | equal to rounding, largest difference 6e-15 | same |
| 2. same lattice in skewed bases, one point per cell (120 cases) | `amd` wrong in 107, by up to 182%; `xtaldist` right in all | both right in all |

Check 1 is also a unit test of the package: `tests/test_amd_reference.py` in `modl-uclouvain/xtaldist`. It supports the statement that
R reduces to the AMD when the chemical weight is 0.

Check 2 shows a limitation of `amd` 1.6.1: its neighbor search stops too early when the cell is strongly skewed, so the same lattice
written in another basis can give a different AMD/PDD
([issue #3](https://github.com/dwiddo/average-minimum-distance/issues/3)). It is fixed in 2.0.0a1 on GitHub, not yet on PyPI.
Reducing the cell first avoids it. **The paper's results are not affected**: the cells used are reduced or close to it.
Of the 10,000 JARVIS structures, 1 changes (0.06% at k = 100). Of the 35,000 xtalmet test and generated structures, none changes.
Of the 27,136 MP-20 training structures, 1 changes (0.067%), and it is never compared in the copy-detection benchmark.
The 2,533 inputs of the generator reward-signal script do not change either. (JARVIS: xtalspace check; the other counts: check of
29 December 2026 in the development repository, `reports/v6/amd_reduction_check_20261229`.)

## Running

```bash
pip install average-minimum-distance==1.6.1 pymatgen   # plus xtaldist
python amd_reference_check.py --cifs <xtaldist>/tests/cifs > results/amd_reference_check_amd1.6.1.txt
```

At commit `d3095a0`, 2.0.0a1 does not import as committed: `amd/__init__.py` imports a `WeightedVectors` module that is not in the
repository. `results/amd_reference_check_amd2.0.0a1.txt` was produced from that source with this one import line removed.
