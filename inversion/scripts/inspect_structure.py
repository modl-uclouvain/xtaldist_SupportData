"""
Inspect a single structure from the validation set to understand Wyckoff positions.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from pymatgen.core import Structure, Lattice
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
import sys

sys.path.insert(0, str(Path(__file__).parent))

from wyckoff_database_real import get_real_wyckoff_database
from wyckoff_masks import IDX_TO_WYCKOFF

# Load structure from parquet
DATA_DIR = Path(__file__).parent / "data" / "alex_mp_20"
VAL_PARQUET = DATA_DIR / "val.parquet"

# Use structure 10 from the evaluation (idx=57565)
STRUCTURE_IDX = 57565

print("=" * 70)
print(f"Inspecting structure idx={STRUCTURE_IDX}")
print("=" * 70)

# Load parquet
df = pd.read_parquet(VAL_PARQUET, columns=["positions", "cell", "atomic_numbers", "material_id"])
df = df[df["atomic_numbers"].apply(len) >= 2].reset_index(drop=True)

row = df.iloc[STRUCTURE_IDX]
material_id = row.get('material_id', f'idx_{STRUCTURE_IDX}')
print(f"\nMaterial ID: {material_id}")

# Build pymatgen structure
cell = np.array([list(v) for v in row["cell"]], dtype=float)
positions = np.array([list(v) for v in row["positions"]], dtype=float)
atomic_numbers = np.array(row["atomic_numbers"], dtype=int)

lattice = Lattice(cell)
structure = Structure(lattice=lattice, species=atomic_numbers, coords=positions, coords_are_cartesian=True)

print(f"\nStructure info:")
print(f"  Formula: {structure.composition.reduced_formula}")
print(f"  Number of atoms: {len(structure)}")
print(f"  Lattice: {lattice}")

# Analyze symmetry
analyzer = SpacegroupAnalyzer(structure, symprec=0.1)
symm_data = analyzer.get_symmetry_dataset()
sg_number = analyzer.get_space_group_number()
sg_symbol = analyzer.get_space_group_symbol()

print(f"\nSymmetry:")
print(f"  Space Group: {sg_number} ({sg_symbol})")
print(f"  International: {symm_data.international}")

# Get Wyckoff positions
wyckoff_letters = symm_data.wyckoffs
equivalent_atoms = symm_data.equivalent_atoms

print(f"\nWyckoff analysis (from pymatgen):")
print(f"  Total atoms: {len(structure)}")
print(f"  Number of distinct orbits: {len(set(equivalent_atoms))}")

# Group by orbit
orbits = {}
for i, (letter, orbit_id) in enumerate(zip(wyckoff_letters, equivalent_atoms)):
    if orbit_id not in orbits:
        orbits[orbit_id] = {'letter': letter, 'atoms': [], 'element': str(structure[i].specie)}
    orbits[orbit_id]['atoms'].append(i)

print(f"\nDistinct Wyckoff orbits:")
total_atoms_from_orbits = 0
for orbit_id, info in sorted(orbits.items()):
    letter = info['letter']
    element = info['element']
    n_atoms = len(info['atoms'])
    total_atoms_from_orbits += n_atoms

    # Get multiplicity from Wyckoff database
    wyckoff_db = get_real_wyckoff_database()
    mult = wyckoff_db.get_multiplicity(sg_number, letter)

    print(f"  Orbit {orbit_id}: Wyckoff {letter}, {n_atoms} atoms, element={element}, multiplicity={mult}")

print(f"\nSum of atoms from orbits: {total_atoms_from_orbits}")
print(f"Total atoms in structure: {len(structure)}")
print(f"Match: {total_atoms_from_orbits == len(structure)}")

# Now compute what the dataset stores
print(f"\n{'=' * 70}")
print("Dataset representation (what alexandria_dataset.py stores):")
print(f"{'=' * 70}")

# Count orbits (not atoms)
orbit_counts = {}
for orbit_id, info in orbits.items():
    letter = info['letter']
    orbit_counts[letter] = orbit_counts.get(letter, 0) + 1

print(f"\nWyckoff histogram (orbit counts):")
for letter in sorted(orbit_counts.keys()):
    count = orbit_counts[letter]
    mult = wyckoff_db.get_multiplicity(sg_number, letter)
    atom_equiv = count * mult
    print(f"  {letter}: {count} orbit(s) × mult={mult} = {atom_equiv} atoms")

# Verify the dataset's N vs Wyckoff sum
dataset_N = len(structure)
dataset_wyckoff_sum = sum(orbit_counts[l] * wyckoff_db.get_multiplicity(sg_number, l) for l in orbit_counts)

print(f"\nDataset N (atom count): {dataset_N}")
print(f"Sum(Wyckoff × multiplicity): {dataset_wyckoff_sum}")
print(f"Match: {dataset_N == dataset_wyckoff_sum}")

# What the model would predict
print(f"\n{'=' * 70}")
print("What the model predicts:")
print(f"{'=' * 70}")
print(f"  N: {dataset_N} (atom count)")
print(f"  Wyckoff histogram: {orbit_counts} (orbit counts)")
print(f"  If model predicts Wyckoff correctly, reconstruction would use:")
print(f"    Σ(orbit_count × multiplicity) = {dataset_wyckoff_sum} atoms")
print(f"  But N = {dataset_N}, so there's a mismatch!")

# Show the histogram format used in the dataset
hist = np.zeros(27, dtype=int)
for letter, count in orbit_counts.items():
    idx = IDX_TO_WYCKOFF.get(letter, 0)
    hist[idx] = count

print(f"\nDataset Wyckoff histogram (27-dim vector):")
nonzero = [(IDX_TO_WYCKOFF[i], hist[i]) for i in range(27) if hist[i] > 0]
for letter, count in nonzero:
    mult = wyckoff_db.get_multiplicity(sg_number, letter)
    print(f"  idx={IDX_TO_WYCKOFF.get(letter, '?')}, letter={letter}, count={count}, mult={mult}, atoms={count*mult}")
