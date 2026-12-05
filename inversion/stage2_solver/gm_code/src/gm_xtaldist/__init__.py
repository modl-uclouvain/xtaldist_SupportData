from .amd import amd_distance, shape_distance
from .core import calculate_distance, distance_matrix, amd_vector
from .embeddings import Embedding
from .projection import project, project_from_matrix
from .representation import (
    CrystalRep,
    structure_to_rep,
    representation_vector,
    site_species,
    recover_n,
    recover_composition,
    recover_composition_amounts,
    decode_species,
)
from .lattice import (
    lattice_amd,
    lattice_amd_primitive,
    primitive_lattice,
    reciprocal_amd,
    reciprocal_cell,
    d_hkl_from_reciprocal_amd,
    d_hkl_spacings,
    recover_lattice,
    recover_lattice_from_rep,
)

__all__ = [
    "calculate_distance",
    "distance_matrix",
    "amd_vector",
    "amd_distance",
    "shape_distance",
    "Embedding",
    "project",
    "project_from_matrix",
    # representation R
    "CrystalRep",
    "structure_to_rep",
    "representation_vector",
    "site_species",
    "recover_n",
    "recover_composition",
    "recover_composition_amounts",
    "decode_species",
    # bare-lattice descriptors & spglib-free primitive recovery
    "lattice_amd",
    "lattice_amd_primitive",
    "primitive_lattice",
    "reciprocal_amd",
    "reciprocal_cell",
    "d_hkl_from_reciprocal_amd",
    "d_hkl_spacings",
    "recover_lattice",
    "recover_lattice_from_rep",
]
