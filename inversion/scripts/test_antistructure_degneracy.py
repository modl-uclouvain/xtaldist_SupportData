import numpy as np
import itertools
from pymatgen.core import Structure, Lattice

def generate_cifs_with_pymatgen(pos, species_orig, species_anti, L):
    """
    Generates the CIF files for the Original Structure and the Antistructure
    using pymatgen, saving them directly to the local directory.
    """
    lattice = Lattice.from_parameters(a=L, b=L, c=L, alpha=90, beta=90, gamma=90)
    
    struct_orig = Structure(lattice, species_orig, pos, coords_are_cartesian=True)
    struct_orig.to(filename="original_structure.cif", fmt="cif")
    
    struct_anti = Structure(lattice, species_anti, pos, coords_are_cartesian=True)
    struct_anti.to(filename="antistructure.cif", fmt="cif")
    
    print("\n[REFEREE NOTE: Successfully generated 'original_structure.cif' and 'antistructure.cif' using pymatgen.]")

def generate_supercell(pos, embeddings, species, L):
    """
    Generates a 3x3x3 supercell to ensure enough neighbors for k=15.
    """
    shifts = np.array(list(itertools.product([-1, 0, 1], repeat=3))) * L
    
    supercell_pos = []
    supercell_embed = []
    supercell_species = []
    
    for shift in shifts:
        for p, e, s in zip(pos, embeddings, species):
            supercell_pos.append(p + shift)
            supercell_embed.append(e)
            supercell_species.append(s)
            
    return np.array(supercell_pos), np.array(supercell_embed), supercell_species

def compute_distances(pos, embed, species, supercell_pos, supercell_embed, supercell_species, w, k):
    """
    Computes the Pointwise Distance Distribution (PDD) and Average Minimum Distance (AMD)
    for a given chemical weight w.
    """
    n_atoms = len(pos)
    pdd = []
    pdd_species_pairs = []
    
    for i in range(n_atoms):
        dist_geom_sq = np.sum((pos[i] - supercell_pos)**2, axis=1)
        dist_chem_sq = (embed[i] - supercell_embed)**2
        
        # Augmented distance formula: d_w = sqrt((1-w)*r^2 + w*e^2)
        d_w = np.sqrt((1 - w) * dist_geom_sq + w * dist_chem_sq)
        
        # Filter out the self-distance (distance extremely close to 0)
        valid_indices = np.where(d_w > 1e-8)[0]
        d_w_valid = d_w[valid_indices]
        species_valid = np.array(supercell_species)[valid_indices]
        
        # Sort distances to find the k nearest neighbors
        sorted_args = np.argsort(d_w_valid)
        k_nearest_dists = d_w_valid[sorted_args][:k]
        k_nearest_species = species_valid[sorted_args][:k]
        
        pdd.append(k_nearest_dists)
        
        # Record the pair identity for printing
        pair_identities = [f"{species[i]:>2}-{target:<2}" for target in k_nearest_species]
        pdd_species_pairs.append(pair_identities)
        
    pdd = np.array(pdd)
    amd = np.mean(pdd, axis=0)
    
    return pdd, pdd_species_pairs, amd

def compute_gaussian_block_detailed(pos, species, supercell_pos, supercell_embed, supercell_species, L, a0, sigmas=[0.5, 1.0]):
    """
    Computes the absolute chemistry Gaussian block explicitly, recording all 
    significant pairwise interaction terms to show how the sum is built.
    """
    n_atoms = len(pos)
    p_mean = np.mean(supercell_embed)
    c_terms = []
    details = {sigma: [] for sigma in sigmas}
    
    for sigma in sigmas:
        c_val_total = 0.0
        denominator = (a0 * sigma)**2
        
        sigma_details = []
        for i in range(n_atoms):
            dist_geom_sq = np.sum((pos[i] - supercell_pos)**2, axis=1)
            weights = np.exp(-dist_geom_sq / denominator)
            
            atom_terms = []
            for j in range(len(supercell_pos)):
                weight = weights[j]
                
                # Only show and calculate terms that mathematically contribute meaningfully
                # (filtering out near-zero tails of the Gaussian curve for clarity)
                if weight > 1e-5:
                    chem_term = supercell_embed[j] - p_mean
                    term_val = weight * chem_term
                    c_val_total += term_val
                    
                    dist = np.sqrt(dist_geom_sq[j])
                    pair_label = f"{species[i]:>2}-{supercell_species[j]:<2}"
                    
                    atom_terms.append(
                        f"    Pair {pair_label} | Dist: {dist:6.4f} | Gaussian Wt: {weight:8.6f} | (p_j - p_mean): {chem_term:+5.1f} | Term = {term_val:+9.6f}"
                    )
            
            sigma_details.append((i, species[i], atom_terms))
            
        c_terms.append(c_val_total / n_atoms)
        details[sigma] = sigma_details
        
    return c_terms, details

def print_results(title, pdd, pdd_pairs, amd):
    """
    Formats and prints the PDD and AMD arrays explicitly without abridging.
    """
    print(f"\n{'='*90}")
    print(f" {title} ")
    print(f"{'='*90}")
    
    print("\n--- POINTWISE DISTANCE DISTRIBUTION (PDD) ---")
    for i in range(len(pdd)):
        print(f"\nCentral Atom {i}:")
        for neighbor_idx in range(len(pdd[i])):
            dist_val = pdd[i][neighbor_idx]
            pair_label = pdd_pairs[i][neighbor_idx]
            print(f"  Neighbor {neighbor_idx + 1:2d} | Pair: {pair_label} | Distance: {dist_val:.4f}")
            
    print("\n--- AVERAGE MINIMUM DISTANCE (AMD) ---")
    for neighbor_idx in range(len(amd)):
        print(f"  Average Neighbor {neighbor_idx + 1:2d} Distance: {amd[neighbor_idx]:.4f}")

def print_gaussian_details(title, c_vals, details, sigmas):
    """
    Prints the step-by-step breakdown of the Gaussian absolute chemistry block.
    """
    print(f"\n{'='*90}")
    print(f" {title} - DETAILED GAUSSIAN LATTICE SUM")
    print(f"{'='*90}")
    
    for idx, sigma in enumerate(sigmas):
        print(f"\n--- Width sigma = {sigma:.1f} ---")
        for central_idx, central_spec, atom_terms in details[sigma]:
            print(f"\n  Central Atom {central_idx} ({central_spec}):")
            for term_line in atom_terms:
                print(term_line)
        print(f"\n  => Final averaged c_{idx} for sigma={sigma:.1f}: {c_vals[idx]:+10.6f}")

def main():
    # ---------------------------------------------------------
    # 1. Define the System
    # ---------------------------------------------------------
    L = 10.0
    k = 15
    
    # 4 clustered coordinates near the center
    clustered_coords = [[4.0, 4.0, 4.0], [4.0, 6.0, 4.0], [6.0, 4.0, 4.0], [6.0, 6.0, 4.0]]
    # 4 spread coordinates near the edges
    spread_coords = [[0.0, 0.0, 0.0], [0.0, 0.0, 5.0], [0.0, 5.0, 0.0], [5.0, 0.0, 0.0]]
    
    pos = np.array(clustered_coords + spread_coords)
    
    # Absolute chemical embeddings (Pettifor-like scalar)
    embed_Au = 1.0
    embed_Ag = -1.0
    
    # ORIGINAL STRUCTURE: Au clustered, Ag spread
    species_orig = ['Au']*4 + ['Ag']*4
    embed_orig = np.array([embed_Au]*4 + [embed_Ag]*4)
    
    # ANTISTRUCTURE: Ag clustered, Au spread (Global Swap)
    species_anti = ['Ag']*4 + ['Au']*4
    embed_anti = np.array([embed_Ag]*4 + [embed_Au]*4)
    
    # Generate CIF files directly via pymatgen
    generate_cifs_with_pymatgen(pos, species_orig, species_anti, L)
    
    # Generate supercells for neighbor finding
    sup_pos_orig, sup_embed_orig, sup_spec_orig = generate_supercell(pos, embed_orig, species_orig, L)
    sup_pos_anti, sup_embed_anti, sup_spec_anti = generate_supercell(pos, embed_anti, species_anti, L)
    
    # ---------------------------------------------------------
    # 2. Compute and Print PDD and AMD for w = 0, 0.5, 1
    # ---------------------------------------------------------
    weights = [0.0, 0.5, 1.0]
    
    # Store a0 (nearest-neighbor geometric distance) for the Gaussian block later
    _, _, amd_geom_orig = compute_distances(pos, embed_orig, species_orig, sup_pos_orig, sup_embed_orig, sup_spec_orig, w=0.0, k=k)
    a0 = amd_geom_orig[0]
    
    for w in weights:
        pdd_orig, pairs_orig, amd_orig = compute_distances(pos, embed_orig, species_orig, sup_pos_orig, sup_embed_orig, sup_spec_orig, w, k)
        pdd_anti, pairs_anti, amd_anti = compute_distances(pos, embed_anti, species_anti, sup_pos_anti, sup_embed_anti, sup_spec_anti, w, k)
        
        print_results(f"ORIGINAL STRUCTURE | w_chem = {w}", pdd_orig, pairs_orig, amd_orig)
        print_results(f"ANTISTRUCTURE | w_chem = {w}", pdd_anti, pairs_anti, amd_anti)
        
        # Referee Check
        diff_amd = np.max(np.abs(amd_orig - amd_anti))
        print("\n[REFEREE VERDICT ON AMD]")
        if diff_amd < 1e-8:
            print(f"CRITICAL FAILURE: At w_chem = {w}, the AMD vectors are mathematically identical (max diff: {diff_amd:.2e}). The algorithm is blind to the global swap.")
        else:
            print(f"SUCCESS: At w_chem = {w}, the AMD vectors distinguish the structures.")

    # ---------------------------------------------------------
    # 3. Compute and Print Explicit Gaussian Absolute Chemistry
    # ---------------------------------------------------------
    sigmas = [0.5, 1.0]
    
    c_orig, details_orig = compute_gaussian_block_detailed(pos, species_orig, sup_pos_orig, sup_embed_orig, sup_spec_orig, L, a0, sigmas)
    c_anti, details_anti = compute_gaussian_block_detailed(pos, species_anti, sup_pos_anti, sup_embed_anti, sup_spec_anti, L, a0, sigmas)
    
    print_gaussian_details("ORIGINAL STRUCTURE (Au Clustered, Ag Spread) ((weight > 1e-5 shown))", c_orig, details_orig, sigmas)
    print_gaussian_details("ANTISTRUCTURE (Ag Clustered, Au Spread) ((weight > 1e-5 shown))", c_anti, details_anti, sigmas)
    
    # Referee Check
    print("\n[REFEREE VERDICT ON GAUSSIAN BLOCK]")
    diff_c = np.max(np.abs(np.array(c_orig) - np.array(c_anti)))
    if diff_c > 1e-8:
        print(f"SUCCESS: The absolute chemistry block perfectly separates the structures. The signs have flipped due to the swapping of absolute chemical mass across asymmetric geometric sites.")
    else:
        print("FAILURE: The absolute chemistry block failed to separate the structures.")

if __name__ == "__main__":
    """
    The asymmetry does not come from the chemistry. **The asymmetry comes entirely from the physical geometry of the crystal.**
    Let's break down exactly how the physical shape of the crystal unevenly amplifies the chemical math.

    ### 1. The Asymmetric Scaffold

    Look at the physical coordinates we gave the atoms in the script. They are not spaced out evenly.

    * **The Cluster:** Four atoms are crammed together right in the middle of the box (at coordinates 4 and 6). The physical distance between them is only **2.0 units**.
    * **The Spread:** The other four atoms are pushed out to the far edges and corners of the box (at coordinates 0 and 5). The shortest distance between them is **5.0 units**.

    This creates a massive physical imbalance. You have a dense knot of atoms in the center and a sparse cloud of atoms on the outside.

    ### 2. The Gaussian Curve is a Proximity Multiplier

    The Gaussian lattice sum uses a bell curve, which is basically just a strict proximity multiplier:

    * If an atom is very close, it gets a **massive multiplier**.
    * If an atom is far away, the multiplier drops to **near zero**.

    If you look at the script output for `sigma = 0.5`, you can see this in action:

    * A neighbor at distance `2.0` gets a hefty multiplier of `0.270868`.
    * A neighbor at distance `5.0` gets a microscopic multiplier of `0.000285` (nearly a thousand times weaker).

    ### 3. Combining the Math (The "Aha!" Moment)

    Because the mean chemical value of the crystal is 0, the absolute values are **+1** (Gold) and **-1** (Silver). The score is calculated by multiplying the Proximity Multiplier by the Absolute Value.

    Here is exactly where the asymmetry arises:

    **In the Original Structure (Gold is Clustered):**
    When the radar sits on one of the clustered Gold atoms, it sees three other Gold (+1) atoms right next to it at distance 2.0.

    * The math: `0.27 * (+1) = +0.27`
    * Because the cluster is so tight, these high positive numbers dominate the equation. The Silver atoms are too far away to fight back; their negative values get crushed by the microscopic distance multiplier (`0.0002 * -1`). The total score for the cluster is **heavily positive**.

    **In the Antistructure (Silver is Clustered):**
    We do the exact global swap. Now, Silver (-1) occupies that tight central knot. When the radar sits there, it sees three other Silver (-1) atoms right next to it at distance 2.0.

    * The math: `0.27 * (-1) = -0.27`
    * Now, the heavy proximity multipliers are amplifying *negative* values. The spread-out Gold atoms are too far away to pull the score back up. The total score for the cluster becomes **heavily negative**.

    ### Why the Standard AMD Failed

    The standard Average Minimum Distance algorithm measures relative distances. It looks at the knot of atoms and says, *"I see four atoms that are 2.0 units apart from each other, and they are all the same element."*

    It says that exact same sentence whether the knot is made of Gold or Silver.

    The Gaussian block breaks the degeneracy because it acts as an analytical referee. It looks at that same tight knot, multiplies the geometric density by the absolute chemical mass, and says, *"I see a cluster, and it is heavily biased toward +1."* When you swap the elements, it accurately reports, *"I see a cluster, but now it is heavily biased toward -1."*

    The asymmetry arises because the physical geometry of the crystal is lopsided, and the Gaussian block forces that geometric lopsidedness to multiply an absolute chemical value.
    """
    main()