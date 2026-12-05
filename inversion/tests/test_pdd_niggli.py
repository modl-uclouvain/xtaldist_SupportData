import json
import math
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import pandas as pd
from pymatgen.core import Structure

# ─── CONFIGURATION ───────────────────────────────────────────────────────────
PARQUET = Path(
    "/path/to/xtaldist_workspace/alexandria_full_db/"
    "alexandria_mv1_featurized/alexandria_parquet/alexandria_000.parquet"
)
W_CHEM = 0.5
TOL    = 0.01

MATERIAL_IDS = [
    "agm005522025", "agm003684012", "agm002091200", "agm006000432", "agm001178101",
    "agm005411472", "agm001994740", "agm002679646", "agm002637058", "agm003806497",
    "agm005737034", "agm004797356", "agm004953637"
]
# ─────────────────────────────────────────────────────────────────────────────

def compute_pdds(structure: Structure, k: int = 150, max_r: float = 40.0, w_chem: float = 0.5):
    """Computes the spatial PDD and the chemically warped PDD within a constrained radius."""
    n = len(structure)
    spatial_pdd = np.zeros((n, k))
    sieve_pdd = np.zeros((n, k))
    
    species_order = sorted(list(set([str(s.specie) for s in structure])))
    species_idx = {sp: i * 2.0 for i, sp in enumerate(species_order)}
    
    for i, site in enumerate(structure):
        neighbors = structure.get_neighbors(site, r=max_r)
        neighbors.sort(key=lambda x: x.nn_distance)
        
        if len(neighbors) < k:
            raise ValueError(
                f"Requested k={k} neighbors, but only found {len(neighbors)} within {max_r:.2f} Å."
            )
            
        k_neigh = neighbors[:k]
        
        sp_dists = []
        sieve_dists = []
        site_e = species_idx[str(site.specie)]
        
        for nn in k_neigh:
            d = nn.nn_distance
            nn_e = species_idx[str(nn.specie)]
            
            delta_e_sq = (site_e - nn_e)**2
            d_aug_sq = (1.0 - w_chem) * (d**2) + w_chem * delta_e_sq
            d_sieve = np.sqrt(d_aug_sq) / np.sqrt(1.0 - w_chem)
            
            sp_dists.append(d)
            sieve_dists.append(d_sieve)
            
        spatial_pdd[i, :] = sp_dists
        sieve_pdd[i, :] = sieve_dists
        
    return spatial_pdd, sieve_pdd


def find_niggli_candidates(distances, target_volume, tol=0.05):
    """
    Searches a 1D array of distances for combinations satisfying strict Niggli conditions.
    Optimized for global trace minimization with high resilience against DFT relaxation noise.
    """
    candidates = []
    
    # Keep pools wide enough to capture all translations in high-volume or distorted cells
    edge_pool = distances[:15]   
    diag_pool = distances[:45] 
    
    edge_pool_sq = edge_pool ** 2
    diag_pool_sq = diag_pool ** 2
    
    # Resilient tolerance window to ensure DFT relaxation strain doesn't choke out true vectors
    diag_check_tol = 0.15 
    
    for i in range(len(edge_pool)):
        a = edge_pool[i]; a2 = edge_pool_sq[i]
        for j in range(i, len(edge_pool)):
            b = edge_pool[j]; b2 = edge_pool_sq[j]
            
            min_dab2 = max(0, b - tol)**2
            max_dab2 = (math.sqrt(2*a2 + b2) + tol)**2
            valid_ab_idx = np.where((diag_pool_sq >= min_dab2) & (diag_pool_sq <= max_dab2))[0]
            if len(valid_ab_idx) == 0: continue
            
            for k in range(j, len(edge_pool)):
                c = edge_pool[k]; c2 = edge_pool_sq[k]
                if c >= a + b - tol: continue 
                
                min_dbc2 = max(0, c - tol)**2
                max_dbc2 = (math.sqrt(2*b2 + c2) + tol)**2
                valid_bc_idx = np.where((diag_pool_sq >= min_dbc2) & (diag_pool_sq <= max_dbc2))[0]
                if len(valid_bc_idx) == 0: continue
                
                min_dac2 = max(0, c - tol)**2
                max_dac2 = (math.sqrt(2*a2 + c2) + tol)**2
                valid_ac_idx = np.where((diag_pool_sq >= min_dac2) & (diag_pool_sq <= max_dac2))[0]
                if len(valid_ac_idx) == 0: continue
                
                for idx_bc in valid_bc_idx:
                    d_bc2 = diag_pool_sq[idx_bc]
                    A = (b2 + c2 - d_bc2) / 2.0
                    for idx_ac in valid_ac_idx:
                        d_ac2 = diag_pool_sq[idx_ac]
                        B = (a2 + c2 - d_ac2) / 2.0
                        if (A > tol and B < -tol) or (A < -tol and B > tol): continue
                            
                        for idx_ab in valid_ab_idx:
                            d_ab2 = diag_pool_sq[idx_ab]
                            C = (a2 + b2 - d_ab2) / 2.0
                            
                            # Strict Buerger inequality reductions
                            if abs(2 * A) > b2 + tol: continue
                            if abs(2 * B) > a2 + tol: continue
                            if abs(2 * C) > a2 + tol: continue
                            
                            is_type_I = (A > -tol and B > -tol and C > -tol)
                            is_type_II = (A <= tol and B <= tol and C <= tol)
                            if not (is_type_I or is_type_II): continue
                            
                            V_sq = a2*b2*c2 + 2*A*B*C - a2*A**2 - b2*B**2 - c2*C**2
                            if V_sq < 1.0: continue 
                            
                            vol = math.sqrt(V_sq)
                            
                            # Safe volume validation gate (1% tolerance around density estimate)
                            if abs(vol - target_volume) / target_volume > 0.01: 
                                continue
                            
                            # 3D Body Diagonal Validation Pass
                            sum_sq = a2 + b2 + c2
                            b_diag1 = math.sqrt(max(0.0, sum_sq + 2*A + 2*B + 2*C))
                            b_diag2 = math.sqrt(max(0.0, sum_sq + 2*A - 2*B - 2*C))
                            b_diag3 = math.sqrt(max(0.0, sum_sq - 2*A + 2*B - 2*C))
                            b_diag4 = math.sqrt(max(0.0, sum_sq - 2*A - 2*B + 2*C))
                            
                            diags_valid = True
                            for bd in [b_diag1, b_diag2, b_diag3, b_diag4]:
                                if not np.any(np.abs(distances - bd) <= diag_check_tol):
                                    diags_valid = False
                                    break
                            
                            if not diags_valid: 
                                continue 
                            
                            val_alpha = max(-1.0, min(1.0, (b2 + c2 - d_bc2)/(2*b*c)))
                            val_beta  = max(-1.0, min(1.0, (a2 + c2 - d_ac2)/(2*a*c)))
                            val_gamma = max(-1.0, min(1.0, (a2 + b2 - d_ab2)/(2*a*b)))
                            
                            alpha = math.degrees(math.acos(val_alpha))
                            beta  = math.degrees(math.acos(val_beta))
                            gamma = math.degrees(math.acos(val_gamma))
                            
                            candidates.append({
                                "a": a, "b": b, "c": c,
                                "alpha": alpha, "beta": beta, "gamma": gamma,
                                "vol": vol,
                                "type": "I" if is_type_I else "II"
                            })
                            
    if not candidates:
        return None
        
    # -------------------------------------------------------------------------
    # THE SOVEREIGN NIGGLI SORT RULE:
    # Sort strictly by the quadratic trace first to isolate the absolute 
    # most compact standard basis, then use lexicographical edge dimensions.
    # -------------------------------------------------------------------------
    candidates.sort(key=lambda x: (
        x['a']**2 + x['b']**2 + x['c']**2, 
        x['a'], x['b'], x['c']
    ))
    
    return candidates[0]


def minimal_verification_worker(structure_json: str, mat_id: str) -> str:
    """Worker task that returns verification results as an isolated string log block."""
    s = Structure.from_dict(json.loads(structure_json))
    n = len(s)
    log_lines = []
    
    log_lines.append(f"\n{'='*60}")
    log_lines.append(f" {mat_id}  {s.formula}  n={n}")
    log_lines.append(f"{'='*60}")
    
    # 1. Gather Ground Truth for Auditing
    true_niggli = s.lattice.get_niggli_reduced_lattice(tol=0.05)
    true_edges = [true_niggli.a, true_niggli.b, true_niggli.c]
    true_angles = [true_niggli.alpha, true_niggli.beta, true_niggli.gamma]
    true_vol = true_niggli.volume
    
    matrix = true_niggli.matrix
    va, vb, vc = matrix[0], matrix[1], matrix[2]
    body_diagonals = [va + vb + vc, -va + vb + vc, va - vb + vc, va + vb - vc]
    max_diagonal = max([np.linalg.norm(d) for d in body_diagonals])
    
    log_lines.append("--- GROUND TRUTH ---")
    log_lines.append(f"True Niggli a   : {true_edges[0]:.4f}")
    log_lines.append(f"True Niggli b   : {true_edges[1]:.4f}")
    log_lines.append(f"True Niggli c   : {true_edges[2]:.4f}")
    log_lines.append(f"True Angles     : α={true_angles[0]:.2f}°, β={true_angles[1]:.2f}°, γ={true_angles[2]:.2f}°")
    log_lines.append(f"Volume          : {true_vol:.4f}")
    log_lines.append(f"Max Body Diag   : {max_diagonal:.4f}")
    
    # 2. Constrained Dynamic Radius Calculation
    target_reach = max_diagonal * 2.5 + 5.0
    sample_neighbors = s.get_neighbors(s[0], r=60.0)
    sample_neighbors.sort(key=lambda x: x.nn_distance)
    required_k = sum(1 for nn in sample_neighbors if nn.nn_distance <= target_reach)
    k_adaptive = max(600, 40 * n, required_k + 50)
    
    log_lines.append(f"\n--- COMPUTING DISTANCES (k={k_adaptive}, max search radius={target_reach + 2.0:.2f} Å) ---")
    spatial_pdd, sieve_pdd = compute_pdds(s, k=k_adaptive, max_r=target_reach + 2.0, w_chem=W_CHEM)
    
    # 3. Fast O(N log N) 1D Consensus Filter
    log_lines.append("\n--- CONSENSUS FILTER LOG ---")
    candidates = np.sort(sieve_pdd[0].copy())
    
    for row_idx, row in enumerate(sieve_pdd[1:], start=1):
        row_sorted = np.sort(row)
        idx = np.searchsorted(row_sorted, candidates)
        
        idx_right = np.clip(idx, 0, len(row_sorted) - 1)
        idx_left = np.clip(idx - 1, 0, len(row_sorted) - 1)
        
        match_right = np.abs(row_sorted[idx_right] - candidates) <= TOL
        match_left = np.abs(row_sorted[idx_left] - candidates) <= TOL
        survivors = match_right | match_left
        
        candidates = candidates[survivors]
    
    consensus = np.unique(candidates)
    unique_cons = []
    for d in consensus:
        if not unique_cons or d - unique_cons[-1] > TOL:
            unique_cons.append(d)
            
    final_list = np.array(unique_cons)
    
    # 4. Deep Harmonic Filter (Strict Double Pruning)
    log_lines.append("\n--- DEEP HARMONIC FILTER (STRICT DOUBLE PRUNING) ---")
    translation_pool = []
    motif_pool = []
    
    for d in final_list:
        expected_double = 2.0 * d
        harmonic_tol = TOL * 1.5   
        
        if np.any(np.abs(final_list - expected_double) <= harmonic_tol):
            translation_pool.append(d)
        else:
            motif_pool.append(d)
            
    translation_pool = np.array(translation_pool)
    motif_pool = np.array(motif_pool)
    
    log_lines.append(f"Flagged {len(motif_pool)} distance(s) lacking a double.")
    log_lines.append(f"Kept {len(translation_pool)} highly probable translation(s).")
    # log_lines.append(f"Translation pool: {translation_pool}")
    # log_lines.append(f"Motif pool: {motif_pool}")

    # 5. Extract Volume and Verify Convergence
    n_atoms, k_neighbors = spatial_pdd.shape
    
    # Calculate volume at the final neighbor
    r_max = np.mean(spatial_pdd[:, -1]) 
    blind_estimated_volume = n_atoms * ((4.0 / 3.0) * np.pi * (r_max**3)) / k_neighbors
    
    # Convergence Check: Calculate volume at 90% of the neighbor pool
    k_check = int(k_neighbors * 0.90)
    r_check = np.mean(spatial_pdd[:, k_check - 1])
    volume_check = n_atoms * ((4.0 / 3.0) * np.pi * (r_check**3)) / k_check
    
    # Compute the stability slope (deviation over the last 10% of the PDD)
    volume_drift = abs(blind_estimated_volume - volume_check) / blind_estimated_volume
    
    log_lines.append(f"\n--- BLIND GEOMETRIC VOLUME ESTIMATION & CONVERGENCE ---")
    log_lines.append(f"-> Estimated Volume: {blind_estimated_volume:.4f} (True: {true_vol:.4f})")
    if volume_drift < 0.01:
        log_lines.append(f"✅ Volume is fully CONVERGED. Slope drift is only {volume_drift * 100:.3f}% over the last tail.")
    else:
        log_lines.append(f"⚠️ Volume is UNCONVERGED! Drift is {volume_drift * 100:.3f}%. You need a larger 'k' or 'target_reach'.")

    # 6. Auditing Verification Matrix
    log_lines.append("\n--- MATRIX AUDIT (TRANSLATION POOL VS TRUE SYSTEM) ---")
    for label, val in zip(["a", "b", "c"], true_edges):
        diffs = np.abs(translation_pool - val)
        if len(diffs) > 0 and diffs.min() <= 0.15: 
            log_lines.append(f"✅ Niggli '{label}' ({val:.4f}) FOUND as {translation_pool[np.argmin(diffs)]:.4f}")
        else:
            log_lines.append(f"❌ Niggli '{label}' ({val:.4f}) MISSING from translations!")
            
    diag_diffs = np.abs(translation_pool - max_diagonal)
    if len(diag_diffs) > 0 and diag_diffs.min() <= 0.15:
        log_lines.append(f"✅ Max Diagonal ({max_diagonal:.4f}) FOUND as {translation_pool[np.argmin(diag_diffs)]:.4f}")
    else:
        log_lines.append(f"❌ Max Diagonal ({max_diagonal:.4f}) MISSING from translations!")

    # 7. Search and Autonomously Select Niggli Cell Geometries
    log_lines.append("\n--- AUTOMATIC UNSUPERVISED NIGGLI RECONSTRUCTION ---")
    if len(translation_pool) < 3:
        log_lines.append("Aborted: Not enough vectors survived to generate a valid tensor cell.")
        return "\n".join(log_lines)

    best_match = find_niggli_candidates(translation_pool, target_volume=blind_estimated_volume, tol=0.05)
    
    if best_match:
        log_lines.append("🏆 AUTONOMOUS BEST REDUCED LATTICE SELECTION:")
        sorted_true_edges = sorted(true_edges)
        final_err = abs(best_match['a'] - sorted_true_edges[0]) + abs(best_match['b'] - sorted_true_edges[1]) + abs(best_match['c'] - sorted_true_edges[2])
        
        if final_err <= 0.15:
            log_lines.append(f"✅ Successful Unsupervised Cell Match! Absolute Length Error Vector: {final_err:.4f}")
        else:
            log_lines.append(f"⚠️ Selected candidate deviates from expected. Absolute Length Error Vector: {final_err:.4f}")
            
        log_lines.append(f"  Edges  : a={best_match['a']:.4f}, b={best_match['b']:.4f}, c={best_match['c']:.4f}")
        log_lines.append(f"  Angles : α={best_match['alpha']:.2f}°, β={best_match['beta']:.2f}°, γ={best_match['gamma']:.2f}°")
        log_lines.append(f"  Volume : {best_match['vol']:.4f}")
    else:
        log_lines.append("❌ Autonomous Engine failed to reconstruct a unique unit cell matching structural criteria.")

    return "\n".join(log_lines)


def main():
    warnings.filterwarnings("ignore")
    print("Loading Alexandria parquet entries...")
    
    try:
        df = pd.read_parquet(
            PARQUET,
            columns=["mat_id", "formula", "nsites", "spg", "structure_json"],
        )
    except Exception as e:
        print(f"Execution terminated. Failed reading parquet file path: {PARQUET}\nError details: {e}")
        return
        
    df = df[df["mat_id"].isin(MATERIAL_IDS)].set_index("mat_id")

    print(f"\nEvaluating {len(df)} materials in parallel across multiple processors...")
    
    # Dispatch material workloads to available processing cores seamlessly
    with ProcessPoolExecutor() as executor:
        futures = {
            executor.submit(minimal_verification_worker, df.loc[mid, "structure_json"], mid): mid 
            for mid in MATERIAL_IDS if mid in df.index
        }
        
        # Print logs as soon as each individual processor core finishes its cell computation
        for future in as_completed(futures):
            mid = futures[future]
            try:
                result_log = future.result()
                print(result_log)
            except Exception as e:
                print(f"\n❌ Error processing execution thread for Material ID {mid}: {e}")


if __name__ == "__main__":
    main()
