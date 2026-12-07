"""
Test script to verify the transport matrix architecture components.

Tests:
1. Composition descriptor decomposition
2. Model forward pass with new architecture
3. Sinkhorn layer marginal constraints
4. Dataset loading with new targets
"""

import sys
from pathlib import Path
import numpy as np
import torch
from scipy.optimize import nnls

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent / "common"))


sys.path.insert(0, str(Path(__file__).parent))

from model import DiscreteProfiler, decompose_composition_descriptor, SinkhornLayer
from alexandria_dataset import load_element_embeddings


def test_composition_decomposition():
    """Test that composition descriptor can be decomposed back to histogram."""
    print("\n=== Test 1: Composition Descriptor Decomposition ===")

    # Load embeddings
    from xtaldist.embeddings import DATA_DIR
    h5_path = str(DATA_DIR / "global_mean_embeddings.h5")
    _, element_dict = load_element_embeddings(h5_path, embedding="mattervial")

    # Element list (89 elements) - use only elements available in embeddings
    available_elements = sorted(element_dict.keys())
    element_list = available_elements[:89]  # Take first 89 available elements
    print(f"Using {len(element_list)} elements from embeddings")

    # Create a simple composition using available elements
    true_histogram = np.zeros(len(element_list))
    # Use first two available elements
    true_histogram[0] = 2.0
    true_histogram[1] = 3.0
    print(f"Test composition: {element_list[0]}=2, {element_list[1]}=3")

    # Build composition descriptor
    embedding_matrix = np.stack([element_dict[e] for e in element_list], axis=1)
    composition_descriptor = embedding_matrix @ true_histogram

    # Decompose
    recovered_histogram = decompose_composition_descriptor(
        composition_descriptor, element_dict, element_list
    )

    # Check reconstruction error
    reconstruction_error = np.linalg.norm(true_histogram - recovered_histogram)
    print(f"Recovered histogram: {element_list[0]}={recovered_histogram[0]:.2f}, {element_list[1]}={recovered_histogram[1]:.2f}")
    print(f"Reconstruction error: {reconstruction_error:.6f}")

    if reconstruction_error < 0.1:
        print("✓ Decomposition test passed")
        return True
    else:
        print("✗ Decomposition test failed")
        return False


def test_sinkhorn_layer():
    """Test that Sinkhorn layer enforces marginal constraints."""
    print("\n=== Test 2: Sinkhorn Layer Marginal Constraints ===")

    batch_size = 2
    num_sites = 27
    num_elements = 89

    sinkhorn = SinkhornLayer(num_iterations=50, epsilon=1e-6)

    # Random logits
    logits = torch.randn(batch_size, num_sites, num_elements)

    # Random marginals (normalize to same total mass)
    row_marginals = torch.rand(batch_size, num_sites) * 10
    col_marginals = torch.rand(batch_size, num_elements) * 10

    # Normalize to have same total mass
    row_total = row_marginals.sum(dim=1, keepdim=True)
    col_total = col_marginals.sum(dim=1, keepdim=True)
    total_mass = (row_total + col_total) / 2
    row_marginals = row_marginals / row_total * total_mass
    col_marginals = col_marginals / col_total * total_mass

    # Apply Sinkhorn
    transport_matrix = sinkhorn(logits, row_marginals, col_marginals)

    # Check row sums
    row_sums = transport_matrix.sum(dim=-1)
    row_error = (row_sums - row_marginals).abs().max().item()

    # Check column sums
    col_sums = transport_matrix.sum(dim=1)
    col_error = (col_sums - col_marginals).abs().max().item()

    print(f"Row marginal error: {row_error:.6f}")
    print(f"Column marginal error: {col_error:.6f}")

    if row_error < 0.1 and col_error < 0.1:
        print("✓ Sinkhorn test passed")
        return True
    else:
        print("✗ Sinkhorn test failed")
        return False


def test_model_forward():
    """Test model forward pass with new architecture."""
    print("\n=== Test 3: Model Forward Pass ===")

    batch_size = 2
    k = 200
    k_lat = 200
    comp_dim = 832
    gauss_dim = 40  # 5 sigmas * 8-dim PCA embedding
    latent_dim = 512  # Use the default from the model

    # Create model
    model = DiscreteProfiler(
        seq_len=k,
        in_channels=2,
        base_channels=64,
        num_blocks=4,
        latent_dim=latent_dim,
        max_atoms=50,
        num_space_groups=230,
        num_wyckoff=27,
        num_elements=89,
        chem_dim=40,
        comp_dim=comp_dim,
        gauss_dim=gauss_dim,
        k=k,
        k_lat=k_lat,
    )
    model.eval()

    # R vector dimension: [lc_geo(1), geo_shape(k), chem_dists(k), lc_lat(1), lat_shape(k_lat),
    #                       composition_descriptor(comp_dim), gaussian_descriptors(gauss_dim)]
    # = 1 + k + k + 1 + k_lat + comp_dim + gauss_dim = 2k + k_lat + 2 + comp_dim + gauss_dim
    r_vector_dim = 2*k + k_lat + 2 + comp_dim + gauss_dim

    print(f"R vector dimension: {r_vector_dim}")
    print(f"Encoder output_len: {model.encoder.output_len}")
    print(f"Encoder output size: {latent_dim * model.encoder.output_len}")
    print(f"lattice_proj input size: {model.lattice_proj.in_features}")

    # Create dummy R vector with correct structure
    lc_geo = torch.randn(batch_size, 1)
    geo_shape = torch.randn(batch_size, k)
    chem_dists = torch.randn(batch_size, k)
    lc_lat = torch.randn(batch_size, 1)
    lat_shape = torch.randn(batch_size, k_lat)
    composition_descriptor = torch.randn(batch_size, comp_dim)
    gaussian_descriptors = torch.randn(batch_size, gauss_dim)

    r_vector = torch.cat([lc_geo, geo_shape, chem_dists, lc_lat, lat_shape, composition_descriptor, gaussian_descriptors], dim=1)
    lattice_params = torch.randn(batch_size, 6)
    composition_histogram = torch.rand(batch_size, 89)

    # Normalize composition histogram to match Sinkhorn requirements
    composition_histogram = composition_histogram / composition_histogram.sum(dim=1, keepdim=True) * 10

    try:
        with torch.no_grad():
            outputs = model(r_vector, lattice_params, composition_histogram=composition_histogram)

        # Check outputs
        assert 'logits_count' in outputs
        assert 'logits_sg' in outputs
        assert 'wyckoff_pred' in outputs
        assert 'occupation_pred' in outputs
        assert 'transport_logits' in outputs
        assert 'transport_matrix' in outputs

        # Check shapes
        assert outputs['logits_count'].shape == (batch_size, 50)
        assert outputs['logits_sg'].shape == (batch_size, 230)
        assert outputs['wyckoff_pred'].shape == (batch_size, 27)
        assert outputs['occupation_pred'].shape == (batch_size, 27)
        assert outputs['transport_logits'].shape == (batch_size, 27, 89)
        assert outputs['transport_matrix'].shape == (batch_size, 27, 89)

        print("✓ Model forward test passed")
        print(f"  Output shapes verified")
        return True

    except Exception as e:
        print(f"✗ Model forward test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_model_loss():
    """Test model loss computation with transport matrix."""
    print("\n=== Test 4: Model Loss Computation ===")

    batch_size = 2
    k = 200
    k_lat = 200
    comp_dim = 832
    gauss_dim = 40

    # Create model
    model = DiscreteProfiler(
        seq_len=k,
        in_channels=2,
        base_channels=64,
        num_blocks=4,
        latent_dim=512,
        max_atoms=50,
        num_space_groups=230,
        num_wyckoff=27,
        num_elements=89,
        chem_dim=40,
        comp_dim=comp_dim,
        gauss_dim=gauss_dim,
        k=k,
        k_lat=k_lat,
    )
    model.eval()

    # Create dummy inputs
    r_vector = torch.randn(batch_size, 2*k + k_lat + 2 + comp_dim + gauss_dim)
    lattice_params = torch.randn(batch_size, 6)
    composition_histogram = torch.rand(batch_size, 89)

    # Create dummy targets
    count_true = torch.randint(1, 50, (batch_size,))
    sg_true = torch.randint(1, 230, (batch_size,))
    wyckoff_true = torch.rand(batch_size, 27)
    assignment_matrix_true = torch.rand(batch_size, 89, 27)
    wyckoff_mask = torch.ones(batch_size, 27)

    try:
        with torch.no_grad():
            outputs = model(r_vector, lattice_params, composition_histogram=composition_histogram)
            losses = model.compute_loss(
                outputs,
                count_true,
                sg_true,
                wyckoff_true,
                assignment_matrix_true,
                wyckoff_mask,
            )

        # Check losses
        assert 'loss_count' in losses
        assert 'loss_sg' in losses
        assert 'loss_wyckoff' in losses
        assert 'loss_transport' in losses
        assert 'loss_total' in losses

        # Check that losses are finite
        for key, value in losses.items():
            assert torch.isfinite(value), f"Loss {key} is not finite: {value}"

        print("✓ Model loss test passed")
        print(f"  Loss components: count={losses['loss_count']:.4f}, sg={losses['loss_sg']:.4f}, "
              f"wyckoff={losses['loss_wyckoff']:.4f}, transport={losses['loss_transport']:.4f}")
        return True

    except Exception as e:
        print(f"✗ Model loss test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    print("="*70)
    print("TRANSPORT MATRIX ARCHITECTURE TESTS")
    print("="*70)

    results = []

    # Run tests
    results.append(("Composition Decomposition", test_composition_decomposition()))
    results.append(("Sinkhorn Layer", test_sinkhorn_layer()))
    results.append(("Model Forward", test_model_forward()))
    results.append(("Model Loss", test_model_loss()))

    # Summary
    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)
    for name, passed in results:
        status = "✓ PASSED" if passed else "✗ FAILED"
        print(f"{name:30s} {status}")

    all_passed = all(passed for _, passed in results)
    print("\n" + ("="*70))
    if all_passed:
        print("ALL TESTS PASSED")
    else:
        print("SOME TESTS FAILED")
    print("="*70)

    return all_passed


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
