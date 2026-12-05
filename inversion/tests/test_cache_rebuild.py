"""
Test script to rebuild a small cache and verify training works.

This script:
1. Creates a small dataset (first N samples)
2. Rebuilds the cache with the new transport architecture
3. Verifies cache loading works
4. Runs a quick training step to verify the model can train
"""

import sys
from pathlib import Path
import torch
import numpy as np
from torch.utils.data import DataLoader

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent / "common"))


sys.path.insert(0, str(Path(__file__).parent))

from alexandria_dataset import AlexandriaDataset, collate_fn
from model import DiscreteProfiler


def test_small_cache_rebuild():
    """Test rebuilding a small cache and training."""
    print("="*70)
    print("SMALL CACHE REBUILD AND TRAINING TEST")
    print("="*70)

    # Configuration
    n_samples = 100  # Small test set
    batch_size = 4
    k = 200
    k_lat = 200
    comp_dim = 832
    gauss_dim = 40  # 5 sigmas * 8-dim PCA embedding (mattervial_pca d=8)
    latent_dim = 512

    # Paths
    train_parquet = Path(__file__).parent / "data" / "alex_mp_20" / "train.parquet"
    cache_dir = Path(__file__).parent / "cache"

    print(f"\nTest configuration:")
    print(f"  Samples: {n_samples}")
    print(f"  Batch size: {batch_size}")

    # Create small dataset
    print(f"\nCreating dataset with {n_samples} samples...")
    try:
        dataset = AlexandriaDataset(
            parquet_path=str(train_parquet),
            n_samples=n_samples,  # Limit to small subset
            embedding="mattervial_pca",
            embedding_composition="mattervial",
            k=k,
            k_lat=k_lat,
            chem_dim=40,
            n_workers=24,  # Use more workers for faster cache building
        )
        print(f"✓ Dataset created successfully")
        print(f"  Dataset size: {len(dataset)}")
        print(f"  Cache path: {dataset.cache_path}")
    except Exception as e:
        print(f"✗ Dataset creation failed: {e}")
        import traceback
        traceback.print_exc()
        return False

    # Test data loading
    print(f"\nTesting data loading...")
    try:
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=0,  # Use 0 for debugging
            collate_fn=collate_fn
        )

        batch = next(iter(dataloader))
        print(f"✓ Data loading successful")
        print(f"  Batch keys: {list(batch.keys())}")
        for key, value in batch.items():
            if isinstance(value, torch.Tensor):
                print(f"  {key}: {value.shape}")
            else:
                print(f"  {key}: {type(value)}")
    except Exception as e:
        print(f"✗ Data loading failed: {e}")
        import traceback
        traceback.print_exc()
        return False

    # Create model
    print(f"\nCreating model...")
    try:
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
        model.train()
        print(f"✓ Model created successfully")
    except Exception as e:
        print(f"✗ Model creation failed: {e}")
        import traceback
        traceback.print_exc()
        return False

    # Test forward pass
    print(f"\nTesting forward pass...")
    try:
        r_vector = batch['r_vector']
        lattice_params = batch['lattice_params']
        composition_histogram = batch['composition_histogram']

        outputs = model(r_vector, lattice_params, composition_histogram=composition_histogram)
        print(f"✓ Forward pass successful")
        print(f"  Output keys: {list(outputs.keys())}")
    except Exception as e:
        print(f"✗ Forward pass failed: {e}")
        import traceback
        traceback.print_exc()
        return False

    # Test loss computation
    print(f"\nTesting loss computation...")
    try:
        count_true = batch['count']
        sg_true = batch['sg']
        wyckoff_true = batch['wyckoff_hist']
        assignment_matrix_true = batch['assignment_matrix']
        # Compute wyckoff_mask from wyckoff histogram
        wyckoff_mask = (wyckoff_true > 0).float()

        losses = model.compute_loss(
            outputs,
            count_true,
            sg_true,
            wyckoff_true,
            assignment_matrix_true,
            wyckoff_mask,
        )
        print(f"✓ Loss computation successful")
        print(f"  Loss components:")
        for key, value in losses.items():
            if isinstance(value, torch.Tensor):
                print(f"    {key}: {value.item():.4f}")
    except Exception as e:
        print(f"✗ Loss computation failed: {e}")
        import traceback
        traceback.print_exc()
        return False

    # Test backward pass
    print(f"\nTesting backward pass...")
    try:
        losses['loss_total'].backward()
        print(f"✓ Backward pass successful")
    except Exception as e:
        print(f"✗ Backward pass failed: {e}")
        import traceback
        traceback.print_exc()
        return False

    # Test optimizer step
    print(f"\nTesting optimizer step...")
    try:
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
        optimizer.step()
        optimizer.zero_grad()
        print(f"✓ Optimizer step successful")
    except Exception as e:
        print(f"✗ Optimizer step failed: {e}")
        import traceback
        traceback.print_exc()
        return False

    print("\n" + "="*70)
    print("ALL TESTS PASSED")
    print("="*70)
    print(f"\nTest cache saved at: {dataset.cache_path}")
    print("You can now proceed with full cache rebuild and training.")
    return True


if __name__ == "__main__":
    success = test_small_cache_rebuild()
    sys.exit(0 if success else 1)
