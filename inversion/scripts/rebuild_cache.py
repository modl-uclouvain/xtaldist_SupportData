"""Rebuild dataset cache for the refactored pipeline.

This script precomputes the new features (R vector, AMDgeo, AMDchem, AMD_lattice,
recovered lattice parameters) for the train/validation/test splits.

Usage:
    python rebuild_cache.py              # Rebuild all caches
    python rebuild_cache.py --test       # Test lattice comparison (1000 samples)
"""
import sys
import argparse
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "common"))

from alexandria_dataset import AlexandriaDataset

def main():
    parser = argparse.ArgumentParser(description='Rebuild dataset cache or test lattice comparison')
    parser.add_argument('--test', action='store_true', help='Run lattice comparison test on 1000 samples')
    parser.add_argument('--chem_dim', type=int, default=40, help='Dimension of chemical embeddings')
    parser.add_argument('--pca_dim', type=int, default=None, help='PCA dimension (defaults to chem_dim)')
    parser.add_argument('--embedding', type=str, default='mattervial_pca',
                        choices=['mattervial', 'mattervial_pca', 'mattervial_nmf', 'substitution', 'substitution_pca'],
                        help='Elemental embedding type')
    parser.add_argument('--embedding_composition', type=str, default='mattervial',
                        choices=['mattervial', 'mattervial_pca', 'mattervial_nmf', 'substitution', 'substitution_pca'],
                        help='Composition embedding type')
    parser.add_argument('--embedding_h5_path', type=str, default=None,
                        help='Path to MatterVial-style h5 embeddings file')
    parser.add_argument('--k', type=int, default=200, help='Number of neighbors for crystal AMD')
    parser.add_argument('--k_lat', type=int, default=200, help='Number of neighbors for lattice AMD')
    parser.add_argument('--n-samples', type=int, default=None,
                        help='Limit each split to N structures (for testing)')
    parser.add_argument('--n-workers', type=int, default=64,
                        help='Number of worker processes for featurization')
    parser.add_argument('--split', choices=['train', 'val', 'test', 'all'], default='all')
    parser.add_argument('--cache_suffix', type=str, default='',
                        help='Appended to the cache file name so a rebuild never reuses or overwrites an existing cache')
    parser.add_argument('--parquet_template', type=str, default='data/alex_mp_20/{split}.parquet',
                        help='Input parquet per split; the cache name starts with its stem (MP-20: data/mp20/mp20_{split}.parquet)')
    args = parser.parse_args()
    
    if args.test:
        # Run lattice comparison test
        print("Running lattice comparison test...")
        import test_lattice_comparison
        test_lattice_comparison.main()
        return
    
    kwargs = dict(
        n_samples=args.n_samples,
        k=args.k,
        k_lat=args.k_lat,
        chem_dim=args.chem_dim,
        pca_dim=args.pca_dim,
        embedding=args.embedding,
        embedding_composition=args.embedding_composition,
        embedding_h5_path=args.embedding_h5_path,
        cache_suffix=args.cache_suffix,
    )
    splits = ['train', 'val', 'test'] if args.split == 'all' else [args.split]
    for split in splits:
        print(f"Rebuilding {split} cache...")
        AlexandriaDataset(parquet_path=args.parquet_template.format(split=split),
                          n_workers=args.n_workers, **kwargs)
    print("Cache rebuild complete!")



if __name__ == '__main__':
    main()
