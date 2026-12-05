#!/usr/bin/env python3
"""
Adjust Wyckoff histogram column in cache files to use primitive multiplicities.

Old: wyckoff_hist uses conventional cell multiplicities
New: wyckoff_hist uses primitive cell multiplicities

Since primitive_multiplicity = conventional_multiplicity / Z (centering factor):
new_wyckoff_hist = old_wyckoff_hist / Z

This script updates the wyckoff_hist column in-place for existing cache files.
"""

import h5py
import numpy as np
from pathlib import Path
from wyckoff_database_real import get_real_wyckoff_database
from multiprocessing import Pool, cpu_count
from tqdm import tqdm


def _process_chunk(args):
    """Process a chunk of entries. Called by multiprocessing."""
    sg_chunk, hist_chunk = args
    wyckoff_db = get_real_wyckoff_database()
    
    # Adjust Wyckoff histogram: convert conventional orbit counts to primitive orbit counts
    # Since primitive_multiplicity = conventional_multiplicity / Z:
    # primitive_orbit_count = conventional_orbit_count * Z
    for i in range(len(sg_chunk)):
        s = sg_chunk[i]
        z = wyckoff_db.get_centering_factor(s)
        mask = wyckoff_db.get_mask(s).numpy().astype(bool)
        hist_chunk[i][mask] = hist_chunk[i][mask] * z
    
    return hist_chunk


def adjust_cache_wyckoff(cache_path: Path, backup: bool = True, n_workers: int = None):
    """
    Adjust Wyckoff histogram column in a cache file to use primitive multiplicities.
    
    Args:
        cache_path: Path to the cache HDF5 file
        backup: If True, create a backup before modifying
        n_workers: Number of parallel workers (default: cpu_count)
    """
    if n_workers is None:
        n_workers = cpu_count()
    
    if backup:
        backup_path = cache_path.with_suffix('.h5.backup')
        print(f"Creating backup at {backup_path}")
        import shutil
        shutil.copy2(cache_path, backup_path)
    
    print(f"Adjusting Wyckoff histogram column in {cache_path}")
    
    with h5py.File(cache_path, 'a') as f:
        if 'wyckoff_hist' not in f:
            print("No 'wyckoff_hist' column found in cache")
            return
        
        if 'sg' not in f:
            print("No 'sg' column found in cache")
            return
        
        wyckoff_hist = f['wyckoff_hist'][:]
        sg = f['sg'][:]
        n_entries = len(sg)
        
        print(f"Processing {n_entries} entries with {n_workers} workers...")
        
        # Split into chunks for parallel processing
        chunk_size = max(1, n_entries // n_workers)
        chunks = []
        for i in range(0, n_entries, chunk_size):
            sg_chunk = sg[i:i+chunk_size]
            hist_chunk = wyckoff_hist[i:i+chunk_size].copy()
            chunks.append((sg_chunk, hist_chunk))
        
        # Process chunks in parallel with progress bar
        with Pool(n_workers) as pool:
            results = list(tqdm(
                pool.imap(_process_chunk, chunks),
                total=len(chunks),
                desc="Processing chunks"
            ))
        
        # Combine results
        for i, result_chunk in enumerate(results):
            start_idx = i * chunk_size
            end_idx = start_idx + len(result_chunk)
            wyckoff_hist[start_idx:end_idx] = result_chunk
        
        # Write back
        del f['wyckoff_hist']
        f.create_dataset('wyckoff_hist', data=wyckoff_hist, compression='gzip')
        
        print(f"Updated Wyckoff histogram column for {n_entries} entries")


def main():
    cache_dir = Path(__file__).parent / "cache"
    
    cache_files = [
        cache_dir / "train_full_mattervial_pca_d40_k200_klat200_compmattervial_cache.h5",
        cache_dir / "val_full_mattervial_pca_d40_k200_klat200_compmattervial_cache.h5",
        cache_dir / "test_full_mattervial_pca_d40_k200_klat200_compmattervial_cache.h5",
    ]
    
    for cache_path in cache_files:
        if cache_path.exists():
            print(f"\n{'='*60}")
            print(f"Processing {cache_path.name}")
            print(f"{'='*60}")
            adjust_cache_wyckoff(cache_path, backup=True, n_workers=cpu_count())
        else:
            print(f"Cache file not found: {cache_path}")
    
    print(f"\n{'='*60}")
    print("Done!")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
