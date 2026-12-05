import os
import h5py
from pathlib import Path

# Path to your distance_matrices directory
matrix_dir = Path(os.environ.get(
    "XTALDIST_EXPERIMENTS", "/path/to/xtaldist_workspace/xtaldist_development/xtaldist_experiments"
)) / "jarvis_evaluation" / "results" / "distance_matrices"

# Find all .h5 files recursively (including in subfolders like early_fusion/)
h5_files = list(matrix_dir.rglob("*.h5"))

print(f"Found {len(h5_files)} .h5 files. Checking and stamping...")

for file_path in h5_files:
    try:
        with h5py.File(file_path, 'a') as f:
            # Check if it already has the stamp
            if f.attrs.get("completed", False):
                print(f"[SKIP] {file_path.name} is already stamped.")
            else:
                # Check if it is a valid, fully-written fast matrix
                if "distance_matrix" in f and "row_completed" not in f:
                    f.attrs["completed"] = True
                    print(f"[STAMPED] {file_path.name}")
                else:
                    print(f"[WARNING] {file_path.name} looks incomplete or corrupted. Left unstamped.")
    except Exception as e:
        print(f"[ERROR] Could not read {file_path.name}: {e}")

print("Done!")