#!/usr/bin/env python3
"""
Concatenate all .py files from xtaldist_inv and XTALDIST directories
with their paths as headers, for AI diagnosis.
"""

import os
from pathlib import Path

# Directories to scan
dirs_to_scan = [
    "/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv",
    "/path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev"
]

output_file = "/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/concatenated_code.txt"

# Extensions to include
extensions = [".py"]

# Files/directories to exclude
exclude_dirs = ["__pycache__", ".git", "build", "dist", "*.egg-info", "tests"]
exclude_files = [ "concat_all.py" , "concatenate_py_files.py" ]

def should_exclude(path):
    """Check if a path should be excluded."""
    for excl in exclude_dirs:
        if excl in str(path):
            return True
    return False

def find_py_files(root_dir):
    """Find all .py files in a directory recursively."""
    py_files = []
    root_path = Path(root_dir)
    if not root_path.exists():
        print(f"Warning: {root_dir} does not exist")
        return py_files
    
    for py_file in root_path.rglob("*.py"):
        if not should_exclude(py_file):
            py_files.append(py_file)
    
    return sorted(py_files)

def concatenate_files():
    """Concatenate all .py files with path headers."""
    all_files = []
    
    for dir_path in dirs_to_scan:
        print(f"Scanning {dir_path}...")
        files = find_py_files(dir_path)
        all_files.extend(files)
        print(f"  Found {len(files)} .py files")
    
    print(f"\nTotal files found: {len(all_files)}")
    print(f"Writing to {output_file}...")
    
    with open(output_file, "w", encoding="utf-8") as out:
        for py_file in all_files:
            # Write header with file path
            out.write("=" * 80 + "\n")
            out.write(f"FILE: {py_file}\n")
            out.write("=" * 80 + "\n\n")
            
            # Write file contents
            try:
                with open(py_file, "r", encoding="utf-8") as f:
                    content = f.read()
                    out.write(content)
                    out.write("\n\n")
            except Exception as e:
                out.write(f"ERROR reading file: {e}\n\n")
    
    print(f"Done! Output written to {output_file}")

if __name__ == "__main__":
    concatenate_files()
