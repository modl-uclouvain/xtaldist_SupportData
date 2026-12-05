"""
Concatenate all Python files in xtaldist_inv into a single text file.

This script combines all Python source files in the current directory
into XTALDIST_INV_CONCATENATED.txt for analysis by higher-level AI systems.
"""

import os
from pathlib import Path
from typing import List


def get_python_files(directory: str) -> List[Path]:
    """Get all Python files in the specified directory."""
    dir_path = Path(directory)
    py_files = sorted(dir_path.glob("*.py"))
    # Exclude test files from concatenation if desired
    # py_files = [f for f in py_files if not f.name.startswith('test_')]
    return py_files


def concatenate_files(files: List[Path], output_path: str) -> None:
    """
    Concatenate Python files into a single text file.
    
    Each file is separated by a header with the file name.
    """
    with open(output_path, 'w', encoding='utf-8') as out_f:
        for file_path in files:
            # Skip the concat script itself
            if file_path.name == "concat_all.py":
                continue
            
            # Write file header
            out_f.write("=" * 80 + "\n")
            out_f.write(f"FILE: {file_path.name}\n")
            out_f.write("=" * 80 + "\n\n")
            
            # Write file contents
            with open(file_path, 'r', encoding='utf-8') as in_f:
                content = in_f.read()
                out_f.write(content)
            
            # Write separator
            out_f.write("\n\n" + "=" * 80 + "\n\n")


def main():
    """Main function to concatenate all Python files."""
    # Get current directory
    current_dir = os.path.dirname(os.path.abspath(__file__))
    
    # Get all Python files
    py_files = get_python_files(current_dir)
    
    print(f"Found {len(py_files)} Python files in {current_dir}")
    for f in py_files:
        print(f"  - {f.name}")
    
    # Concatenate files
    output_path = os.path.join(current_dir, "XTALDIST_INV_CONCATENATED.txt")
    concatenate_files(py_files, output_path)
    
    print(f"\nConcatenated files written to: {output_path}")
    
    # Print file size
    file_size = os.path.getsize(output_path)
    print(f"File size: {file_size:,} bytes ({file_size / 1024 / 1024:.2f} MB)")


if __name__ == "__main__":
    main()
