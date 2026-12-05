#!/usr/bin/env python3
"""
Crop the top title band from phase9 PNG figures.
The suptitle occupies roughly the top 8-10% of each figure.
Backs up originals before overwriting.
"""
from pathlib import Path
import shutil

from PIL import Image

FIGURES_DIR = Path(__file__).resolve().parent / "figures"
BACKUP_DIR = FIGURES_DIR / "figures_backup_titles"
BACKUP_DIR.mkdir(parents=True, exist_ok=True)

# (filename, crop_fraction_from_top)
TARGETS = [
    ("phase9_rq_sweep_mattervial.png", 0.08),
    ("phase9_rq_sweep_substitution.png", 0.08),
    ("phase9_amd_correlation_mattervial.png", 0.10),
    ("phase9_property_mattervial.png", 0.10),
    ("phase9_property_substitution.png", 0.10),
    ("phase5_t5_3_reconstruction.png", 0.07),
    ("phase5_t5_4_random_pairs.png", 0.07),
    ("phase5_t5_5_isostructural.png", 0.07),
    ("phase5_t5_6_alchemical.png", 0.07),
]

for name, frac in TARGETS:
    src = FIGURES_DIR / name
    if not src.exists():
        print(f"  [skip] {src} not found")
        continue
    dst = BACKUP_DIR / name
    shutil.copy2(src, dst)
    print(f"  backed up {src} -> {dst}")

    img = Image.open(src)
    w, h = img.size
    crop_top = int(h * frac)
    cropped = img.crop((0, crop_top, w, h))
    cropped.save(src)
    print(f"  cropped {name}: {w}x{h} -> {w}x{h - crop_top} (removed top {crop_top}px)")

print("Done.")
