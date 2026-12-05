#!/usr/bin/env python

from pathlib import Path
import numpy as np
import pandas as pd
from pymatgen.core import Structure


# ============================================================
# HARD-CODED SETTINGS
# ============================================================
TRAIN_CSV = "/globalscratch/ucl/modl/aanjum/Novelty_Analysis/MP_20_AMD/train.csv"
VAL_CSV   = "/globalscratch/ucl/modl/aanjum/Novelty_Analysis/MP_20_AMD/val.csv"
TEST_CSV  = "/globalscratch/ucl/modl/aanjum/Novelty_Analysis/MP_20_AMD/test.csv"

CIF_COLUMN = "cif"

OUTPUT_DIR = "/globalscratch/ucl/modl/aanjum/Novelty_Analysis/MP_20_AMD_outputs"

LC_CSV_PATH     = f"{OUTPUT_DIR}/mp20_lc.csv"
FAILED_CSV_PATH = f"{OUTPUT_DIR}/mp20_lc_failed.csv"
# ============================================================


def load_split(csv_path, split_name):
    df = pd.read_csv(csv_path).copy()
    df["split"] = split_name
    df["row_in_split"] = np.arange(len(df))
    return df


def compute_lc_from_cif_file(cif_path):
    structure = Structure.from_file(str(cif_path))
    volume = float(structure.lattice.volume)

    if not np.isfinite(volume) or volume <= 0:
        raise ValueError(f"Invalid cell volume: {volume}")

    lc = volume ** (1.0 / 3.0)
    return lc, volume


def main():
    Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)

    all_df = pd.concat(
        [
            load_split(TRAIN_CSV, "train"),
            load_split(VAL_CSV, "val"),
            load_split(TEST_CSV, "test"),
        ],
        ignore_index=True,
    )

    rows = []
    fails = []

    print(f"[INFO] Total rows across train/val/test: {len(all_df)}")

    for i, row in all_df.iterrows():
        cif_text = row.get(CIF_COLUMN, "")
        material_id = row.get("material_id", "")
        pretty_formula = row.get("pretty_formula", "")

        if pd.isna(material_id):
            material_id = ""
        if pd.isna(pretty_formula):
            pretty_formula = ""

        tmp_path = Path(OUTPUT_DIR) / f"tmp_lc_{i}.cif"

        try:
            if pd.isna(cif_text) or str(cif_text).strip() == "":
                raise ValueError("Empty CIF text")

            tmp_path.write_text(str(cif_text))

            lc, volume = compute_lc_from_cif_file(tmp_path)

            rows.append({
                "row_id": i,
                "original_global_index": i,
                "split": str(row["split"]),
                "row_in_split": int(row["row_in_split"]),
                "material_id": str(material_id),
                "pretty_formula": str(pretty_formula),
                "cell_volume": float(volume),
                "Lc": float(lc),
            })

        except Exception as e:
            fails.append({
                "original_global_index": i,
                "split": str(row["split"]),
                "row_in_split": int(row["row_in_split"]),
                "material_id": str(material_id),
                "pretty_formula": str(pretty_formula),
                "error": str(e),
            })

        finally:
            tmp_path.unlink(missing_ok=True)

        if (i + 1) % 500 == 0:
            print(f"[INFO] Processed {i + 1}/{len(all_df)}")

    lc_df = pd.DataFrame(rows)
    fail_df = pd.DataFrame(fails)

    lc_df.to_csv(LC_CSV_PATH, index=False)
    fail_df.to_csv(FAILED_CSV_PATH, index=False)

    print(f"[DONE] Saved Lc CSV: {LC_CSV_PATH}")
    print(f"[DONE] Saved failed CSV: {FAILED_CSV_PATH}")
    print(f"[INFO] Successful rows: {len(lc_df)}")
    print(f"[INFO] Failed rows: {len(fail_df)}")


if __name__ == "__main__":
    main()