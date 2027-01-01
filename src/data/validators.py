"""
Dataset Validator — Module 2: Data Validation.

Scientific question this module answers (per the locked architecture):
    "Is the dataset reliable enough for analysis?"

Runs three checks against the output of dataset_loader.load_dataset():
    1. Image integrity  — can every matched .bmp actually be opened?
    2. Duplicate images — any exact-duplicate image files, within or
       across alloys? (Motivated by the 133.bmp investigation — that
       one turned out fine, but nothing else has been checked yet.)
    3. Composition sanity — any negative values, or any row whose
       composition columns sum to something metallurgically impossible
       (e.g. far over 100%)?

This module does NOT fix anything. It reports. Decisions about what to
do with a flagged row belong to a human (you), not to this script.
"""

import hashlib
from pathlib import Path

import pandas as pd
from PIL import Image, UnidentifiedImageError

from src.data.dataset_loader import load_dataset
from src.utils.logger import get_logger
from src.utils.io import save_json


def check_image_integrity(matched_df: pd.DataFrame, logger) -> list:
    """
    Try to open every image file referenced by every matched row.
    Returns a list of problem records: {alloy, path, error}.
    """
    problems = []
    checked = 0

    for _, row in matched_df.iterrows():
        alloy = row["Alloy"]
        for image_dir in row["image_dirs"]:
            image_dir = Path(image_dir)
            if not image_dir.exists():
                problems.append({"alloy": alloy, "path": str(image_dir), "error": "folder does not exist"})
                continue
            for img_path in image_dir.glob("*.bmp"):
                checked += 1
                try:
                    with Image.open(img_path) as im:
                        im.verify()
                except (UnidentifiedImageError, OSError) as e:
                    problems.append({"alloy": alloy, "path": str(img_path), "error": str(e)})

    logger.info(f"Image integrity: checked {checked} files, {len(problems)} problem(s)")
    return problems


def _hash_file(path: Path) -> str:
    """MD5 of file bytes — fast and sufficient for exact-duplicate detection."""
    with open(path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


def find_duplicate_images(matched_df: pd.DataFrame, logger) -> list:
    """
    Hash every UNIQUE image folder referenced by the matched rows and
    report any hash collisions — i.e. byte-for-byte identical files,
    whether within the same alloy folder or across different alloys.

    Multiple CSV rows share the same alloy (different test temperatures),
    so the same image_dirs list repeats across rows. We dedupe folders
    first so each physical file is only hashed once — otherwise the same
    file gets counted as "duplicated" against itself from repeated rows.

    Returns a list of duplicate groups: {hash, paths: [...]}.
    """
    unique_dirs = set()
    for _, row in matched_df.iterrows():
        for image_dir in row["image_dirs"]:
            unique_dirs.add(Path(image_dir))

    hashes = {}  # hash -> list of paths

    for image_dir in unique_dirs:
        if not image_dir.exists():
            continue
        for img_path in image_dir.glob("*.bmp"):
            try:
                h = _hash_file(img_path)
            except OSError:
                continue  # already caught by check_image_integrity
            hashes.setdefault(h, []).append(str(img_path))

    duplicate_groups = [
        {"hash": h, "paths": paths}
        for h, paths in hashes.items()
        if len(paths) > 1
    ]

    logger.info(f"Duplicate check: {len(hashes)} unique images hashed, "
                f"{len(duplicate_groups)} duplicate group(s) found")
    return duplicate_groups


def validate_composition(matched_df: pd.DataFrame, comp_cols: list, logger) -> list:
    """
    Flag rows with negative composition values, or whose composition
    columns sum to something implausible (well under or over 100%).
    Blank/NaN entries are legitimate ("below detection limit") and are
    NOT flagged here — only real, present numeric problems are.
    """
    problems = []

    for idx, row in matched_df.iterrows():
        values = row[comp_cols]
        numeric_values = pd.to_numeric(values, errors="coerce")
        # Non-numeric entries (e.g. "<0.010", a below-detection-limit
        # notation found in some columns) become NaN here — treated the
        # same as a genuine blank, not as a negative or an error.

        negatives = [c for c in comp_cols if pd.notna(numeric_values[c]) and numeric_values[c] < 0]
        if negatives:
            problems.append({
                "alloy": row["Alloy"], "row_index": idx,
                "issue": "negative composition value(s)", "columns": negatives,
            })

        total = numeric_values.sum()
        # Fe typically dominates 9% Cr steel composition; total should land
        # close to 100%. Flag anything clearly outside a sane band rather
        # than enforcing an exact 100.0 (rounding/detection-limit blanks
        # make exact totals unrealistic).
        if total < 90 or total > 105:
            problems.append({
                "alloy": row["Alloy"], "row_index": idx,
                "issue": "composition sum out of expected range (90-105%)",
                "sum": round(float(total), 3),
            })

    logger.info(f"Composition validation: {len(problems)} problem(s) across {len(matched_df)} rows")
    return problems


def run_validation():
    """
    Main entry point. Loads the matched dataset via dataset_loader,
    runs all three checks, saves a combined report to outputs/reports/,
    and returns the report dict.
    """
    logger = get_logger("dataset_validation")

    matched_df, excluded_df = load_dataset(logger=logger)

    comp_cols = [c for c in matched_df.columns
                 if c not in ("Alloy ID", "Alloy", "Temperature, [C]", "Yield Stress, [MPa]",
                              "Ultimate Tensile Stress, [MPa]", "Tensile elongation [%]",
                              "Reduction area [%]", "image_dirs")]

    image_problems = check_image_integrity(matched_df, logger)
    duplicate_groups = find_duplicate_images(matched_df, logger)
    composition_problems = validate_composition(matched_df, comp_cols, logger)

    report = {
        "matched_rows": len(matched_df),
        "excluded_rows": len(excluded_df),
        "image_integrity_problems": image_problems,
        "duplicate_image_groups": duplicate_groups,
        "composition_problems": composition_problems,
    }

    out_path = Path("outputs/reports/dataset_validation_report.json")
    save_json(report, out_path)
    logger.info(f"Validation report saved to {out_path}")

    logger.info("--- Validation summary ---")
    logger.info(f"Matched rows: {report['matched_rows']}")
    logger.info(f"Image integrity problems: {len(image_problems)}")
    logger.info(f"Duplicate image groups: {len(duplicate_groups)}")
    logger.info(f"Composition problems: {len(composition_problems)}")

    return report


if __name__ == "__main__":
    # Manual check: python -m src.data.validators
    run_validation()
