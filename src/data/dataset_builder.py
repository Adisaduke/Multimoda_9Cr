"""
Dataset Builder — Module 5: Dataset Builder.

Scientific question this module answers (per the locked architecture):
    "How do we combine chemistry and microstructure into one learning
    sample?"

Confirmed reasoning this module is built on (see docs/dataset_notes.md):
    - One alloy can have MANY CSV rows (one per test temperature) but
      those rows all share the SAME composition and the SAME pool of
      microstructure images (the images were taken once, before any
      temperature testing — they document the alloy's initial
      structure, not any specific test).
    - Therefore, every row of a given alloy is free to draw any image
      from that alloy's own image folder — none is more "correct" than
      another, as long as it comes from the RIGHT alloy's folder.
    - This module never picks an image from the wrong alloy's folder —
      that would genuinely be incorrect. Picking is done per-row from
      each row's own confirmed folder only.
    - IMPORTANT for later (Phase 8, LOOCV): because rows of the same
      alloy share images, LOOCV must hold out by ALLOY NAME, never by
      individual row — otherwise the same alloy's images could appear
      in both train and test, leaking information. This module records
      the alloy name on every sample specifically so that grouping is
      possible later.
    - Rows missing any of the 4 target property values are excluded
      here (not just downstream) — a row with an incomplete target
      set cannot be used to train a model that predicts all 4 targets
      at once. This exclusion was previously lost in an editing mistake
      and is restored here, at the source, so every script reading the
      manifest gets clean data without needing its own defensive filter.

Output: one row per usable CSV row, each with:
    alloy, alloy_group, temperature, chosen processed image path,
    the 21 standardized composition columns, the 21 raw (unscaled)
    composition columns, and the 4 target properties.

Saved as a manifest CSV in data/metadata/ for full traceability — you
can always look up exactly which image was assigned to which row and
reproduce it (fixed random seed).
"""

import random
from pathlib import Path

import pandas as pd

from src.data.dataset_loader import load_dataset
from src.preprocessing.composition_preprocessing import clean_composition, get_raw_composition
from src.utils.config import load_config
from src.utils.logger import get_logger


TARGET_COLUMNS = [
    "Yield Stress, [MPa]",
    "Ultimate Tensile Stress, [MPa]",
    "Tensile elongation [%]",
    "Reduction area [%]",
]


def get_alloy_group(alloy: str) -> str:
    """Map an alloy name to its group label (HR / CPJ / P92)."""
    if alloy.startswith("HR"):
        return "HR"
    if alloy.startswith("CPJ"):
        return "CPJ"
    # P92STD, P92HBN, P92LBN, and TAF are all part of the P92 group.
    return "P92"


def find_processed_images(raw_image_dir: Path, raw_root: Path, processed_root: Path) -> list:
    """
    Given one raw alloy image folder, return the list of its already-
    preprocessed .npy files in data/processed/ (built in Phase 3).
    """
    relative = Path(raw_image_dir).relative_to(raw_root)
    processed_dir = processed_root / relative
    if not processed_dir.exists():
        return []
    return sorted(processed_dir.glob("*.npy"))


def build_dataset(seed: int = 42, logger=None) -> pd.DataFrame:
    """
    Main entry point. Returns one DataFrame, one row per usable CSV row,
    with columns:
        Alloy, alloy_group, Temperature, image_path,
        <21 standardized composition columns ("*_scaled")>,
        <21 raw composition columns ("*_raw")>,
        <4 target property columns>

    Also saves this table to data/metadata/dataset_manifest.csv.
    """
    if logger is None:
        logger = get_logger("dataset_builder")

    rng = random.Random(seed)
    logger.info(f"Using random seed {seed} for reproducible image assignment")

    dataset_cfg = load_config("dataset")["dataset"]
    raw_root = Path(dataset_cfg["raw_dir"])
    processed_root = Path(dataset_cfg["processed_dir"])

    matched_df, _ = load_dataset(logger=logger)
    matched_df = matched_df.reset_index(drop=True)

    known_prefix = ["Alloy ID", "Alloy", "Temperature, [C]", "Yield Stress, [MPa]",
                     "Ultimate Tensile Stress, [MPa]", "Tensile elongation [%]",
                     "Reduction area [%]", "image_dirs"]
    comp_cols = [c for c in matched_df.columns if c not in known_prefix]

    composition_clean, means, stds = clean_composition(matched_df, comp_cols, logger=logger)
    # Raw (unscaled) composition values — added so downstream scripts that
    # split data into train/dev/test subsets (Stage A, Phase 8 LOOCV) can
    # fit their OWN mean/std per subset, instead of relying on the single
    # global scaling above, which was fit on all 250 rows and would
    # otherwise leak information about any later split into the data.
    composition_raw = get_raw_composition(matched_df, comp_cols, logger=logger)

    records = []
    rows_with_no_images_found = []
    rows_with_missing_targets = []

    for i, row in matched_df.iterrows():
        alloy = row["Alloy"]

        # Exclude any row missing one or more target values BEFORE doing
        # any image lookup — a row that can't supply a full target set
        # is unusable for a model that predicts all 4 properties at once.
        if row[TARGET_COLUMNS].isna().any():
            rows_with_missing_targets.append(alloy)
            continue

        # Pool every processed image from every folder this row's alloy
        # maps to (a list because of the HR61-T1 merge case).
        candidate_images = []
        for raw_dir in row["image_dirs"]:
            candidate_images.extend(find_processed_images(raw_dir, raw_root, processed_root))

        if not candidate_images:
            # Should not happen for a matched row — Phase 3 processed
            # every image in every matched folder. Flag loudly if it does.
            rows_with_no_images_found.append(alloy)
            continue

        chosen_image = rng.choice(candidate_images)

        record = {
            "Alloy": alloy,
            "alloy_group": get_alloy_group(alloy),
            "Temperature": row["Temperature, [C]"],
            "image_path": str(chosen_image),
        }
        for col in composition_clean.columns:
            record[col] = composition_clean.iloc[i][col]
        for col in composition_raw.columns:
            record[col] = composition_raw.iloc[i][col]
        for col in TARGET_COLUMNS:
            record[col] = row[col]

        records.append(record)

    if rows_with_missing_targets:
        logger.warning(f"{len(rows_with_missing_targets)} matched row(s) had missing target "
                        f"value(s), excluded: {rows_with_missing_targets}")

    if rows_with_no_images_found:
        logger.warning(f"{len(rows_with_no_images_found)} matched row(s) had no processed "
                        f"images available (investigate): {rows_with_no_images_found}")

    dataset = pd.DataFrame(records)

    logger.info(f"Built {len(dataset)} training samples from {len(matched_df)} matched rows")
    logger.info(f"Unique alloys represented: {dataset['Alloy'].nunique()}")
    logger.info("Samples per alloy group:")
    for group, count in dataset["alloy_group"].value_counts().items():
        logger.info(f"  {group}: {count}")

    metadata_dir = Path(dataset_cfg["metadata_dir"])
    metadata_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = metadata_dir / "dataset_manifest.csv"
    dataset.to_csv(manifest_path, index=False)
    logger.info(f"Manifest saved to {manifest_path}")

    return dataset


if __name__ == "__main__":
    # Manual check: python -m src.data.dataset_builder
    logger = get_logger("dataset_builder_manual_check")
    dataset = build_dataset(logger=logger)
    logger.info(f"Final dataset shape: {dataset.shape}")
    logger.info(f"Columns: {list(dataset.columns)}")
    logger.info(f"First 2 rows:\n{dataset.head(2).to_string()}")
