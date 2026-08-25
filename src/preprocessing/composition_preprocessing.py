
"""
Composition Preprocessing — Module 4: Composition Processing.

Scientific question this module answers (per the locked architecture):
"How should alloy chemistry be represented for learning?"

Confirmed facts this module is built on (see docs/dataset_notes.md):
- Re, Zr, and Y are 100% blank across every matched row — dropped
entirely (Re's only 15 real values in the full 400-row CSV
belonged to CPJ-7G/CPJ-7I, both excluded from the 250 matched
rows, so it becomes 100% empty once filtered to matched rows).
- Some cells contain below-detection-limit strings like "<0.010"
(confirmed: Mn, Mo, W, Nb, Al, Ta, V columns, only within certain
HR alloys — P and Cu also have these strings but only in JMP rows,
which are already excluded from the matched dataset).
- Genuine blanks mean "not detected" per the dataset's own
documentation, i.e. that element is essentially absent.

This module takes the matched_df produced by dataset_loader.load_dataset()
and returns two things:
1. clean_composition() — a fully numeric, STANDARDIZED composition
table (mean=0, std=1 per column), computed from ALL 250 matched
rows. This is what's stored as the `*_scaled` columns in the
manifest and was used for Phase 6's first-pass models.
2. get_raw_composition() — the same cleaning (empty columns dropped,
detection-limit strings converted, blanks filled) but WITHOUT
standardizing. Added after Stage A v3.1's audit flagged that the
global `*_scaled` values were computed on all 250 rows before any
train/dev/test alloy split existed — meaning any later split
(Stage A's outer test set, Phase 8's LOOCV folds) would otherwise
be evaluated using composition values that were indirectly
influenced by the very data being held out. Downstream scripts
should use get_raw_composition() and fit their OWN mean/std from
only their own training portion, the same way targets are already
correctly handled in composition_only.py and the Stage A scripts.

This module does NOT touch images or targets.
"""

import re

import numpy as np
import pandas as pd

from src.utils.logger import get_logger

# Columns confirmed 100% empty in the matched dataset — dropped outright.

EMPTY_COLUMNS = ["Re", "Zr", "Y"]


def parse_detection_limit(value):
    """
    Convert a single composition cell to a real number.

    - A normal number stays as-is.
    - A below-detection-limit string like "<0.010" becomes half that
      value (0.005) — the standard materials-science convention for
      "somewhere between 0 and the detection limit."
    - A blank (NaN) becomes 0.0 — per this dataset's own documentation,
      blank means "not detected," i.e. effectively absent.
    """
    if pd.isna(value):
        return 0.0

    if isinstance(value, str):
        value = value.strip()
        match = re.match(r"^<\s*([\d.]+)$", value)
        if match:
            limit = float(match.group(1))
            return limit / 2.0

        # A plain numeric string (e.g. "0.15") that pandas didn't
        # auto-convert for some reason — handle it directly rather
        # than silently failing.
        return float(value)

    return float(value)


def clean_composition(
    matched_df: pd.DataFrame, comp_cols: list, logger=None
) -> pd.DataFrame:
    """
    Full Module 4 pipeline:
    1. Drop columns confirmed 100% empty.
    2. Parse every remaining cell (numbers, "<X" strings, blanks)
       into a real float.
    3. Standardize each column (mean 0, std 1) using ALL matched rows.

    Returns a new DataFrame containing ONLY the cleaned, standardized
    composition columns (named "<element>_scaled"), in the same row
    order as matched_df, so it can be joined back to matched_df by
    position (Module 5's job).

    NOTE: this standardization uses the full 250-row matched dataset.
    For any script that splits data into train/dev/test subsets (Stage A
    architecture comparisons, Phase 8 LOOCV), use get_raw_composition()
    instead and fit scaling per-subset — see module docstring.
    """
    if logger is None:
        logger = get_logger("composition_preprocessing")

    usable_cols = [c for c in comp_cols if c not in EMPTY_COLUMNS]
    dropped = [c for c in comp_cols if c in EMPTY_COLUMNS]
    logger.info(f"Dropping empty columns: {dropped}")
    logger.info(
        f"Remaining composition columns ({len(usable_cols)}): {usable_cols}"
    )

    # CHANGED: applymap() -> map()
    parsed = matched_df[usable_cols].map(parse_detection_limit)

    detection_limit_count = 0
    for col in usable_cols:
        detection_limit_count += (
            matched_df[col].astype(str).str.match(r"^\s*<").sum()
        )
    logger.info(
        f"Converted {detection_limit_count} below-detection-limit "
        f"cell(s) to half-limit values"
    )

    blank_count = matched_df[usable_cols].isna().sum().sum()
    logger.info(f"Filled {blank_count} blank cell(s) with 0.0")

    means = parsed.mean()
    stds = parsed.std()
    stds_safe = stds.replace(
        0, 1.0
    )  # guard against a zero-variance column causing divide-by-zero

    standardized = (parsed - means) / stds_safe
    standardized.columns = [f"{c}_scaled" for c in usable_cols]

    logger.info(
        f"Standardized {len(usable_cols)} columns (mean=0, std=1 each)"
    )
    logger.info(f"Output shape: {standardized.shape}")

    return standardized.reset_index(drop=True), means, stds_safe


def get_raw_composition(
    matched_df: pd.DataFrame, comp_cols: list, logger=None
) -> pd.DataFrame:
    """
    Same cleaning as clean_composition (drop empty columns, convert
    detection-limit strings, fill blanks) but WITHOUT standardizing.

    Use this in any script that splits data into train/dev/test subsets
    (Stage A architecture comparisons, Phase 8 LOOCV folds) — fit your
    OWN mean/std from only your training portion of these raw values,
    the same way target standardization is already correctly handled
    per-fold. This avoids the global scaling leakage that clean_composition()
    has (it's fit once on all 250 rows, before any later split exists).

    Returns columns named "<element>_raw", same row order as matched_df.
    """
    if logger is None:
        logger = get_logger("composition_preprocessing")

    usable_cols = [c for c in comp_cols if c not in EMPTY_COLUMNS]

    # CHANGED: applymap() -> map()
    parsed = matched_df[usable_cols].map(parse_detection_limit)

    parsed.columns = [f"{c}_raw" for c in usable_cols]

    logger.info(
        f"get_raw_composition: {len(usable_cols)} columns, unscaled, "
        f"ready for per-subset fitting"
    )

    return parsed.reset_index(drop=True)


if __name__ == "__main__":
    # Manual check: python -m src.preprocessing.composition_preprocessing
    from src.data.dataset_loader import load_dataset

    logger = get_logger("composition_preprocessing_manual_check")
    matched_df, _ = load_dataset(logger=logger)

    known_prefix = [
        "Alloy ID",
        "Alloy",
        "Temperature, [C]",
        "Yield Stress, [MPa]",
        "Ultimate Tensile Stress, [MPa]",
        "Tensile elongation [%]",
        "Reduction area [%]",
        "image_dirs",
    ]
    comp_cols = [c for c in matched_df.columns if c not in known_prefix]

    cleaned, means, stds = clean_composition(
        matched_df, comp_cols, logger=logger
    )
    raw = get_raw_composition(
        matched_df, comp_cols, logger=logger
    )

    logger.info("First 3 rows of cleaned (scaled) composition table:")
    logger.info(f"\n{cleaned.head(3).to_string()}")
    logger.info(
        f"Any remaining NaN values (scaled): "
        f"{cleaned.isna().sum().sum()}"
    )

    logger.info("First 3 rows of raw (unscaled) composition table:")
    logger.info(f"\n{raw.head(3).to_string()}")
    logger.info(
        f"Any remaining NaN values (raw): "
        f"{raw.isna().sum().sum()}"
    )
