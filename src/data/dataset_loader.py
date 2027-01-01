"""
Dataset Loader — Module 1: Dataset Management.

Scientific question this module answers (per the locked architecture):
    "Are the data correctly paired and trustworthy?"

This module loads the NETL EDX 9% Cr Steels CSV and matches every row to
its microstructure image folder, applying the exclusion/merge rules that
were confirmed by manual inspection of the actual downloaded dataset
(see docs/dataset_notes.md for the full reasoning behind each rule).

It does NOT clean or normalize composition values (that is Module 4 —
composition_preprocessing.py) and does NOT preprocess images (Module 3).
Its only job is: given the raw CSV and raw image folders, produce a
reliable table of which rows have a usable, correctly-matched image,
and a clear, logged account of which rows were excluded and why.
"""

import re
from pathlib import Path
from dataclasses import dataclass, field

import pandas as pd

from src.utils.config import load_config
from src.utils.logger import get_logger


# ---------------------------------------------------------------------------
# Confirmed exclusion / merge rules.
#
# These were derived from manually inspecting the actual downloaded dataset
# (CSV rows vs. real image folder listings), not assumed from naming alone.
# Do not "fix" an entry here without re-verifying against the real files —
# see docs/dataset_notes.md for how each one was confirmed.
# ---------------------------------------------------------------------------

# Alloys with valid composition + properties but NO image folder at all.
IMAGE_MISSING_ALLOYS = {
    "JMP-01A", "JMP-01B", "JMP-02", "JMP-03", "JMP-05", "JMP-06", "JMP-07", "JMP-08",
    "HR62-T1", "HR63-T1", "HR64-T1",
    # CPJ-7 family members confirmed to have DIFFERENT composition from CPJ-7
    # (not replicate specimens) and no folder of their own — see dataset_notes.md.
    "CPJ-7B", "CPJ-7C", "CPJ-7D", "CPJ-7E", "CPJ-7F", "CPJ-7G", "CPJ-7H", "CPJ-7I", "CPJ-7N",
}

# Alloys with a valid image folder but composition entirely missing.
COMPOSITION_MISSING_ALLOYS = {
    "CPJ-10A",
}

# One CSV alloy name whose images are split across two folders that share the
# same composition — both must be pooled together, not treated as separate
# alloys and not treated as a conflict.
MERGE_MAP = {
    "HR61-T1": ["HR61-B", "HR61-B2"],
}


@dataclass
class MatchResult:
    """One row's outcome after attempting to match it to image folder(s)."""
    alloy: str
    matched: bool
    image_dirs: list = field(default_factory=list)
    reason: str = ""


def normalize_hr_name(alloy: str) -> str:
    """
    HR alloys: CSV uses '-T1' suffix (e.g. HR52-T1), folders use a '-B'
    suffix with inconsistent casing/spacing (e.g. Hr52-B, HR-61-B, HR59-BB).
    Extract just the numeric part to match on.
    """
    match = re.search(r"(\d+)", alloy)
    return match.group(1) if match else alloy


def normalize_cpj_name(alloy: str) -> str:
    """
    CPJ alloys: CSV uses 'CPJ-7', 'CPJ-7J', 'CPJ-8A' style names,
    folders use 'cpj7', 'cpj7j', 'cpj8a' (no dash, lowercase).
    """
    return alloy.replace("-", "").lower()


def normalize_p92_name(alloy: str) -> str:
    """
    P92 alloys: CSV uses P92STD/P92HBN/P92LBN/TAF,
    folders use P92/p92hbn/p92lbn/TAF (STD folder is just named 'P92').
    """
    mapping = {"P92STD": "p92", "P92HBN": "p92hbn", "P92LBN": "p92lbn", "TAF": "taf"}
    return mapping.get(alloy, alloy.lower())


def build_folder_index(raw_dir: Path) -> dict:
    """
    Walk data/raw/ once and build {normalized_folder_name: full_path}
    for every alloy image folder across HR, CPJ, and P92.
    Doing this once up front avoids repeated disk walks per CSV row.
    """
    index = {}

    hr_root = raw_dir / "hr_alloys20220208"
    if hr_root.exists():
        for folder in hr_root.iterdir():
            if folder.is_dir():
                num = normalize_hr_name(folder.name)
                index[f"hr:{num}"] = index.get(f"hr:{num}", []) + [folder]

    cpj_root = raw_dir / "CPJ_alloys"
    if cpj_root.exists():
        for folder in cpj_root.iterdir():
            if folder.is_dir():
                index[f"cpj:{folder.name.lower()}"] = [folder]

    p92_root = raw_dir / "p92_alloys" / "P92 Other"
    if p92_root.exists():
        for folder in p92_root.iterdir():
            if folder.is_dir():
                index[f"p92:{folder.name.lower()}"] = [folder]

    return index


def match_alloy_to_images(alloy: str, folder_index: dict) -> MatchResult:
    """
    Apply the confirmed rules, in order:
      1. Known image-missing alloy -> excluded, reason recorded.
      2. Known merge case -> pooled folders returned.
      3. Otherwise -> normalize by alloy group and look up in folder_index.
    """
    if alloy in IMAGE_MISSING_ALLOYS:
        return MatchResult(alloy, matched=False, reason="no image folder exists for this alloy (confirmed)")

    if alloy in MERGE_MAP:
        dirs = []
        for name in MERGE_MAP[alloy]:
            num = normalize_hr_name(name)
            dirs.extend(folder_index.get(f"hr:{num}", []))
        if dirs:
            return MatchResult(alloy, matched=True, image_dirs=dirs)
        return MatchResult(alloy, matched=False, reason="merge folders not found on disk")

    if alloy.startswith("HR"):
        num = normalize_hr_name(alloy)
        dirs = folder_index.get(f"hr:{num}", [])
    elif alloy.startswith("CPJ"):
        key = normalize_cpj_name(alloy)
        dirs = folder_index.get(f"cpj:{key}", [])
    elif alloy.startswith("P92") or alloy == "TAF":
        key = normalize_p92_name(alloy)
        dirs = folder_index.get(f"p92:{key}", [])
    else:
        return MatchResult(alloy, matched=False, reason=f"unrecognized alloy group prefix for '{alloy}'")

    if dirs:
        return MatchResult(alloy, matched=True, image_dirs=dirs)
    return MatchResult(alloy, matched=False, reason="no matching folder found on disk (unexpected — investigate)")


def load_raw_csv(csv_path: Path) -> pd.DataFrame:
    """
    Load the CSV and drop fully-blank spacer rows (confirmed: one exists
    between the CPJ and HR sections, likely a formatting artifact).
    """
    df = pd.read_csv(csv_path)
    before = len(df)
    df = df.dropna(how="all").reset_index(drop=True)
    dropped = before - len(df)
    return df, dropped


def load_dataset(logger=None):
    """
    Main entry point. Returns:
        matched_df   : DataFrame of rows with a confirmed image match,
                       plus an 'image_dirs' column (list of Path objects).
        excluded_df  : DataFrame of rows that could not be matched,
                       with a 'reason' column.
    """
    if logger is None:
        logger = get_logger("dataset_loader")

    dataset_cfg = load_config("dataset")["dataset"]
    raw_dir = Path(dataset_cfg["raw_dir"])
    csv_path = raw_dir / "tensile-properties-from-jeffs-ml-sheet-20220208.csv"

    logger.info(f"Loading CSV: {csv_path}")
    df, dropped_blank = load_raw_csv(csv_path)
    logger.info(f"Loaded {len(df)} real rows (dropped {dropped_blank} fully-blank spacer row(s))")

    logger.info("Indexing image folders on disk...")
    folder_index = build_folder_index(raw_dir)
    logger.info(f"Indexed {len(folder_index)} image folder keys")

    comp_cols = dataset_cfg.get("composition_columns") or []
    if not comp_cols:
        # Auto-detect: everything after the known property columns.
        known_prefix = ["Alloy ID", "Alloy", "Temperature, [C]", "Yield Stress, [MPa]",
                         "Ultimate Tensile Stress, [MPa]", "Tensile elongation [%]", "Reduction area [%]"]
        comp_cols = [c for c in df.columns if c not in known_prefix]
        logger.info(f"Auto-detected {len(comp_cols)} composition columns: {comp_cols}")

    matched_rows = []
    excluded_rows = []

    for _, row in df.iterrows():
        alloy = str(row["Alloy"]).strip()

        if alloy in COMPOSITION_MISSING_ALLOYS:
            excluded_rows.append({**row.to_dict(), "reason": "composition entirely missing for this alloy (confirmed)"})
            continue

        # A row can also be missing composition without being on our known
        # list — catch that generically too, since new gaps can appear in
        # rows we haven't manually reviewed.
        if row[comp_cols].isna().all():
            excluded_rows.append({**row.to_dict(), "reason": "composition entirely missing (auto-detected)"})
            continue

        result = match_alloy_to_images(alloy, folder_index)
        if result.matched:
            matched_rows.append({**row.to_dict(), "image_dirs": result.image_dirs})
        else:
            excluded_rows.append({**row.to_dict(), "reason": result.reason})

    matched_df = pd.DataFrame(matched_rows)
    excluded_df = pd.DataFrame(excluded_rows)

    logger.info(f"Matched rows (usable for multimodal): {len(matched_df)}")
    logger.info(f"Excluded rows: {len(excluded_df)}")
    if len(excluded_df) > 0:
        logger.info("Excluded row counts by reason:")
        for reason, count in excluded_df["reason"].value_counts().items():
            logger.info(f"  {count:>4}  {reason}")

    return matched_df, excluded_df


if __name__ == "__main__":
    # Manual check: python -m src.data.dataset_loader
    matched, excluded = load_dataset()
    print(f"\nMatched: {len(matched)} rows | Excluded: {len(excluded)} rows")
