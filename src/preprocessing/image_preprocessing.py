"""
Image Preprocessing — Module 3: Image Preprocessing.

Scientific question this module answers (per the locked architecture):
    "Can raw SEM images be standardized without losing metallurgical
    information?"

Confirmed facts this module is built on (see docs/dataset_notes.md):
    - Every raw .bmp is 630x592.
    - Every image has a title label ("Electron Image N") baked into the
      top of the image and a scale bar ("100um" etc.) baked into the
      bottom — both are real pixel content, not metadata, and must be
      removed so the model (and Grad-CAM later) can't key off them.
    - A fixed crop of top=20, bottom=34, left=3, right=3 was tested and
      visually confirmed clean across images from multiple folders.

This module does three things, in order, per image:
    1. Crop  — remove the label/scale-bar region.
    2. Resize — to a fixed size the CNN expects.
    3. Normalize — pixel values scaled to 0-1.

It does NOT decide contrast enhancement or noise reduction — those are
optional per the blueprint ("if justified") and are deliberately left
out until there's a concrete reason to add them.
"""

from pathlib import Path

import numpy as np
from PIL import Image, UnidentifiedImageError

from src.utils.logger import get_logger


# ---------------------------------------------------------------------------
# Confirmed crop box and target size.
#
# CROP_BOX is in PIL's (left, top, right, bottom) order, as absolute pixel
# coordinates on the original 630x592 image. Do not change these numbers
# without re-verifying visually on images from multiple folders first —
# see docs/dataset_notes.md for how they were derived.
# ---------------------------------------------------------------------------
ORIGINAL_SIZE = (630, 592)          # (width, height) — as shipped in the dataset
CROP_BOX = (3, 20, 627, 558)        # (left, top, right, bottom)
CROPPED_SIZE = (624, 538)           # expected (width, height) after CROP_BOX

TARGET_SIZE = (224, 224)            # standard input size for resnet18 (see configs/model.yaml)


def crop_label_and_scalebar(image: Image.Image) -> Image.Image:
    """
    Remove the baked-in title text and scale bar using the confirmed
    fixed crop box. Assumes the image is the standard 630x592 raw size.
    """
    if image.size != ORIGINAL_SIZE:
        raise ValueError(
            f"Expected raw image size {ORIGINAL_SIZE}, got {image.size}. "
            "The fixed crop box is only valid for the confirmed original size — "
            "investigate this image before processing it."
        )
    return image.crop(CROP_BOX)


def preprocess_image(image_path) -> np.ndarray:
    """
    Full preprocessing pipeline for one image:
        crop -> resize -> normalize -> return as a numpy array.

    Returns a float32 array of shape (TARGET_SIZE[1], TARGET_SIZE[0], 3)
    with values in [0, 1].
    """
    with Image.open(image_path) as img:
        img = img.convert("RGB")  # ensure 3 channels even if source is grayscale-mode
        img = crop_label_and_scalebar(img)
        img = img.resize(TARGET_SIZE)
        array = np.array(img).astype(np.float32) / 255.0
    return array


def quality_check(array: np.ndarray, image_path) -> list:
    """
    Basic sanity checks on a processed image. Returns a list of problem
    strings (empty list = passed). Does not raise — the caller decides
    what to do with a failing image.
    """
    problems = []
    expected_shape = (TARGET_SIZE[1], TARGET_SIZE[0], 3)

    if array.shape != expected_shape:
        problems.append(f"unexpected shape {array.shape}, expected {expected_shape}")

    if array.min() < 0.0 or array.max() > 1.0:
        problems.append(f"pixel values out of [0,1] range: min={array.min()}, max={array.max()}")

    if array.std() < 0.01:
        # A near-blank / near-uniform image is suspicious for a real
        # micrograph — flag it rather than silently accepting it.
        problems.append(f"suspiciously low variance (std={array.std():.5f}) — possibly blank/corrupt")

    return problems


def preprocess_and_save(image_path, output_path, logger=None) -> bool:
    """
    Run the full pipeline on one image and save the result into
    data/processed/, preserving the alloy folder structure of data/raw/.

    Returns True on success, False if the image failed preprocessing or
    the quality check (and logs why).
    """
    image_path = Path(image_path)
    output_path = Path(output_path)

    if logger is None:
        logger = get_logger("image_preprocessing")

    try:
        array = preprocess_image(image_path)
    except (UnidentifiedImageError, OSError, ValueError) as e:
        logger.warning(f"FAILED to preprocess {image_path}: {e}")
        return False

    problems = quality_check(array, image_path)
    if problems:
        logger.warning(f"Quality check failed for {image_path}: {problems}")
        return False

    output_path.parent.mkdir(parents=True, exist_ok=True)
    # Save as .npy (raw array) rather than re-encoding to an image format —
    # this preserves the exact normalized float values the model will train
    # on, with no re-compression or color-space surprises.
    np.save(output_path.with_suffix(".npy"), array)
    return True


def preprocess_folder(raw_folder, processed_folder, logger=None) -> dict:
    """
    Preprocess every .bmp in raw_folder and save results into
    processed_folder, mirroring the same folder name.

    Returns a summary dict: {total, succeeded, failed, failed_paths}.
    """
    raw_folder = Path(raw_folder)
    processed_folder = Path(processed_folder)

    if logger is None:
        logger = get_logger("image_preprocessing")

    total = 0
    succeeded = 0
    failed_paths = []

    for img_path in raw_folder.glob("*.bmp"):
        total += 1
        out_path = processed_folder / img_path.name
        ok = preprocess_and_save(img_path, out_path, logger=logger)
        if ok:
            succeeded += 1
        else:
            failed_paths.append(str(img_path))

    logger.info(f"{raw_folder.name}: {succeeded}/{total} images preprocessed successfully")

    return {
        "folder": str(raw_folder),
        "total": total,
        "succeeded": succeeded,
        "failed": len(failed_paths),
        "failed_paths": failed_paths,
    }


if __name__ == "__main__":
    import sys
    from src.data.dataset_loader import load_dataset

    logger = get_logger("image_preprocessing_manual_check")

    if len(sys.argv) > 1:
        test_path = sys.argv[1]
        array = preprocess_image(test_path)
        logger.info(f"Processed shape: {array.shape}")
        logger.info(f"Pixel value range: min={array.min():.4f}, max={array.max():.4f}")
        problems = quality_check(array, test_path)
        logger.info(f"Quality check problems: {problems if problems else 'none'}")

    else:
        matched_df, _ = load_dataset(logger=logger)

        unique_dirs = set()
        for _, row in matched_df.iterrows():
            for image_dir in row["image_dirs"]:
                unique_dirs.add(Path(image_dir))

        raw_root = Path("data/raw")
        processed_root = Path("data/processed")

        total = 0
        succeeded = 0
        failed_all = []

        for raw_folder in sorted(unique_dirs):
            relative = raw_folder.relative_to(raw_root)
            processed_folder = processed_root / relative

            summary = preprocess_folder(raw_folder, processed_folder, logger=logger)
            total += summary["total"]
            succeeded += summary["succeeded"]
            failed_all.extend(summary["failed_paths"])

        logger.info("=== BATCH PREPROCESSING SUMMARY ===")
        logger.info(f"Folders processed: {len(unique_dirs)}")
        logger.info(f"Total images attempted: {total}")
        logger.info(f"Succeeded: {succeeded}")
        logger.info(f"Failed: {len(failed_all)}")
        if failed_all:
            logger.info("Failed paths:")
            for p in failed_all:
                logger.info(f"  {p}")
