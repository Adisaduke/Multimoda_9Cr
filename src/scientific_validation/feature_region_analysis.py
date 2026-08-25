"""
feature_region_analysis.py — Phase 12 (Scientific Validation)

Purpose
-------
Quantify, across every saved multimodal Grad-CAM heatmap, how often the
activation forms a RING/DONUT pattern (high activation surrounding a
low-activation interior region) versus other patterns (compact interior
peak, edge/border-clustered artifact, or diffuse/no clear pattern).

This turns the single flagged UTS example (true=786.2) into a systematic,
citable H3 statistic instead of one anecdote.

INPUT
-----
Reads the raw CAM .npy arrays written by the corrected
src/explainability/multimodal_explainability.py (the np.save() call added
right before save_gradcam_png()). Each file is one (image, property) pair:

    outputs/reports/multimodal_explainability/gradcam_raw/
        image_{index:03d}_{safe_property}_cam.npy

If gradcam_predictions.csv is found (same run, in the sibling gradcam/
folder), results are joined against it to attach alloy name, true value,
and predicted value to each row — useful for pulling up the matching PNG
overlay when manually confirming top candidates.

SCORING UNIT
------------
Scored per (image, property) pair — that is the actual granularity the
pipeline produces (4 heatmaps per image, one per target property). The
summary reports both an overall breakdown and a per-property breakdown,
since a pattern concentrated in one property (e.g. UTS) is a more specific,
more useful H3 finding than one number blended across all four.

USAGE
-----
    python src/scientific_validation/feature_region_analysis.py

    (or override paths explicitly:)
    python src/scientific_validation/feature_region_analysis.py \\
        --cam_dir outputs/reports/multimodal_explainability/gradcam_raw \\
        --predictions_csv outputs/reports/multimodal_explainability/gradcam/gradcam_predictions.csv \\
        --out_dir outputs/reports/scientific_validation

OUTPUTS
-------
    outputs/reports/scientific_validation/ring_pattern_results.csv
        one row per (image, property) heatmap: pattern label, zone
        activation metrics, and (if joined) alloy/true/predicted values.

    outputs/reports/scientific_validation/ring_pattern_summary.txt
        overall pattern percentages + per-property breakdown.

    Console: top ring/donut candidates by ring-to-center ratio, for manual
    visual confirmation against their PNG overlays before citing anything.

WHAT'S UNVERIFIED / WHAT TO CHECK
----------------------------------
- The radius thresholds below (CENTER_R, RING_R_INNER, RING_R_OUTER,
  BORDER_R, and the two ratio thresholds) are reasonable defaults, not
  tuned to your images. After running, open the top 5-10 ring_donut
  candidates' PNG overlays (via the png_file column, or reconstruct the
  path from image_index + property) and visually confirm the label is
  reasonable. Adjust thresholds and re-run if it's over/under-flagging —
  this script is fast, no need to touch the model or re-run Grad-CAM.
- Classifying a heatmap as "ring_donut" is a purely geometric statement
  about the activation map. It does NOT confirm the ring tracks a real
  grain/phase boundary in the underlying SEM image — that still needs a
  human eye on the overlay. This script only tells you which images are
  worth that closer look.
- Assumes heatmaps are roughly centered on the sample region, matching
  how the rest of the pipeline crops/resizes images. If that assumption
  is wrong for some images, the fixed-center zones won't line up with
  the real feature of interest.
"""

import argparse
import glob
import os
import re
import csv
import numpy as np

try:
    import pandas as pd
    HAVE_PANDAS = True
except ImportError:
    HAVE_PANDAS = False

# ---- Heuristic zone thresholds (normalized radius, 0 = center, 1 = edge of
# ---- inscribed circle). Adjust after inspecting top candidates.
CENTER_R = 0.25
RING_R_INNER = 0.35
RING_R_OUTER = 0.65
BORDER_R = 0.85

RING_VS_CENTER_RATIO = 1.3
RING_VS_BORDER_RATIO = 1.1

# ---- v2 additions (after manual PDF review found false positives) ----
#
# The original ring test only compared ZONE AVERAGES. That let a single
# hot blob sitting anywhere in the ring zone outvote a genuinely low
# center, even though a real ring needs high activation essentially all
# the way AROUND the center, not just somewhere in that radius band.
# Manual review of the 6 flagged candidates confirmed this: most were one
# or two blobs, not a closed band.
#
# Fix: split the ring zone into angular sectors and require most of them
# to be independently "hot" (i.e. the high activation has to close most
# of the way around the circle, not just occupy one arc).
N_ANGULAR_SECTORS = 8
MIN_ACTIVE_SECTORS = 6  # out of 8 (75%) must be hot for a genuine closed ring

# A sector counts as "hot" if its mean activation clears this multiple of
# the center zone's mean activation (same comparison logic as before, just
# applied per-sector instead of to the ring average as a whole).
SECTOR_VS_CENTER_RATIO = 1.2

# ---- Degenerate / near-blank heatmap check ----
#
# A few images (e.g. Yield Stress true=671.8, CPJ-1) looked almost blank on
# manual review -- faint scattered specks, no real hot region -- yet still
# got sorted into edge_artifact or produced a nan ring/center ratio (center
# activation of exactly 0). That's a different problem from border-hugging:
# it means Grad-CAM produced essentially no usable signal for that sample,
# not that it attended to the wrong place. Flag these separately so they
# don't get silently absorbed into the edge_artifact count.
DEGENERATE_HOT_THRESHOLD = 0.5   # "hot" pixel = activation above this
DEGENERATE_MAX_HOT_FRACTION = 0.005  # flag if fewer than 0.5% of pixels are hot

# ---- Default paths, matching multimodal_explainability.py's actual layout
DEFAULT_CAM_DIR = "outputs/reports/multimodal_explainability/gradcam_raw"
DEFAULT_PREDICTIONS_CSV = "outputs/reports/multimodal_explainability/gradcam/gradcam_predictions.csv"
DEFAULT_OUT_DIR = "outputs/reports/scientific_validation"

# filename pattern written by multimodal_explainability.py:
#   image_{index:03d}_{safe_property}_cam.npy
FILENAME_RE = re.compile(r"^image_(\d+)_(.+)_cam\.npy$")


def radial_zone_masks(h, w):
    yy, xx = np.mgrid[0:h, 0:w]
    cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
    r = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    r_norm = r / (min(h, w) / 2.0)

    center_mask = r_norm <= CENTER_R
    ring_mask = (r_norm >= RING_R_INNER) & (r_norm <= RING_R_OUTER)
    border_mask = r_norm >= BORDER_R
    return center_mask, ring_mask, border_mask


def angular_sector_means(cam, ring_mask, h, w):
    """Split the ring zone into N_ANGULAR_SECTORS wedges and return each
    wedge's mean activation. Used to test whether high activation actually
    closes most of the way around the center, not just sits in one arc."""
    yy, xx = np.mgrid[0:h, 0:w]
    cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
    theta = np.arctan2(yy - cy, xx - cx)  # range -pi..pi

    sector_width = 2 * np.pi / N_ANGULAR_SECTORS
    sector_means = []
    for i in range(N_ANGULAR_SECTORS):
        lo = -np.pi + i * sector_width
        hi = -np.pi + (i + 1) * sector_width
        sector_mask = ring_mask & (theta >= lo) & (theta < hi)
        if sector_mask.any():
            sector_means.append(cam[sector_mask].mean())
        else:
            sector_means.append(np.nan)
    return sector_means


def classify_cam(cam):
    cam = np.asarray(cam, dtype=np.float64)

    # ---- degenerate / near-blank check (on the RAW map, before any
    # ---- min-max stretch, since normalization always produces a "1.0"
    # ---- pixel even when the true signal is negligible) ----
    raw_span = cam.max() - cam.min()
    if raw_span <= 0:
        hot_fraction = 0.0
    else:
        cam_norm_check = (cam - cam.min()) / raw_span
        hot_fraction = float((cam_norm_check > DEGENERATE_HOT_THRESHOLD).mean())

    if hot_fraction < DEGENERATE_MAX_HOT_FRACTION:
        metrics = {
            "center_activation": float("nan"),
            "ring_activation": float("nan"),
            "border_activation": float("nan"),
            "ring_to_center_ratio": float("nan"),
            "active_sectors": 0,
            "hot_pixel_fraction": round(hot_fraction, 5),
        }
        return "degenerate_low_signal", metrics

    cmin, cmax = cam.min(), cam.max()
    if cmax > cmin:
        cam = (cam - cmin) / (cmax - cmin)

    h, w = cam.shape
    center_mask, ring_mask, border_mask = radial_zone_masks(h, w)

    center_act = cam[center_mask].mean() if center_mask.any() else np.nan
    ring_act = cam[ring_mask].mean() if ring_mask.any() else np.nan
    border_act = cam[border_mask].mean() if border_mask.any() else np.nan
    global_max = cam.max()

    # ---- v2 ring test: average AND angular closure ----
    sector_means = angular_sector_means(cam, ring_mask, h, w)
    active_sectors = sum(
        1 for m in sector_means
        if not np.isnan(m) and m > center_act * SECTOR_VS_CENTER_RATIO
    )

    is_ring = (
        ring_act > center_act * RING_VS_CENTER_RATIO
        and ring_act > border_act * RING_VS_BORDER_RATIO
        and center_act < 0.5 * global_max
        and active_sectors >= MIN_ACTIVE_SECTORS
    )
    is_border_artifact = (not is_ring) and (border_act >= ring_act) and (border_act >= center_act)
    is_compact_interior = (not is_ring) and (not is_border_artifact) and (center_act >= ring_act)

    if is_ring:
        label = "ring_donut"
    elif is_border_artifact:
        label = "edge_artifact"
    elif is_compact_interior:
        label = "compact_interior"
    else:
        label = "diffuse_other"

    metrics = {
        "center_activation": round(float(center_act), 4),
        "ring_activation": round(float(ring_act), 4),
        "border_activation": round(float(border_act), 4),
        "ring_to_center_ratio": round(float(ring_act / center_act), 4) if center_act > 0 else float("nan"),
        "active_sectors": active_sectors,
        "hot_pixel_fraction": round(hot_fraction, 5),
    }
    return label, metrics


def parse_filename(filename):
    """Extract (image_index, property_name) from the known naming pattern.
    Returns (None, None) if it doesn't match (file skipped, not crashed on)."""
    m = FILENAME_RE.match(filename)
    if not m:
        return None, None
    return int(m.group(1)), m.group(2)


def load_predictions_lookup(predictions_csv):
    """Build a dict keyed by cam_array_file -> row of extra metadata, if the
    predictions CSV exists and has that column (i.e. came from the corrected
    multimodal_explainability.py). Returns {} if unavailable."""
    if not predictions_csv or not os.path.exists(predictions_csv):
        return {}
    if not HAVE_PANDAS:
        print("pandas not available — skipping join with gradcam_predictions.csv "
              "(results will still be produced, just without alloy/true/predicted columns).")
        return {}

    df = pd.read_csv(predictions_csv)
    if "cam_array_file" not in df.columns:
        print(f"{predictions_csv} exists but has no 'cam_array_file' column — "
              f"it may be from an older run before the raw-array save was added. "
              f"Skipping join.")
        return {}

    lookup = {}
    for _, row in df.iterrows():
        key = os.path.normpath(str(row["cam_array_file"]))
        lookup[key] = row.to_dict()
    return lookup


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cam_dir", default=DEFAULT_CAM_DIR,
                         help=f"Directory containing raw CAM .npy files (default: {DEFAULT_CAM_DIR})")
    parser.add_argument("--predictions_csv", default=DEFAULT_PREDICTIONS_CSV,
                         help="gradcam_predictions.csv to join alloy/true/predicted metadata from (optional)")
    parser.add_argument("--out_dir", default=DEFAULT_OUT_DIR,
                         help=f"Directory to write results into (default: {DEFAULT_OUT_DIR})")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    cam_paths = sorted(glob.glob(os.path.join(args.cam_dir, "*.npy")))

    if not cam_paths:
        print(f"No .npy files found in {args.cam_dir}.")
        print("Check that you re-ran the corrected multimodal_explainability.py "
              "(the one with the np.save() line added) before running this script.")
        return

    predictions_lookup = load_predictions_lookup(args.predictions_csv)
    if predictions_lookup:
        print(f"Joined metadata from {args.predictions_csv} ({len(predictions_lookup)} rows).")

    rows = []
    skipped = 0
    for path in cam_paths:
        filename = os.path.basename(path)
        image_index, property_name = parse_filename(filename)
        if image_index is None:
            skipped += 1
            continue

        cam = np.load(path)
        label, metrics = classify_cam(cam)

        row = {
            "filename": filename,
            "image_index": image_index,
            "property": property_name,
            "pattern": label,
            **metrics,
        }

        meta = predictions_lookup.get(os.path.normpath(path))
        if meta:
            row["alloy"] = meta.get("alloy", "")
            row["true_value"] = meta.get("true_value", "")
            row["predicted_value"] = meta.get("predicted_value", "")
            row["png_file"] = meta.get("png_file", "")

        rows.append(row)

    if skipped:
        print(f"Skipped {skipped} file(s) that didn't match the expected naming pattern.")

    # ---- per-image-property CSV ----
    fieldnames = ["filename", "image_index", "property", "pattern",
                  "center_activation", "ring_activation", "border_activation",
                  "ring_to_center_ratio", "active_sectors", "hot_pixel_fraction",
                  "alloy", "true_value", "predicted_value", "png_file"]
    csv_path = os.path.join(args.out_dir, "ring_pattern_results.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    # ---- overall summary ----
    n = len(rows)
    counts = {}
    for r in rows:
        counts[r["pattern"]] = counts.get(r["pattern"], 0) + 1

    summary_lines = [f"Total (image, property) heatmaps analyzed: {n}", "", "Overall breakdown:"]
    for label, count in sorted(counts.items(), key=lambda x: -x[1]):
        pct = 100.0 * count / n
        summary_lines.append(f"  {label}: {count} ({pct:.1f}%)")

    # ---- per-property breakdown ----
    properties = sorted(set(r["property"] for r in rows))
    summary_lines.append("")
    summary_lines.append("Breakdown by property:")
    for prop in properties:
        prop_rows = [r for r in rows if r["property"] == prop]
        prop_n = len(prop_rows)
        summary_lines.append(f"  {prop} (n={prop_n}):")
        prop_counts = {}
        for r in prop_rows:
            prop_counts[r["pattern"]] = prop_counts.get(r["pattern"], 0) + 1
        for label, count in sorted(prop_counts.items(), key=lambda x: -x[1]):
            pct = 100.0 * count / prop_n
            summary_lines.append(f"    {label}: {count} ({pct:.1f}%)")

    summary_path = os.path.join(args.out_dir, "ring_pattern_summary.txt")
    with open(summary_path, "w") as f:
        f.write("\n".join(summary_lines))

    print("\n".join(summary_lines))

    # ---- top ring candidates for manual visual confirmation ----
    ring_rows = [r for r in rows if r["pattern"] == "ring_donut"]
    ring_rows.sort(key=lambda r: r["ring_to_center_ratio"], reverse=True)
    print("\nTop ring/donut candidates (visually confirm against PNG overlay before citing):")
    for r in ring_rows[:10]:
        alloy = r.get("alloy", "")
        png = r.get("png_file", "")
        print(f"  {r['filename']}  [{alloy}]  ring/center={r['ring_to_center_ratio']}  {png}")

    print(f"\nFull results: {csv_path}")
    print(f"Summary: {summary_path}")


if __name__ == "__main__":
    main()
