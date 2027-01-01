"""
Monte Carlo Dropout — Module 13: Uncertainty Quantification (Phase 13).

Scientific question this answers (per the locked architecture):
    "When should engineers trust the predictions?"

NOT the same thing as modality dropout (src/models/multimodal_model.py's
training-time branch-zeroing). That mechanism lets one multimodal
checkpoint serve image-only/composition-only/both inference. MC Dropout
is a completely different, inference-time technique: keep the model's
ordinary nn.Dropout layers ACTIVE during prediction (instead of the
normal eval()-time behavior of turning them off), run the same input
through the model many times, and use the spread across those runs as
an uncertainty estimate. The two are unrelated and must not be confused
in the paper.

Runs all three final checkpoints (composition_final.pt, image_final.pt,
multimodal_final.pt) over the full 246-row manifest, N_PASSES stochastic
forward passes each, and saves per-sample mean/std/95% CI in real units
(MPa, %) for every one of the four target properties.

STATS PROVENANCE (verified against each train_final_*.py before writing
this, not assumed):
    - composition_final.pt: target_stats computed fresh from the full
      246-row manifest at training time (train_final_composition.py,
      train_final() function). Composition features use the manifest's
      precomputed "_scaled" columns — no separate stats to refit.
    - image_final.pt: same pattern — target_stats from the full
      manifest (train_final_image.py, train_final()).
    - multimodal_final.pt: target_stats AND composition mean/std both
      computed fresh from the full manifest (train_final_multimodal.py,
      train_final()). This script reproduces that exact computation so
      the standardization matches what each checkpoint was actually
      trained against.

KNOWN LIMITATION (locked decision, see project memory — Phase 13 dropout
audit): the multimodal model's image branch (EfficientNet-B0 with its
classifier replaced by nn.Identity()) has NO dropout layers anywhere in
it. That was a deliberate Phase 7 architecture choice, kept as-is here
rather than retrained, to avoid diverging from the architecture every
other locked result (LOOCV, ablation, SHAP, Grad-CAM) was computed
against. Consequence: the multimodal model's MC Dropout stochasticity
comes ONLY from the composition branch and fusion head — the image
branch's contribution is identical on every one of the N_PASSES runs.
This must be stated plainly wherever multimodal uncertainty is reported.
The composition-only and image-only models have no such gap; their
uncertainty estimates are complete.

Run (matches this project's existing entry-point convention):
    python -m src.uncertainty.mc_dropout
"""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.ablation.composition_only import (
    CompositionOnlyModel,
    compute_target_stats as compute_target_stats_composition,
    to_tensors,
    TARGET_COLUMNS,
)
from src.ablation.image_only import (
    EfficientNetImageOnlyModel,
    ImageOnlyDataset,
    compute_target_stats as compute_target_stats_image,
)
from src.models.multimodal_model import (
    MultimodalModel,
    MultimodalDataset,
    compute_target_stats as compute_target_stats_multimodal,
    get_composition_columns,
    destandardize_targets as destandardize_multimodal,
)
from src.ablation.composition_only import destandardize_targets as destandardize_composition
from src.ablation.image_only import destandardize_targets as destandardize_image
from src.utils.device import get_device


DEVICE = get_device()
MANIFEST_PATH = "data/metadata/dataset_manifest.csv"
OUTPUT_DIR = Path("outputs/reports/uncertainty")

N_PASSES = 100          # stochastic forward passes per sample
BATCH_SIZE_IMAGE = 16   # only affects image/multimodal loops; BatchNorm
                         # stays in eval-mode running-stats behavior
                         # regardless of batch size (see enable_mc_dropout),
                         # so this is safe at any batch size, unlike the
                         # LOOCV batch-size-1 BatchNorm crash from Phase 8.


# ============================================================================
# CORE MC DROPOUT MECHANISM
# ============================================================================

def enable_mc_dropout(model):
    """
    Puts the model in the correct state for MC Dropout: everything in
    eval() mode (so BatchNorm uses its running statistics, not batch
    statistics — critical for the image/multimodal models, and what
    avoids reopening the Phase 8 BatchNorm-batch-size-1 crash), EXCEPT
    nn.Dropout layers, which are explicitly flipped back to train()
    mode so they keep randomly zeroing activations on every call.
    """
    model.eval()
    for module in model.modules():
        if isinstance(module, nn.Dropout):
            module.train()
    return model


def summarize_passes(all_preds, target_columns):
    """
    all_preds: numpy array, shape (N_PASSES, N_SAMPLES, N_TARGETS), real units.
    Returns a dict of per-target-column DataFrame-ready arrays: mean, std,
    and a 95% confidence interval (normal approximation: mean +/- 1.96*std,
    consistent with how the rest of this project reports mean+/-std for
    LOOCV and ablation results).
    """
    mean_pred = all_preds.mean(axis=0)   # (N_SAMPLES, N_TARGETS)
    std_pred = all_preds.std(axis=0, ddof=1)
    ci_lower = mean_pred - 1.96 * std_pred
    ci_upper = mean_pred + 1.96 * std_pred
    return mean_pred, std_pred, ci_lower, ci_upper


def build_results_df(manifest, mean_pred, std_pred, ci_lower, ci_upper, target_columns):
    """
    Long-format results: one row per (sample, property). Keeps whatever
    identifying columns exist in the manifest (row index and image_path
    are guaranteed; alloy_group is included if present, not assumed).
    """
    rows = []
    has_alloy_group = "alloy_group" in manifest.columns
    has_image_path = "image_path" in manifest.columns

    for i in range(len(manifest)):
        for j, col in enumerate(target_columns):
            row = {
                "row_index": i,
                "property": col,
            }
            if has_image_path:
                row["image_path"] = manifest.iloc[i]["image_path"]
            if has_alloy_group:
                row["alloy_group"] = manifest.iloc[i]["alloy_group"]
            row["true_value"] = float(manifest.iloc[i][col])
            row["mean_prediction"] = float(mean_pred[i, j])
            row["std_uncertainty"] = float(std_pred[i, j])
            row["ci_lower_95"] = float(ci_lower[i, j])
            row["ci_upper_95"] = float(ci_upper[i, j])
            row["abs_error"] = abs(row["true_value"] - row["mean_prediction"])
            row["true_within_ci"] = bool(
                ci_lower[i, j] <= row["true_value"] <= ci_upper[i, j]
            )
            rows.append(row)
    return pd.DataFrame(rows)


# ============================================================================
# COMPOSITION MODEL
# ============================================================================

def run_mc_dropout_composition(manifest, checkpoint_path="checkpoints/composition_final.pt"):
    print("=" * 70)
    print("MC DROPOUT — COMPOSITION MODEL")
    print("=" * 70)

    target_stats = compute_target_stats_composition(manifest)
    X_all, _ = to_tensors(manifest, target_stats)
    X_all = X_all.to(DEVICE)

    model = CompositionOnlyModel().to(DEVICE)
    model.load_state_dict(torch.load(checkpoint_path, map_location=DEVICE))
    enable_mc_dropout(model)

    all_preds = np.zeros((N_PASSES, len(manifest), len(TARGET_COLUMNS)), dtype=np.float64)

    with torch.no_grad():
        for p in range(N_PASSES):
            output = model(X_all)
            output_real = destandardize_composition(output.cpu(), target_stats)
            all_preds[p] = output_real.numpy()
            if (p + 1) % 20 == 0:
                print(f"  pass {p + 1}/{N_PASSES}")

    mean_pred, std_pred, ci_lower, ci_upper = summarize_passes(all_preds, TARGET_COLUMNS)
    results_df = build_results_df(manifest, mean_pred, std_pred, ci_lower, ci_upper, TARGET_COLUMNS)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(OUTPUT_DIR / "composition_mc_dropout.csv", index=False)
    np.save(OUTPUT_DIR / "composition_mc_dropout_raw.npy", all_preds)

    print(f"Saved: {OUTPUT_DIR / 'composition_mc_dropout.csv'}")
    print(f"Raw passes saved: {OUTPUT_DIR / 'composition_mc_dropout_raw.npy'}")
    return results_df


# ============================================================================
# IMAGE MODEL
# ============================================================================

def run_mc_dropout_image(manifest, checkpoint_path="checkpoints/image_final.pt"):
    print("=" * 70)
    print("MC DROPOUT — IMAGE MODEL")
    print("=" * 70)

    target_stats = compute_target_stats_image(manifest)
    dataset = ImageOnlyDataset(manifest, target_stats, augment=False)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE_IMAGE, shuffle=False)

    model = EfficientNetImageOnlyModel().to(DEVICE)
    model.load_state_dict(torch.load(checkpoint_path, map_location=DEVICE))
    enable_mc_dropout(model)

    all_preds = np.zeros((N_PASSES, len(manifest), len(TARGET_COLUMNS)), dtype=np.float64)

    with torch.no_grad():
        for p in range(N_PASSES):
            offset = 0
            for x, _ in loader:
                x = x.to(DEVICE)
                output = model(x)
                output_real = destandardize_image(output.cpu(), target_stats)
                batch_n = output_real.shape[0]
                all_preds[p, offset:offset + batch_n] = output_real.numpy()
                offset += batch_n
            if (p + 1) % 20 == 0:
                print(f"  pass {p + 1}/{N_PASSES}")

    mean_pred, std_pred, ci_lower, ci_upper = summarize_passes(all_preds, TARGET_COLUMNS)
    results_df = build_results_df(manifest, mean_pred, std_pred, ci_lower, ci_upper, TARGET_COLUMNS)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(OUTPUT_DIR / "image_mc_dropout.csv", index=False)
    np.save(OUTPUT_DIR / "image_mc_dropout_raw.npy", all_preds)

    print(f"Saved: {OUTPUT_DIR / 'image_mc_dropout.csv'}")
    print(f"Raw passes saved: {OUTPUT_DIR / 'image_mc_dropout_raw.npy'}")
    return results_df


# ============================================================================
# MULTIMODAL MODEL
# ============================================================================

def run_mc_dropout_multimodal(manifest, checkpoint_path="checkpoints/multimodal_final.pt"):
    print("=" * 70)
    print("MC DROPOUT — MULTIMODAL MODEL")
    print("=" * 70)
    print("NOTE: image branch has no dropout layers (see module docstring) —")
    print("stochasticity here comes from the composition branch + fusion head only.")

    target_stats = compute_target_stats_multimodal(manifest)
    composition_columns = get_composition_columns(manifest)

    # Full-dataset composition statistics — same computation as
    # train_final_multimodal.py's train_final(), reproduced exactly.
    composition_means = manifest[composition_columns].mean().values.astype("float64")
    composition_stds = manifest[composition_columns].std(ddof=1).values.astype("float64")
    composition_stds[composition_stds <= 0] = 1.0

    # Both modalities always present — matches the locked rule that
    # official/reportable multimodal scores never use modality dropout.
    dataset = MultimodalDataset(
        manifest, target_stats, composition_columns, composition_means, composition_stds,
        augment=False, modality_dropout=False,
    )
    loader = DataLoader(dataset, batch_size=BATCH_SIZE_IMAGE, shuffle=False)

    model = MultimodalModel().to(DEVICE)
    model.load_state_dict(torch.load(checkpoint_path, map_location=DEVICE))
    enable_mc_dropout(model)

    all_preds = np.zeros((N_PASSES, len(manifest), len(TARGET_COLUMNS)), dtype=np.float64)

    with torch.no_grad():
        for p in range(N_PASSES):
            offset = 0
            for image, composition, image_present, composition_present, _ in loader:
                image = image.to(DEVICE)
                composition = composition.to(DEVICE)
                image_present = image_present.to(DEVICE)
                composition_present = composition_present.to(DEVICE)

                output = model(image, composition, image_present, composition_present)
                output_real = destandardize_multimodal(output.cpu(), target_stats)
                batch_n = output_real.shape[0]
                all_preds[p, offset:offset + batch_n] = output_real.numpy()
                offset += batch_n
            if (p + 1) % 20 == 0:
                print(f"  pass {p + 1}/{N_PASSES}")

    mean_pred, std_pred, ci_lower, ci_upper = summarize_passes(all_preds, TARGET_COLUMNS)
    results_df = build_results_df(manifest, mean_pred, std_pred, ci_lower, ci_upper, TARGET_COLUMNS)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(OUTPUT_DIR / "multimodal_mc_dropout.csv", index=False)
    np.save(OUTPUT_DIR / "multimodal_mc_dropout_raw.npy", all_preds)

    print(f"Saved: {OUTPUT_DIR / 'multimodal_mc_dropout.csv'}")
    print(f"Raw passes saved: {OUTPUT_DIR / 'multimodal_mc_dropout_raw.npy'}")
    return results_df


# ============================================================================
# SUMMARY ACROSS ALL THREE MODELS
# ============================================================================

def print_overall_summary(name, results_df):
    print(f"\n--- {name} summary ---")
    print(f"Mean uncertainty (std) per property:")
    print(results_df.groupby("property")["std_uncertainty"].mean().round(3))
    coverage = results_df["true_within_ci"].mean() * 100
    print(f"Empirical 95% CI coverage (true value falls inside predicted "
          f"interval): {coverage:.1f}% of {len(results_df)} (sample, property) rows "
          f"(a well-calibrated 95% interval should land close to 95%, not "
          f"proof of calibration on its own, but a useful sanity check)")


if __name__ == "__main__":
    # python -m src.uncertainty.mc_dropout

    manifest = pd.read_csv(MANIFEST_PATH)
    manifest = manifest.dropna(subset=TARGET_COLUMNS).reset_index(drop=True)
    print(f"Rows: {len(manifest)}")
    print(f"MC Dropout passes per model: {N_PASSES}\n")

    composition_results = run_mc_dropout_composition(manifest)
    image_results = run_mc_dropout_image(manifest)
    multimodal_results = run_mc_dropout_multimodal(manifest)

    print("\n" + "=" * 70)
    print("ALL THREE MODELS COMPLETE")
    print("=" * 70)
    print_overall_summary("Composition", composition_results)
    print_overall_summary("Image", image_results)
    print_overall_summary("Multimodal", multimodal_results)
