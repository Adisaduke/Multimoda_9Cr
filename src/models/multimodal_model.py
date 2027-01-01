"""
Multimodal Model — Module 6: Multimodal Model (Phase 7).

Scientific question this model answers (per the locked architecture):
    "Can chemistry and microstructure jointly improve prediction?"
    (Central to H1 — the multimodal model's score, evaluated with BOTH
    inputs present, is what gets compared against composition_only.py
    and image_only.py in the ablation study.)

Architecture
------------
    SEM Image                    Composition (21 raw values)
        |                                |
  EfficientNet-B0                   MLP branch (21->64->32,
  (locked freeze: first             same first two layers as
  half of feature blocks            composition_only.py, minus
  frozen, second half +             its final 32->4 layer — we
  pooled output kept —              want FEATURES here, not a
  classifier replaced with          finished prediction)
  Identity so forward()                   |
  returns the raw 1280-dim          composition features (32-dim)
  pooled feature vector,
  not a premature prediction)
        |                                |
  image features (1280-dim)              |
        |                                |
        +---------- FUSION -------------+
        |
  concat: [image_features(1280), composition_features(32),
           image_present(1), composition_present(1)] = 1314-dim
        |
  Fusion FC -> ReLU -> Dropout -> Linear -> 4 predictions
  (Yield Stress, UTS, Elongation, Reduction of Area)

Why presence flags, not just zeros for a missing modality
-----------------------------------------------------------
Zero is a real, meaningful composition value (an element can genuinely
be absent from an alloy) — so a bare zero vector is ambiguous between
"this element truly isn't present" and "this branch was skipped
entirely." The explicit image_present/composition_present flags let
the fusion layer distinguish the two, exactly as locked when this
design was decided (see Streamlit inference notes).

Modality dropout (training only, never during validation/test)
-----------------------------------------------------------------
For each TRAINING sample, independently: ~1/3 of the time both inputs
are kept, ~1/3 the composition branch is zeroed (image_present=1,
composition_present=0), ~1/3 the image branch is zeroed
(image_present=0, composition_present=1). This is what lets ONE
trained checkpoint later serve flexible Streamlit inference (image
only, composition only, or both) with no separate model needed.

VALIDATION/TEST DATA IS NEVER MODALITY-DROPPED — both inputs are
always present when evaluating, because the model's OFFICIAL ablation
score (used to compare against composition_only.py and image_only.py
for H1) must reflect true multimodal performance, not a degraded mode.
This was locked explicitly to avoid conflating the ablation study with
the inference-flexibility feature.

Composition scaling
--------------------
Uses the "*_raw" (unscaled) composition columns and fits its own
mean/std from the TRAINING split only — same leak-avoidance pattern
established in Stage A, applied here from the start rather than
re-discovered later.

This file's own training run (quick 80/20 split) is a baseline
sanity-check, same as composition_only.py and image_only.py — NOT yet
the paper's final multimodal result. That comes from Phase 8's LOOCV.
"""

import copy
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

import torchvision.models as tv_models

from src.utils.device import get_device
from src.utils.config import load_config
from src.utils.logger import get_logger
from src.validation.split_manager import quick_split

try:
    from torchvision.models import efficientnet_b0
    EFFICIENTNET_AVAILABLE = True
except ImportError:
    EFFICIENTNET_AVAILABLE = False


TARGET_COLUMNS = [
    "Yield Stress, [MPa]",
    "Ultimate Tensile Stress, [MPa]",
    "Tensile elongation [%]",
    "Reduction area [%]",
]

IMAGE_FEATURE_DIM = 1280   # EfficientNet-B0's pooled output size, fixed by the architecture
COMPOSITION_FEATURE_DIM = 32
FUSION_INPUT_DIM = IMAGE_FEATURE_DIM + COMPOSITION_FEATURE_DIM + 2  # +2 presence flags

MODALITY_CHOICES = ["both", "image_only", "composition_only"]

BATCH_SIZE = 16
LEARNING_RATE = 0.0001

DEVICE = get_device()


# ============================================================================
# PATH / TARGET / COMPOSITION HELPERS (same patterns as Stage A — reused
# from the start here, not re-discovered later)
# ============================================================================

def normalize_path(p):
    """Backslash-vs-forward-slash fix, locked after the Colab cross-platform bug."""
    return str(p).replace("\\", "/")


def compute_target_stats(df):
    stats = {}
    for col in TARGET_COLUMNS:
        mean = float(df[col].mean())
        std = float(df[col].std(ddof=1))
        if std <= 0:
            raise ValueError(f"Target {col} has zero standard deviation.")
        stats[col] = (mean, std)
    return stats


def standardize_targets(df, stats):
    y = df[TARGET_COLUMNS].copy()
    for col in TARGET_COLUMNS:
        mean, std = stats[col]
        y[col] = (y[col] - mean) / std
    return y.values.astype(np.float32)


def destandardize_targets(y_tensor, stats):
    y = y_tensor.clone()
    for i, col in enumerate(TARGET_COLUMNS):
        mean, std = stats[col]
        y[:, i] = y[:, i] * std + mean
    return y


def get_composition_columns(df):
    return [c for c in df.columns if c.endswith("_raw")]


def fit_composition_stats(train_df, composition_columns):
    """Fit mean/std from the TRAINING split only — never validation/test."""
    means = train_df[composition_columns].mean().values.astype(np.float64)
    stds = train_df[composition_columns].std(ddof=1).values.astype(np.float64)
    stds_safe = np.where(stds <= 0, 1.0, stds)
    return means, stds_safe


def standardize_composition(df, composition_columns, means, stds):
    X = df[composition_columns].values.astype(np.float64)
    return ((X - means) / stds).astype(np.float32)


def augment_image(array):
    """Locked augmentation strategy — training data only, same as Stage A/image_only.py."""
    k = random.choice([0, 1, 2, 3])
    if k > 0:
        array = np.rot90(array, k=k, axes=(0, 1)).copy()
    if random.random() < 0.5:
        array = np.flip(array, axis=1).copy()
    if random.random() < 0.5:
        array = np.flip(array, axis=0).copy()

    brightness_factor = 1.0 + random.uniform(-0.10, 0.10)
    array = array * brightness_factor

    contrast_factor = 1.0 + random.uniform(-0.10, 0.10)
    mean = array.mean()
    array = (array - mean) * contrast_factor + mean

    return np.clip(array, 0.0, 1.0).astype(np.float32)


# ============================================================================
# DATASET
# ============================================================================

class MultimodalDataset(Dataset):
    def __init__(self, df, target_stats, composition_columns, composition_means, composition_stds,
                 augment=False, modality_dropout=False):
        self.image_paths = [normalize_path(p) for p in df["image_path"].values]
        self.composition = standardize_composition(df, composition_columns, composition_means, composition_stds)
        self.targets = standardize_targets(df, target_stats)
        self.augment = augment
        self.modality_dropout = modality_dropout

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        image_array = np.load(self.image_paths[idx]).astype(np.float32)
        if self.augment:
            image_array = augment_image(image_array)
        image_tensor = torch.from_numpy(image_array).permute(2, 0, 1).contiguous()

        composition_tensor = torch.from_numpy(self.composition[idx]).clone()

        image_present = 1.0
        composition_present = 1.0

        if self.modality_dropout:
            choice = random.choice(MODALITY_CHOICES)
            if choice == "image_only":
                composition_tensor = torch.zeros_like(composition_tensor)
                composition_present = 0.0
            elif choice == "composition_only":
                image_tensor = torch.zeros_like(image_tensor)
                image_present = 0.0
            # "both" — leave everything as-is.

        target = torch.from_numpy(self.targets[idx])

        return (image_tensor, composition_tensor,
                torch.tensor(image_present, dtype=torch.float32),
                torch.tensor(composition_present, dtype=torch.float32),
                target)


# ============================================================================
# MODEL
# ============================================================================

def build_efficientnet_backbone():
    """
    Locked Stage A winner + freeze strategy, with its classifier replaced
    by Identity so forward() returns the raw 1280-dim pooled feature
    vector instead of a finished 4-value prediction — exactly what the
    fusion layer needs as input.
    """
    if not EFFICIENTNET_AVAILABLE:
        raise ImportError(
            "EfficientNet-B0 is not available in this torchvision installation. "
            "Run: pip install --upgrade torchvision"
        )

    base = efficientnet_b0(weights=tv_models.EfficientNet_B0_Weights.DEFAULT)

    n_blocks = len(base.features)
    freeze_up_to = n_blocks // 2
    for i, block in enumerate(base.features):
        if i < freeze_up_to:
            for param in block.parameters():
                param.requires_grad = False

    base.classifier = nn.Identity()
    return base


class CompositionBranch(nn.Module):
    """
    Same first two layers as composition_only.py's CompositionOnlyModel
    (21->64->32), minus its final 32->4 layer — this branch produces
    FEATURES for fusion, not a standalone prediction.
    """

    def __init__(self, input_dim=21, hidden1=64, hidden2=32, dropout=0.3):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden1),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden1, hidden2),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.network(x)


class MultimodalModel(nn.Module):
    def __init__(self, output_dim=4, fusion_hidden=128, dropout=0.3):
        super().__init__()
        self.image_branch = build_efficientnet_backbone()
        self.composition_branch = CompositionBranch()
        self.fusion = nn.Sequential(
            nn.Linear(FUSION_INPUT_DIM, fusion_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_hidden, output_dim),
        )

    def forward(self, image, composition, image_present, composition_present):
        # Both branches always run, even on a zeroed (missing-modality)
        # input — cheap, and correctly batched when different samples in
        # the same batch have different modality treatments. The
        # presence flags, not skipped computation, are what tell the
        # fusion layer whether to trust each branch's output.
        image_features = self.image_branch(image)
        composition_features = self.composition_branch(composition)

        presence = torch.stack([image_present, composition_present], dim=1)
        combined = torch.cat([image_features, composition_features, presence], dim=1)

        return self.fusion(combined)


# ============================================================================
# TRAINING
# ============================================================================

def train(model, train_loader, val_loader, loss_function, optimizer, target_stats,
          epochs=100, patience=15, checkpoint_path="checkpoints/multimodal_best.pt"):
    best_val_loss = float("inf")
    epochs_without_improvement = 0

    Path(checkpoint_path).parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0

        for image, composition, image_present, composition_present, target in train_loader:
            image, composition = image.to(DEVICE), composition.to(DEVICE)
            image_present, composition_present = image_present.to(DEVICE), composition_present.to(DEVICE)
            target = target.to(DEVICE)

            optimizer.zero_grad()
            output = model(image, composition, image_present, composition_present)
            loss = loss_function(output, target)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        train_avg_loss = running_loss / len(train_loader)

        # Validation — ALWAYS both modalities present (image_present=1,
        # composition_present=1 for every sample), per the locked rule
        # that the official ablation score must reflect true multimodal
        # performance, not a degraded mode. val_loader's dataset was
        # built with modality_dropout=False, so this is already
        # guaranteed — nothing extra needed here.
        model.eval()
        val_running_loss = 0.0
        all_preds_real = []
        all_targets_real = []

        with torch.no_grad():
            for image, composition, image_present, composition_present, target in val_loader:
                image, composition = image.to(DEVICE), composition.to(DEVICE)
                image_present, composition_present = image_present.to(DEVICE), composition_present.to(DEVICE)
                target = target.to(DEVICE)

                output = model(image, composition, image_present, composition_present)
                loss = loss_function(output, target)
                val_running_loss += loss.item()

                all_preds_real.append(destandardize_targets(output.cpu(), target_stats))
                all_targets_real.append(destandardize_targets(target.cpu(), target_stats))

        val_avg_loss = val_running_loss / len(val_loader)

        if val_avg_loss < best_val_loss:
            best_val_loss = val_avg_loss
            epochs_without_improvement = 0
            torch.save(model.state_dict(), checkpoint_path)
        else:
            epochs_without_improvement += 1

        if (epoch + 1) % 5 == 0 or epoch == 0:
            preds_real = torch.cat(all_preds_real)
            targets_real = torch.cat(all_targets_real)
            mae_per_target = (preds_real - targets_real).abs().mean(dim=0)

            print(f"Epoch {epoch + 1}/{epochs} | Train loss: {train_avg_loss:.4f} | "
                  f"Val loss: {val_avg_loss:.4f} | Best val loss so far: {best_val_loss:.4f}")
            for i, col in enumerate(TARGET_COLUMNS):
                print(f"    {col}: MAE = {mae_per_target[i]:.2f}")

        if epochs_without_improvement >= patience:
            print(f"\nEarly stopping triggered at epoch {epoch + 1} "
                  f"(no val improvement for {patience} epochs).")
            print(f"Best val loss: {best_val_loss:.4f} — best model saved to {checkpoint_path}")
            break
    else:
        print(f"\nCompleted all {epochs} epochs without early stopping.")
        print(f"Best val loss: {best_val_loss:.4f} — best model saved to {checkpoint_path}")


if __name__ == "__main__":
    # python -m src.models.multimodal_model
    logger = get_logger("multimodal_model")
    logger.info(f"Using device: {DEVICE}")

    train_df, val_df = quick_split()

    target_stats = compute_target_stats(train_df)

    composition_columns = get_composition_columns(train_df)
    composition_means, composition_stds = fit_composition_stats(train_df, composition_columns)

    train_dataset = MultimodalDataset(
        train_df, target_stats, composition_columns, composition_means, composition_stds,
        augment=True, modality_dropout=True,
    )
    val_dataset = MultimodalDataset(
        val_df, target_stats, composition_columns, composition_means, composition_stds,
        augment=False, modality_dropout=False,  # both modalities always present for val — see train()'s comment
    )

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

    model = MultimodalModel().to(DEVICE)
    loss_function = nn.MSELoss()
    optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=LEARNING_RATE)

    training_cfg = load_config("training")["training"]
    epochs = training_cfg["epochs"]
    patience = training_cfg["early_stopping"]["patience"]

    train(model, train_loader, val_loader, loss_function, optimizer, target_stats,
          epochs=epochs, patience=patience)
