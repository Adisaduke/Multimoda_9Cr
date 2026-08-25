"""
Image-Only Model — Module 10: Ablation Engine (baseline).

Scientific question this model answers (per the locked architecture):
    "How well can SEM microstructure images alone predict the four
    mechanical properties?" (Experiment 4, supports the ablation study
    and H1)

This is the DEDICATED ablation-baseline file — the counterpart to
composition_only.py. It does not re-run the Stage A comparison (that
already happened in image_architecture_comparison.py); it packages the
already-decided Stage A winner (EfficientNet-B0, CV NMAE 0.7058 —
a real, meaningful gap over ResNet18/CNN-from-scratch, not a tie) into
one clean, reusable model + training function, ready to be plugged into
Phase 8's real LOOCV later.

Architecture (locked, same as Stage A): EfficientNet-B0, pretrained,
first half of feature blocks frozen, second half + replaced classifier
head fine-tuned — same freeze-ratio logic as the ResNet18 split,
addressing overfitting risk on a small (29-alloy) dataset.

Augmentation (locked, training data only): 90/180/270-degree rotation,
horizontal+vertical flip, mild (+/-10%) brightness/contrast jitter —
same strategy used throughout Stage A.

GPU support: uses src.utils.device.get_device() — trains on GPU
automatically if available (e.g. on Google Colab), CPU otherwise.

Image path handling: normalizes backslash-vs-forward-slash in
image_path before every load, per the standing fix locked after the
Colab cross-platform bug — baked in here by default, not re-discovered.

NOTE: this file's own training run is a baseline sanity-check, same
spirit as composition_only.py's first training pass — it is NOT yet
the paper's final ablation number. That only comes from Phase 8's
LOOCV.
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

BATCH_SIZE = 16
LEARNING_RATE = 0.0001

DEVICE = get_device()


# ============================================================================
# TARGET STANDARDIZATION (same pattern as composition_only.py)
# ============================================================================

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


# ============================================================================
# AUGMENTATION (locked strategy, same as Stage A — training data only)
# ============================================================================

def augment_image(array):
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


def normalize_path(p):
    """Backslash-vs-forward-slash fix, locked after the Colab cross-platform bug."""
    return str(p).replace("\\", "/")


# ============================================================================
# DATASET
# ============================================================================

class ImageOnlyDataset(Dataset):
    def __init__(self, df, target_stats, augment=False):
        self.image_paths = [normalize_path(p) for p in df["image_path"].values]
        self.targets = standardize_targets(df, target_stats)
        self.augment = augment

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        array = np.load(self.image_paths[idx]).astype(np.float32)

        if self.augment:
            array = augment_image(array)

        tensor = torch.from_numpy(array).permute(2, 0, 1).contiguous()
        target = torch.from_numpy(self.targets[idx])
        return tensor, target


# ============================================================================
# MODEL
# ============================================================================

class EfficientNetImageOnlyModel(nn.Module):
    """
    Locked Stage A winner, packaged as the dedicated image-only ablation
    baseline. Freezes the first half of EfficientNet-B0's feature blocks,
    fine-tunes the second half plus a replaced regression head.
    """

    def __init__(self, output_dim=4):
        super().__init__()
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

        in_features = base.classifier[1].in_features
        base.classifier[1] = nn.Linear(in_features, output_dim)

        self.network = base

    def forward(self, x):
        return self.network(x)


# ============================================================================
# TRAINING (mirrors composition_only.py: early stopping + best checkpoint)
# ============================================================================

def train(model, train_loader, val_loader, loss_function, optimizer, target_stats,
          epochs=100, patience=15, checkpoint_path="checkpoints/image_only_best.pt"):
    best_val_loss = float("inf")
    epochs_without_improvement = 0

    Path(checkpoint_path).parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0

        for x, y in train_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad()
            output = model(x)
            loss = loss_function(output, y)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        train_avg_loss = running_loss / len(train_loader)

        model.eval()
        val_running_loss = 0.0
        all_preds_real = []
        all_targets_real = []

        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(DEVICE), y.to(DEVICE)
                output = model(x)
                loss = loss_function(output, y)
                val_running_loss += loss.item()

                all_preds_real.append(destandardize_targets(output.cpu(), target_stats))
                all_targets_real.append(destandardize_targets(y.cpu(), target_stats))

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
    # python -m src.ablation.image_only
    logger = get_logger("image_only")
    logger.info(f"Using device: {DEVICE}")

    train_df, val_df = quick_split()

    target_stats = compute_target_stats(train_df)

    train_dataset = ImageOnlyDataset(train_df, target_stats, augment=True)
    val_dataset = ImageOnlyDataset(val_df, target_stats, augment=False)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

    model = EfficientNetImageOnlyModel().to(DEVICE)
    loss_function = nn.MSELoss()
    optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=LEARNING_RATE)

    training_cfg = load_config("training")["training"]
    epochs = training_cfg["epochs"]
    patience = training_cfg["early_stopping"]["patience"]

    train(model, train_loader, val_loader, loss_function, optimizer, target_stats,
          epochs=epochs, patience=patience)
