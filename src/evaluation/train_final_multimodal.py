"""
Final Multimodal Model
Train on all 246 rows after LOOCV evaluation.

Run:
python -m src.evaluation.train_final_multimodal
"""

import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.models.multimodal_model import (
    MultimodalDataset,
    MultimodalModel,
    compute_target_stats,
    get_composition_columns,
    fit_composition_stats,
    TARGET_COLUMNS,
)

from src.utils.device import get_device
from src.validation.split_manager import quick_split

DEVICE = get_device()


def find_best_epoch(
    train_df,
    val_df,
    target_stats,
    composition_columns,
    composition_means,
    composition_stds,
    max_epochs=200,
    patience=20,
):
    train_dataset = MultimodalDataset(
        train_df,
        target_stats,
        composition_columns,
        composition_means,
        composition_stds,
        augment=True,
        modality_dropout=True,
    )

    val_dataset = MultimodalDataset(
        val_df,
        target_stats,
        composition_columns,
        composition_means,
        composition_stds,
        augment=False,
        modality_dropout=False,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=16,
        shuffle=True,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=16,
        shuffle=False,
    )

    model = MultimodalModel().to(DEVICE)

    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=1e-4,
    )

    loss_fn = nn.MSELoss()

    best_val_loss = float("inf")
    best_epoch = 1
    epochs_without_improvement = 0

    for epoch in range(1, max_epochs + 1):

        model.train()

        for (
            image,
            composition,
            image_present,
            composition_present,
            target,
        ) in train_loader:

            image = image.to(DEVICE)
            composition = composition.to(DEVICE)
            image_present = image_present.to(DEVICE)
            composition_present = composition_present.to(DEVICE)
            target = target.to(DEVICE)

            optimizer.zero_grad()

            output = model(
                image,
                composition,
                image_present,
                composition_present,
            )

            loss = loss_fn(output, target)

            loss.backward()
            optimizer.step()

        # Validation
        model.eval()

        val_losses = []

        with torch.no_grad():

            for (
                image,
                composition,
                image_present,
                composition_present,
                target,
            ) in val_loader:

                image = image.to(DEVICE)
                composition = composition.to(DEVICE)
                image_present = image_present.to(DEVICE)
                composition_present = composition_present.to(DEVICE)
                target = target.to(DEVICE)

                output = model(
                    image,
                    composition,
                    image_present,
                    composition_present,
                )

                loss = loss_fn(output, target)

                val_losses.append(loss.item())

        val_loss = sum(val_losses) / len(val_losses)

        print(
            f"Epoch {epoch:03d} | "
            f"Val loss: {val_loss:.4f}"
        )

        if val_loss < best_val_loss:

            best_val_loss = val_loss
            best_epoch = epoch
            epochs_without_improvement = 0

        else:

            epochs_without_improvement += 1

        if epochs_without_improvement >= patience:
            break

    return best_epoch


def train_final(epochs):

    manifest = pd.read_csv(
        "data/metadata/dataset_manifest.csv"
    )

    manifest = manifest.dropna(
        subset=TARGET_COLUMNS
    ).reset_index(drop=True)

    print(f"Rows available: {len(manifest)}")

    # Full-dataset target statistics
    target_stats = compute_target_stats(manifest)

    composition_columns = get_composition_columns(manifest)

    # Full-dataset composition statistics
    composition_means = (
        manifest[composition_columns]
        .mean()
        .values
        .astype("float64")
    )

    composition_stds = (
        manifest[composition_columns]
        .std(ddof=1)
        .values
        .astype("float64")
    )

    composition_stds = torch.tensor(
        composition_stds
    ).numpy()

    composition_stds[
        composition_stds <= 0
    ] = 1.0

    dataset = MultimodalDataset(
        manifest,
        target_stats,
        composition_columns,
        composition_means,
        composition_stds,
        augment=True,
        modality_dropout=True,
    )

    loader = DataLoader(
        dataset,
        batch_size=16,
        shuffle=True,
    )

    model = MultimodalModel().to(DEVICE)

    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=1e-4,
    )

    loss_fn = nn.MSELoss()

    print()
    print("=" * 70)
    print("FINAL MULTIMODAL TRAINING")
    print("=" * 70)
    print(f"Device: {DEVICE}")
    print(f"Rows: {len(manifest)}")
    print(f"Epochs: {epochs}")
    print()

    for epoch in range(epochs):

        model.train()

        running_loss = 0.0

        for (
            image,
            composition,
            image_present,
            composition_present,
            target,
        ) in loader:

            image = image.to(DEVICE)
            composition = composition.to(DEVICE)
            image_present = image_present.to(DEVICE)
            composition_present = composition_present.to(DEVICE)
            target = target.to(DEVICE)

            optimizer.zero_grad()

            output = model(
                image,
                composition,
                image_present,
                composition_present,
            )

            loss = loss_fn(output, target)

            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        avg_loss = running_loss / len(loader)

        print(
            f"Epoch {epoch + 1:03d}/{epochs} | "
            f"Train loss: {avg_loss:.4f}"
        )

    torch.save(
        model.state_dict(),
        "checkpoints/multimodal_final.pt",
    )

    print()
    print("=" * 70)
    print("FINAL MODEL SAVED")
    print("=" * 70)
    print(
        "checkpoints/multimodal_final.pt"
    )


if __name__ == "__main__":

    print("Finding stopping epoch using quick validation split...")

    train_df, val_df = quick_split()

    target_stats = compute_target_stats(train_df)

    composition_columns = get_composition_columns(train_df)

    composition_means, composition_stds = fit_composition_stats(
        train_df,
        composition_columns,
    )

    best_epoch = find_best_epoch(
        train_df,
        val_df,
        target_stats,
        composition_columns,
        composition_means,
        composition_stds,
    )

    print()
    print(f"Best epoch: {best_epoch}")

    print()
    print(
        f"Training final model on ALL 246 rows "
        f"for {best_epoch} epochs..."
    )

    train_final(best_epoch)