"""
Final Image Model — trained on ALL 246 rows, no alloy held out.
Needs Colab (GPU). Same reasoning as train_final_composition.py.

Run: python -m src.evaluation.train_final_image
"""

import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.ablation.image_only import (
    ImageOnlyDataset, EfficientNetImageOnlyModel, compute_target_stats, TARGET_COLUMNS,
)
from src.utils.device import get_device
from src.validation.split_manager import quick_split

DEVICE = get_device()


def find_best_epoch(train_df, val_df, target_stats, max_epochs=100, patience=15):
    train_dataset = ImageOnlyDataset(train_df, target_stats, augment=True)
    val_dataset = ImageOnlyDataset(val_df, target_stats, augment=False)
    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False)

    model = EfficientNetImageOnlyModel().to(DEVICE)
    optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-4)
    loss_fn = nn.MSELoss()

    best_val_loss = float("inf")
    best_epoch = 1
    epochs_without_improvement = 0

    for epoch in range(1, max_epochs + 1):
        model.train()
        for x, y in train_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            optimizer.step()

        model.eval()
        val_losses = []
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(DEVICE), y.to(DEVICE)
                val_losses.append(loss_fn(model(x), y).item())
        val_loss = sum(val_losses) / len(val_losses)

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
    manifest = pd.read_csv("data/metadata/dataset_manifest.csv")
    manifest = manifest.dropna(subset=TARGET_COLUMNS).reset_index(drop=True)

    target_stats = compute_target_stats(manifest)
    dataset = ImageOnlyDataset(manifest, target_stats, augment=True)
    loader = DataLoader(dataset, batch_size=16, shuffle=True)

    model = EfficientNetImageOnlyModel().to(DEVICE)
    optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-4)
    loss_fn = nn.MSELoss()

    model.train()
    for epoch in range(epochs):
        for x, y in loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            optimizer.step()

    torch.save(model.state_dict(), "checkpoints/image_final.pt")
    print(f"Trained {epochs} epochs on all {len(manifest)} rows.")
    print("Saved to checkpoints/image_final.pt")


if __name__ == "__main__":
    train_df, val_df = quick_split()
    target_stats = compute_target_stats(train_df)

    print("Finding stopping point via a quick validation split...")
    best_epoch = find_best_epoch(train_df, val_df, target_stats)
    print(f"Best epoch found: {best_epoch}")

    print(f"\nTraining final model on ALL data for {best_epoch} epochs...")
    train_final(best_epoch)