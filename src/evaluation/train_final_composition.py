"""
Final Composition Model — trained on ALL 246 rows, no alloy held out.

LOOCV's 87 checkpoints each deliberately exclude one alloy — none of
them is a deployable/explainable "final" model. This script produces
that final model: use a small validation split only to decide when to
stop (early stopping), then retrain on the FULL dataset for that same
number of epochs. This is standard practice once LOOCV has already
given you an honest performance estimate — you no longer need to hold
anything out, you just want the best-fit model for interpretation.

Run: python -m src.evaluation.train_final_composition
"""

import torch
import torch.nn as nn

from src.ablation.composition_only import (
    CompositionOnlyModel, compute_target_stats, to_tensors, TARGET_COLUMNS,
)
from src.validation.split_manager import quick_split
from torch.utils.data import TensorDataset, DataLoader
import pandas as pd


def find_best_epoch(train_df, val_df, target_stats, max_epochs=200, patience=20):
    X_train, y_train = to_tensors(train_df, target_stats)
    X_val, y_val = to_tensors(val_df, target_stats)

    train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=32, shuffle=True)
    val_loader = DataLoader(TensorDataset(X_val, y_val), batch_size=32, shuffle=False)

    model = CompositionOnlyModel()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    loss_fn = nn.MSELoss()

    best_val_loss = float("inf")
    best_epoch = 1
    epochs_without_improvement = 0

    for epoch in range(1, max_epochs + 1):
        model.train()
        for x, y in train_loader:
            optimizer.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            optimizer.step()

        model.eval()
        val_losses = []
        with torch.no_grad():
            for x, y in val_loader:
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
    X_all, y_all = to_tensors(manifest, target_stats)
    loader = DataLoader(TensorDataset(X_all, y_all), batch_size=32, shuffle=True)

    model = CompositionOnlyModel()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    loss_fn = nn.MSELoss()

    model.train()
    for epoch in range(epochs):
        for x, y in loader:
            optimizer.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            optimizer.step()

    torch.save(model.state_dict(), "checkpoints/composition_final.pt")
    print(f"Trained {epochs} epochs on all {len(manifest)} rows.")
    print("Saved to checkpoints/composition_final.pt")


if __name__ == "__main__":
    train_df, val_df = quick_split()
    target_stats = compute_target_stats(train_df)

    print("Finding stopping point via a quick validation split...")
    best_epoch = find_best_epoch(train_df, val_df, target_stats)
    print(f"Best epoch found: {best_epoch}")

    print(f"\nTraining final model on ALL data for {best_epoch} epochs...")
    train_final(best_epoch)