"""
Composition-Only Model — Module 10: Ablation Engine (baseline).

Scientific question this model answers (per the locked architecture):
    "How well can composition alone predict the four mechanical
    properties?" (Experiment 3, supports the ablation study and H1)

Simple MLP: 21 standardized composition values in, 4 property
predictions out. This is one of the three required ablation baselines
(composition-only, image-only, multimodal) — kept as a separately
trained, independent model, per the locked ablation design.

Both inputs AND targets are standardized (mean 0, std 1) before
training — see the earlier fix notes in docs/dataset_notes.md for why.

Early stopping + best-checkpoint saving (added after the first real
training run showed classic overfitting: train loss kept dropping past
epoch ~90 while val loss started climbing back up — the model was
starting to memorize the training rows instead of learning generalizable
patterns). Settings are read from configs/training.yaml, not hardcoded,
per the locked coding rules.
"""

import torch
import torch.nn as nn
import pandas as pd
from pathlib import Path

from torch.utils.data import TensorDataset, DataLoader

from src.validation.split_manager import quick_split
from src.utils.config import load_config


TARGET_COLUMNS = [
    "Yield Stress, [MPa]",
    "Ultimate Tensile Stress, [MPa]",
    "Tensile elongation [%]",
    "Reduction area [%]",
]


class CompositionOnlyModel(nn.Module):
    def __init__(self, input_dim=21, hidden1=64, hidden2=32, output_dim=4, dropout=0.3):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden1),
            nn.ReLU(),
            nn.Dropout(dropout),

            nn.Linear(hidden1, hidden2),
            nn.ReLU(),
            nn.Dropout(dropout),

            nn.Linear(hidden2, output_dim),
        )

    def forward(self, x):
        return self.network(x)


def compute_target_stats(df):
    """
    Compute mean and std for each target column, from this DataFrame
    only. Call this ONCE on the training set — never on validation.
    """
    stats = {}
    for col in TARGET_COLUMNS:
        stats[col] = (df[col].mean(), df[col].std())
    return stats


def to_tensors(df, target_stats):
    """
    Convert a DataFrame into (X, y) tensors. Composition columns are
    already standardized (Phase 4). Targets are standardized here using
    the provided target_stats — always the stats computed from the
    TRAINING set, even when this function is called on validation data.
    """
    composition_cols = [c for c in df.columns if c.endswith("_scaled")]
    X = torch.tensor(df[composition_cols].values, dtype=torch.float32)

    y_scaled = df[TARGET_COLUMNS].copy()
    for col in TARGET_COLUMNS:
        mean, std = target_stats[col]
        y_scaled[col] = (y_scaled[col] - mean) / std
    y = torch.tensor(y_scaled.values, dtype=torch.float32)

    return X, y


def destandardize_targets(y_scaled_tensor, target_stats):
    """
    Convert standardized predictions back into real units (MPa, %) —
    needed any time you want to report or interpret actual numbers,
    not just training-space loss values.
    """
    y = y_scaled_tensor.clone()
    for i, col in enumerate(TARGET_COLUMNS):
        mean, std = target_stats[col]
        y[:, i] = y[:, i] * std + mean
    return y


def train(model, train_loader, val_loader, loss_function, optimizer, target_stats,
          epochs=150, patience=20, checkpoint_path="checkpoints/composition_only_best.pt"):
    """
    Trains for up to `epochs` epochs, but stops early if validation loss
    hasn't improved for `patience` epochs in a row. Always saves the
    BEST-performing version of the model (by val loss) to checkpoint_path
    — not just whatever the last epoch happens to produce, since the
    last epoch is often not the best one once overfitting sets in.
    """
    best_val_loss = float("inf")
    epochs_without_improvement = 0

    Path(checkpoint_path).parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(epochs):

        model.train()
        running_loss = 0.0

        for x, y in train_loader:
            optimizer.zero_grad()
            output = model(x)

            loss = loss_function(output, y)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        train_avg_loss = running_loss / len(train_loader)

        # Validation check — no optimizer steps, just measuring.
        model.eval()
        val_running_loss = 0.0
        all_preds_real = []
        all_targets_real = []

        with torch.no_grad():
            for x, y in val_loader:
                output = model(x)
                loss = loss_function(output, y)
                val_running_loss += loss.item()

                all_preds_real.append(destandardize_targets(output, target_stats))
                all_targets_real.append(destandardize_targets(y, target_stats))

        val_avg_loss = val_running_loss / len(val_loader)

        # --- Early stopping + best-checkpoint logic ---
        if val_avg_loss < best_val_loss:
            best_val_loss = val_avg_loss
            epochs_without_improvement = 0
            torch.save(model.state_dict(), checkpoint_path)
        else:
            epochs_without_improvement += 1

        if (epoch + 1) % 10 == 0 or epoch == 0:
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
    # Manual check + training run: python -m src.ablation.composition_only

    train_df, val_df = quick_split()

    target_stats = compute_target_stats(train_df)  # fit on TRAIN only

    X_train, y_train = to_tensors(train_df, target_stats)
    X_val, y_val = to_tensors(val_df, target_stats)  # reuse train's stats

    train_dataset = TensorDataset(X_train, y_train)
    val_dataset = TensorDataset(X_val, y_val)

    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)

    model = CompositionOnlyModel()
    loss_function = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0001)

    training_cfg = load_config("training")["training"]
    epochs = training_cfg["epochs"]
    patience = training_cfg["early_stopping"]["patience"]

    train(model, train_loader, val_loader, loss_function, optimizer, target_stats,
          epochs=epochs, patience=patience)
