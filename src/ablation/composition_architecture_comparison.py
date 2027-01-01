"""
Stage A — Composition Architecture Comparison.

Compares four candidate architectures for the composition branch, using
the same quick 80/20 alloy-grouped split as the rest of Phase 6:
    - Linear Regression
    - Random Forest
    - XGBoost
    - MLP (already built and trained in composition_only.py)

This does NOT replace composition_only.py — it imports and reuses it.

IMPORTANT: the winner of this comparison becomes the official
composition-only ablation baseline reported in the paper (Stage B /
Experiment 7 / H1). The MLP is not automatically the winner just
because it was built first — if a classical model wins here, THAT
model's results are what get reported as the ablation baseline, even
though only the MLP can ever go inside the fused multimodal model
(Stage B) since gradients must flow through both branches together.

Selection criterion (documented, not offhand): lowest average MAE
across all 4 target properties, on the validation split.
"""

import json
from pathlib import Path

import numpy as np
import torch

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor

from src.validation.split_manager import quick_split
from src.ablation.composition_only import (
    CompositionOnlyModel, compute_target_stats, to_tensors,
    destandardize_targets, TARGET_COLUMNS,
)


def get_xy(df):
    composition_cols = [c for c in df.columns if c.endswith("_scaled")]
    X = df[composition_cols].values
    y = df[TARGET_COLUMNS].values
    return X, y


def evaluate(preds, targets):
    """Per-target MAE, RMSE, R2 — matches the metrics locked in configs/evaluation.yaml."""
    mae = mean_absolute_error(targets, preds, multioutput="raw_values")
    rmse = np.sqrt(mean_squared_error(targets, preds, multioutput="raw_values"))
    r2 = r2_score(targets, preds, multioutput="raw_values")

    results = {}
    for i, col in enumerate(TARGET_COLUMNS):
        results[col] = {"MAE": float(mae[i]), "RMSE": float(rmse[i]), "R2": float(r2[i])}
    return results


def evaluate_mlp(train_df, val_df, checkpoint_path="checkpoints/composition_only_best.pt"):
    """Loads the already-trained MLP checkpoint and evaluates it the same way as the others."""
    target_stats = compute_target_stats(train_df)
    X_val, y_val = to_tensors(val_df, target_stats)

    model = CompositionOnlyModel()
    model.load_state_dict(torch.load(checkpoint_path))
    model.eval()

    with torch.no_grad():
        preds_scaled = model(X_val)

    preds_real = destandardize_targets(preds_scaled, target_stats).numpy()
    targets_real = destandardize_targets(y_val, target_stats).numpy()

    return evaluate(preds_real, targets_real)


def run_comparison():
    train_df, val_df = quick_split()

    X_train, y_train = get_xy(train_df)
    X_val, y_val = get_xy(val_df)

    results = {}

    print("Training Linear Regression...")
    lin = LinearRegression()
    lin.fit(X_train, y_train)
    results["Linear Regression"] = evaluate(lin.predict(X_val), y_val)

    print("Training Random Forest...")
    rf = RandomForestRegressor(n_estimators=200, random_state=42)
    rf.fit(X_train, y_train)
    results["Random Forest"] = evaluate(rf.predict(X_val), y_val)

    print("Training XGBoost...")
    # XGBRegressor itself only predicts one target at a time, so it's
    # wrapped in MultiOutputRegressor to handle all 4 targets at once,
    # matching how the other models are evaluated.
    xgb = MultiOutputRegressor(XGBRegressor(n_estimators=200, random_state=42))
    xgb.fit(X_train, y_train)
    results["XGBoost"] = evaluate(xgb.predict(X_val), y_val)

    print("Evaluating existing MLP checkpoint...")
    results["MLP"] = evaluate_mlp(train_df, val_df)

    # --- Print comparison table ---
    print(f"\n{'Model':<18}", end="")
    for col in TARGET_COLUMNS:
        print(f"{col + ' MAE':<28}", end="")
    print()

    avg_mae_per_model = {}
    for model_name, target_results in results.items():
        print(f"{model_name:<18}", end="")
        maes = [target_results[col]["MAE"] for col in TARGET_COLUMNS]
        for mae in maes:
            print(f"{mae:<28.2f}", end="")
        avg_mae_per_model[model_name] = float(np.mean(maes))
        print()

    print("\nAverage MAE across all 4 targets (lower is better):")
    for model_name, avg_mae in sorted(avg_mae_per_model.items(), key=lambda x: x[1]):
        print(f"  {model_name}: {avg_mae:.2f}")

    winner = min(avg_mae_per_model, key=avg_mae_per_model.get)
    print(f"\nWINNER (Stage A composition branch): {winner}")
    if winner != "MLP":
        print("NOTE: this winner replaces MLP as the composition-only ablation baseline "
              "for the paper's Experiment 7/H1 results. MLP still remains the ONLY option "
              "for the composition branch inside the fused multimodal model (Stage B).")

    out_dir = Path("outputs/tables")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "stage_a_composition_comparison.json"
    with open(out_path, "w") as f:
        json.dump({"results": results, "winner": winner, "avg_mae_per_model": avg_mae_per_model}, f, indent=2)
    print(f"\nFull results saved to {out_path}")

    return results, winner


if __name__ == "__main__":
    # python -m src.ablation.composition_architecture_comparison
    run_comparison()
