"""
STAGE A v3.1 — RIGOROUS COMPOSITION ARCHITECTURE COMPARISON
(patched to close the composition-scaling leakage flagged by this
script's own audit_scaled_features() function)

Scientific question
-------------------
How well can composition alone predict the four mechanical properties,
and which architecture should be selected for the composition branch?

Models
------
1. Linear Regression
2. Random Forest
3. XGBoost
4. MLP

Experimental design
-------------------
OUTER TEST SET
    - Fixed alloy-grouped holdout
    - 20% of unique alloys
    - Never used for model selection

DEVELOPMENT SET
    - Remaining alloys
    - Used for grouped cross-validation and hyperparameter selection

CROSS-VALIDATION
    - 5 grouped folds at alloy level
    - SAME folds for every nonlinear model
    - No alloy appears in both train and validation within a fold

COMPOSITION STANDARDIZATION (PATCHED)
    - Uses "*_raw" (unscaled) composition columns, not "*_scaled"
    - Mean/std computed from the TRAINING portion of each split ONLY
      (each CV fold's train side, or the full development set for the
      final models) — never from validation/test data, and never from
      the global 250-row scaling computed back in Phase 4.
    - This mirrors the pattern already used correctly for TARGET
      standardization in this same script.

TARGET STANDARDIZATION
    - Computed from training portion of each CV fold only
    - Never computed using the corresponding validation fold
    - Final model statistics computed from ALL development rows only
    - Test set never used to calculate target statistics

MLP
    - Maximum epochs increased substantially
    - Early stopping retained
    - Best checkpoint selected within each CV fold
    - Median selected epoch used for final development training

FINAL MODEL SELECTION
    - Primary criterion: mean CV normalized MAE
    - Test set is evaluated only AFTER architecture selection

IMPORTANT INTERPRETATION
-------------------------
The CV score is a model-selection/development statistic.
The final untouched test score is the primary generalization result.

The test set must not be used to choose:
    - architecture
    - hyperparameters
    - number of epochs
    - random seed
    - feature set
    - normalization method

Outputs
-------
outputs/tables/stage_a_v3_1/
    stage_a_v3_1_summary.csv
    stage_a_v3_1_cv_results.csv
    stage_a_v3_1_cv_per_target.csv
    stage_a_v3_1_test_results.csv
    stage_a_v3_1_test_per_alloy.csv
    stage_a_v3_1_fold_assignments.csv
    stage_a_v3_1_selected_parameters.json
    stage_a_v3_1_complete_results.json

Run
---
python -m src.ablation.composition_architecture_comparison_v3_1
"""

import copy
import json
import random
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from sklearn.base import clone
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import GroupKFold
from sklearn.multioutput import MultiOutputRegressor

from xgboost import XGBRegressor


# ============================================================================
# CONFIGURATION
# ============================================================================

SEED = 42

MANIFEST_PATH = Path("data/metadata/dataset_manifest.csv")

OUTPUT_DIR = Path("outputs/tables/stage_a_v3_1")

N_CV_FOLDS = 5

TEST_ALLOY_FRACTION = 0.20

# MLP
MLP_INPUT_DIM = 21
MLP_HIDDEN1 = 64
MLP_HIDDEN2 = 32
MLP_OUTPUT_DIM = 4
MLP_DROPOUT = 0.30

MLP_LEARNING_RATE = 0.0001
MLP_BATCH_SIZE = 32
MLP_MAX_EPOCHS = 500
MLP_PATIENCE = 40

# RF
RF_GRID = [
    {"n_estimators": 300, "max_depth": None, "min_samples_leaf": 1, "max_features": 1.0},
    {"n_estimators": 300, "max_depth": None, "min_samples_leaf": 2, "max_features": 1.0},
    {"n_estimators": 300, "max_depth": None, "min_samples_leaf": 5, "max_features": 1.0},
    {"n_estimators": 300, "max_depth": 10, "min_samples_leaf": 2, "max_features": 1.0},
]

# XGBoost
XGB_GRID = [
    {"n_estimators": 300, "max_depth": 2, "learning_rate": 0.05, "subsample": 0.8, "colsample_bytree": 1.0},
    {"n_estimators": 300, "max_depth": 3, "learning_rate": 0.05, "subsample": 0.8, "colsample_bytree": 1.0},
    {"n_estimators": 300, "max_depth": 5, "learning_rate": 0.05, "subsample": 0.8, "colsample_bytree": 1.0},
    {"n_estimators": 500, "max_depth": 3, "learning_rate": 0.03, "subsample": 0.8, "colsample_bytree": 1.0},
    {"n_estimators": 300, "max_depth": 3, "learning_rate": 0.1, "subsample": 1.0, "colsample_bytree": 1.0},
]

TARGET_COLUMNS = [
    "Yield Stress, [MPa]",
    "Ultimate Tensile Stress, [MPa]",
    "Tensile elongation [%]",
    "Reduction area [%]",
]


# ============================================================================
# REPRODUCIBILITY
# ============================================================================

def set_global_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ============================================================================
# DATA LOADING
# ============================================================================

def load_dataset():
    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(f"Dataset manifest not found: {MANIFEST_PATH}")

    df = pd.read_csv(MANIFEST_PATH)

    required_columns = ["Alloy"] + TARGET_COLUMNS

    # PATCHED: use "_raw" (unscaled) composition columns, not "_scaled".
    # Standardization now happens per-split, fit on training data only —
    # see fit_composition_stats() / standardize_X() below.
    composition_columns = [c for c in df.columns if c.endswith("_raw")]

    required_columns.extend(composition_columns)

    missing = [c for c in required_columns if c not in df.columns]
    if missing:
        raise ValueError("Missing required columns:\n" + "\n".join(missing))

    if len(composition_columns) != MLP_INPUT_DIM:
        raise ValueError(
            f"Expected {MLP_INPUT_DIM} composition features, "
            f"found {len(composition_columns)}."
        )

    return df, composition_columns


# ============================================================================
# OUTER TEST SPLIT
# ============================================================================

def make_outer_split(df):
    unique_alloys = sorted(df["Alloy"].unique())
    rng = random.Random(SEED)
    n_test = round(len(unique_alloys) * TEST_ALLOY_FRACTION)
    test_alloys = sorted(rng.sample(unique_alloys, n_test))
    test_alloys_set = set(test_alloys)

    development_df = df[~df["Alloy"].isin(test_alloys_set)].copy()
    test_df = df[df["Alloy"].isin(test_alloys_set)].copy()

    development_df.reset_index(drop=True, inplace=True)
    test_df.reset_index(drop=True, inplace=True)

    overlap = set(development_df["Alloy"]) & set(test_df["Alloy"])
    if overlap:
        raise RuntimeError(f"OUTER SPLIT LEAKAGE: {overlap}")

    return development_df, test_df, test_alloys


# ============================================================================
# DATA QUALITY AUDIT
# ============================================================================

def run_data_quality_audit(df, composition_columns):
    print("\n" + "=" * 70)
    print("DATA QUALITY AUDIT")
    print("=" * 70)
    print(f"Rows:              {len(df)}")
    print(f"Unique alloys:     {df['Alloy'].nunique()}")
    print(f"Composition cols:  {len(composition_columns)}")
    print(f"Target cols:       {len(TARGET_COLUMNS)}")

    duplicate_rows = df.duplicated().sum()
    missing_composition = int(df[composition_columns].isna().sum().sum())
    missing_targets = int(df[TARGET_COLUMNS].isna().sum().sum())

    print(f"Exact duplicate rows:      {duplicate_rows}")
    print(f"Missing composition vals:  {missing_composition}")
    print(f"Missing target vals:       {missing_targets}")

    if duplicate_rows > 0:
        warnings.warn("Exact duplicate rows detected.")
    if missing_composition > 0:
        raise ValueError("Missing composition values detected.")
    if missing_targets > 0:
        raise ValueError("Missing target values detected.")

    print("\nRows per alloy:")
    print(df.groupby("Alloy").size().describe())


# ============================================================================
# COMPOSITION FEATURE AUDIT
# ============================================================================

def audit_scaled_features(df, composition_columns):
    """
    PATCHED: now auditing the "_raw" columns actually used for training.
    Since these are raw (unscaled) values, min/max/mean/std will NOT
    look like standardized data (mean~0, std~1) — that's expected now.
    Standardization happens per-split inside the CV/final training
    functions, not globally here.
    """
    print("\n" + "=" * 70)
    print("COMPOSITION FEATURE AUDIT (raw, unscaled)")
    print("=" * 70)

    for col in composition_columns:
        values = df[col].values
        print(
            f"{col:<18} min={values.min():8.5f} max={values.max():8.5f} "
            f"mean={values.mean():8.5f} std={values.std(ddof=1):8.5f}"
        )

    print("\nSCALING PROVENANCE (RESOLVED):")
    print(
        "These are raw composition values. Standardization is fit "
        "per-split (per CV fold's training portion, or per the full "
        "development set for final models) inside this script, never "
        "from a global pre-split scaling. See fit_composition_stats()."
    )


# ============================================================================
# TARGET STANDARDIZATION
# ============================================================================

def compute_target_stats(df):
    stats = {}
    for col in TARGET_COLUMNS:
        mean = float(df[col].mean())
        std = float(df[col].std(ddof=1))
        if std <= 0:
            raise ValueError(f"Target {col} has zero standard deviation.")
        stats[col] = {"mean": mean, "std": std}
    return stats


def standardize_targets(df, stats):
    y = df[TARGET_COLUMNS].copy()
    for col in TARGET_COLUMNS:
        mean = stats[col]["mean"]
        std = stats[col]["std"]
        y[col] = (y[col] - mean) / std
    return y.values.astype(np.float32)


def destandardize_predictions(predictions, stats):
    predictions = np.asarray(predictions, dtype=np.float64).copy()
    for i, col in enumerate(TARGET_COLUMNS):
        mean = stats[col]["mean"]
        std = stats[col]["std"]
        predictions[:, i] = predictions[:, i] * std + mean
    return predictions


# ============================================================================
# COMPOSITION STANDARDIZATION (NEW — closes the scaling-leakage gap)
# ============================================================================

def fit_composition_stats(train_df, composition_columns):
    """
    Fit mean/std for composition features using ONLY the supplied
    training dataframe — mirrors compute_target_stats(), applied to
    composition. Call once per split (per CV fold's training portion,
    or once on the full development set for final training) — never on
    validation/test data.
    """
    means = train_df[composition_columns].mean().values.astype(np.float64)
    stds = train_df[composition_columns].std(ddof=1).values.astype(np.float64)
    stds_safe = np.where(stds <= 0, 1.0, stds)
    return means, stds_safe


def standardize_X(X, means, stds):
    """
    Apply previously-fit composition mean/std to a feature array. Use
    the SAME means/stds (from the training split) on both that split's
    training data and its validation/test data.
    """
    return ((X.astype(np.float64) - means) / stds).astype(np.float32)


# ============================================================================
# FEATURES
# ============================================================================

def get_X(df, composition_columns):
    return df[composition_columns].values.astype(np.float32)


def get_y_real(df):
    return df[TARGET_COLUMNS].values.astype(np.float64)


# ============================================================================
# METRICS
# ============================================================================

def calculate_metrics(predictions, targets, target_stats=None):
    predictions = np.asarray(predictions, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.float64)

    mae = mean_absolute_error(targets, predictions, multioutput="raw_values")
    rmse = np.sqrt(mean_squared_error(targets, predictions, multioutput="raw_values"))
    r2 = r2_score(targets, predictions, multioutput="raw_values")

    if target_stats is None:
        raise ValueError("target_stats required for normalized MAE.")

    normalized_mae = []
    for i, col in enumerate(TARGET_COLUMNS):
        target_std = target_stats[col]["std"]
        normalized_mae.append(mae[i] / target_std)
    normalized_mae = np.asarray(normalized_mae)

    result = {}
    for i, col in enumerate(TARGET_COLUMNS):
        result[col] = {
            "MAE": float(mae[i]),
            "RMSE": float(rmse[i]),
            "R2": float(r2[i]),
            "NMAE": float(normalized_mae[i]),
        }

    result["Average"] = {
        "MAE": float(np.mean(mae)),
        "RMSE": float(np.mean(rmse)),
        "R2": float(np.mean(r2)),
        "NMAE": float(np.mean(normalized_mae)),
    }

    return result


# ============================================================================
# FIXED GROUPED CV FOLDS
# ============================================================================

def create_cv_folds(development_df):
    groups = development_df["Alloy"].values
    gkf = GroupKFold(n_splits=N_CV_FOLDS)
    folds = []

    for fold_id, (train_idx, val_idx) in enumerate(gkf.split(development_df, groups=groups), start=1):
        train_alloys = sorted(development_df.iloc[train_idx]["Alloy"].unique())
        val_alloys = sorted(development_df.iloc[val_idx]["Alloy"].unique())
        overlap = set(train_alloys) & set(val_alloys)
        if overlap:
            raise RuntimeError(f"CV fold {fold_id} leakage: {overlap}")

        folds.append({
            "fold": fold_id,
            "train_idx": train_idx,
            "val_idx": val_idx,
            "train_alloys": train_alloys,
            "val_alloys": val_alloys,
        })

    return folds


# ============================================================================
# SAVE FOLD ASSIGNMENTS
# ============================================================================

def save_fold_assignments(development_df, folds, test_df):
    records = []
    for alloy in sorted(development_df["Alloy"].unique()):
        assigned_fold = None
        for fold in folds:
            if alloy in fold["val_alloys"]:
                assigned_fold = fold["fold"]
                break
        records.append({"Alloy": alloy, "dataset_role": "development", "cv_validation_fold": assigned_fold})

    for alloy in sorted(test_df["Alloy"].unique()):
        records.append({"Alloy": alloy, "dataset_role": "outer_test", "cv_validation_fold": ""})

    pd.DataFrame(records).to_csv(OUTPUT_DIR / "stage_a_v3_1_fold_assignments.csv", index=False)


# ============================================================================
# MLP
# ============================================================================

class CompositionMLP(nn.Module):
    def __init__(self, input_dim=MLP_INPUT_DIM, hidden1=MLP_HIDDEN1, hidden2=MLP_HIDDEN2,
                 output_dim=MLP_OUTPUT_DIM, dropout=MLP_DROPOUT):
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


def train_mlp(X_train, y_train, X_val, y_val, seed, max_epochs=MLP_MAX_EPOCHS, patience=MLP_PATIENCE):
    set_global_seed(seed)
    model = CompositionMLP()
    optimizer = torch.optim.Adam(model.parameters(), lr=MLP_LEARNING_RATE)
    loss_function = nn.MSELoss()

    train_dataset = torch.utils.data.TensorDataset(
        torch.tensor(X_train, dtype=torch.float32), torch.tensor(y_train, dtype=torch.float32)
    )
    val_dataset = torch.utils.data.TensorDataset(
        torch.tensor(X_val, dtype=torch.float32), torch.tensor(y_val, dtype=torch.float32)
    )
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=MLP_BATCH_SIZE, shuffle=True)
    val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=MLP_BATCH_SIZE, shuffle=False)

    best_val_loss = float("inf")
    best_state = None
    best_epoch = 1
    epochs_without_improvement = 0

    for epoch in range(1, max_epochs + 1):
        model.train()
        for x_batch, y_batch in train_loader:
            optimizer.zero_grad()
            prediction = model(x_batch)
            loss = loss_function(prediction, y_batch)
            loss.backward()
            optimizer.step()

        model.eval()
        validation_losses = []
        with torch.no_grad():
            for x_batch, y_batch in val_loader:
                prediction = model(x_batch)
                loss = loss_function(prediction, y_batch)
                validation_losses.append(loss.item())

        val_loss = float(np.mean(validation_losses))

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= patience:
            break

    if best_state is None:
        raise RuntimeError("MLP training did not produce a checkpoint.")

    model.load_state_dict(best_state)
    model.eval()

    with torch.no_grad():
        predictions_scaled = model(torch.tensor(X_val, dtype=torch.float32)).numpy()

    return model, predictions_scaled, best_epoch, best_val_loss


# ============================================================================
# MLP CROSS-VALIDATION
# ============================================================================

def evaluate_mlp_cv(development_df, composition_columns, folds):
    print("\n" + "=" * 70)
    print("MLP CROSS-VALIDATION")
    print("=" * 70)

    fold_results = []
    best_epochs = []

    for fold in folds:
        fold_id = fold["fold"]
        train_df = development_df.iloc[fold["train_idx"]].copy()
        val_df = development_df.iloc[fold["val_idx"]].copy()

        print(f"\nMLP Fold {fold_id}/{N_CV_FOLDS}")
        print(f"Train alloys: {len(fold['train_alloys'])}")
        print(f"Val alloys:   {len(fold['val_alloys'])}")

        target_stats = compute_target_stats(train_df)

        X_train = get_X(train_df, composition_columns)
        X_val = get_X(val_df, composition_columns)

        # PATCHED: fit composition scaling on this fold's TRAINING
        # portion only, apply the same stats to both sides.
        comp_means, comp_stds = fit_composition_stats(train_df, composition_columns)
        X_train = standardize_X(X_train, comp_means, comp_stds)
        X_val = standardize_X(X_val, comp_means, comp_stds)

        y_train_scaled = standardize_targets(train_df, target_stats)
        y_val_scaled = standardize_targets(val_df, target_stats)

        model, predictions_scaled, best_epoch, best_val_loss = train_mlp(
            X_train, y_train_scaled, X_val, y_val_scaled, seed=SEED + fold_id
        )

        predictions_real = destandardize_predictions(predictions_scaled, target_stats)
        targets_real = get_y_real(val_df)
        metrics = calculate_metrics(predictions_real, targets_real, target_stats)

        best_epochs.append(best_epoch)

        fold_results.append({
            "model": "MLP",
            "fold": fold_id,
            "best_epoch": best_epoch,
            "best_validation_loss": best_val_loss,
            "train_alloys": len(fold["train_alloys"]),
            "val_alloys": len(fold["val_alloys"]),
            "MAE": metrics["Average"]["MAE"],
            "RMSE": metrics["Average"]["RMSE"],
            "R2": metrics["Average"]["R2"],
            "NMAE": metrics["Average"]["NMAE"],
        })

        print(f"Best epoch: {best_epoch}")
        print(f"Fold normalized MAE: {metrics['Average']['NMAE']:.4f}")

    result_df = pd.DataFrame(fold_results)

    print("\nMLP CV summary:")
    print(f"Average NMAE: {result_df['NMAE'].mean():.4f} +/- {result_df['NMAE'].std(ddof=1):.4f}")
    print(f"Average MAE: {result_df['MAE'].mean():.4f} +/- {result_df['MAE'].std(ddof=1):.4f}")
    print(f"Average RMSE: {result_df['RMSE'].mean():.4f} +/- {result_df['RMSE'].std(ddof=1):.4f}")
    print(f"Average R2: {result_df['R2'].mean():.4f} +/- {result_df['R2'].std(ddof=1):.4f}")
    print(f"Best epochs: {best_epochs}")

    if any(epoch >= MLP_MAX_EPOCHS for epoch in best_epochs):
        warnings.warn("At least one MLP fold selected the maximum epoch. Consider increasing MLP_MAX_EPOCHS again.")

    median_epoch = int(round(np.median(best_epochs)))
    print(f"Median selected MLP epoch: {median_epoch}")

    return result_df, best_epochs, median_epoch


# ============================================================================
# TREE MODEL FACTORIES
# ============================================================================

def create_rf(params, seed):
    return RandomForestRegressor(
        n_estimators=params["n_estimators"],
        max_depth=params["max_depth"],
        min_samples_leaf=params["min_samples_leaf"],
        max_features=params["max_features"],
        random_state=seed,
        n_jobs=-1,
    )


def create_xgb(params, seed):
    return XGBRegressor(
        n_estimators=params["n_estimators"],
        max_depth=params["max_depth"],
        learning_rate=params["learning_rate"],
        subsample=params["subsample"],
        colsample_bytree=params["colsample_bytree"],
        objective="reg:squarederror",
        random_state=seed,
        n_jobs=-1,
        verbosity=0,
    )


# ============================================================================
# TREE CV
# ============================================================================

def evaluate_tree_configuration(model_name, params, development_df, composition_columns, folds):
    fold_scores = []
    per_target_records = []

    for fold in folds:
        train_df = development_df.iloc[fold["train_idx"]].copy()
        val_df = development_df.iloc[fold["val_idx"]].copy()

        target_stats = compute_target_stats(train_df)

        X_train = get_X(train_df, composition_columns)
        X_val = get_X(val_df, composition_columns)

        # PATCHED: fit composition scaling on this fold's TRAINING
        # portion only, apply the same stats to both sides.
        comp_means, comp_stds = fit_composition_stats(train_df, composition_columns)
        X_train = standardize_X(X_train, comp_means, comp_stds)
        X_val = standardize_X(X_val, comp_means, comp_stds)

        y_train_scaled = standardize_targets(train_df, target_stats)
        y_val_real = get_y_real(val_df)

        if model_name == "Random Forest":
            model = create_rf(params, seed=SEED + fold["fold"])
        elif model_name == "XGBoost":
            model = MultiOutputRegressor(create_xgb(params, seed=SEED + fold["fold"]))
        else:
            raise ValueError(f"Unknown model: {model_name}")

        model.fit(X_train, y_train_scaled)
        predictions_scaled = model.predict(X_val)
        predictions_real = destandardize_predictions(predictions_scaled, target_stats)
        metrics = calculate_metrics(predictions_real, y_val_real, target_stats)

        fold_scores.append({
            "fold": fold["fold"],
            "NMAE": metrics["Average"]["NMAE"],
            "MAE": metrics["Average"]["MAE"],
            "RMSE": metrics["Average"]["RMSE"],
            "R2": metrics["Average"]["R2"],
        })

        for target in TARGET_COLUMNS:
            per_target_records.append({
                "fold": fold["fold"],
                "target": target,
                "MAE": metrics[target]["MAE"],
                "RMSE": metrics[target]["RMSE"],
                "R2": metrics[target]["R2"],
                "NMAE": metrics[target]["NMAE"],
            })

    fold_df = pd.DataFrame(fold_scores)

    return (
        float(fold_df["NMAE"].mean()),
        float(fold_df["NMAE"].std(ddof=1)),
        fold_df,
        pd.DataFrame(per_target_records),
    )


def tune_tree_model(model_name, grid, development_df, composition_columns, folds):
    print("\n" + "=" * 70)
    print(f"TUNING {model_name.upper()}")
    print("=" * 70)

    configurations = []

    for index, params in enumerate(grid, start=1):
        print(f"\n{model_name} configuration {index}/{len(grid)}")
        print(params)

        mean_nmae, std_nmae, fold_df, per_target_df = evaluate_tree_configuration(
            model_name, params, development_df, composition_columns, folds
        )

        print(f"CV normalized MAE: {mean_nmae:.4f} +/- {std_nmae:.4f}")

        configurations.append({
            "configuration": index,
            "parameters": params,
            "mean_NMAE": mean_nmae,
            "std_NMAE": std_nmae,
            "fold_results": fold_df,
            "per_target_results": per_target_df,
        })

    best = min(configurations, key=lambda x: x["mean_NMAE"])

    print(f"\nBEST {model_name.upper()} PARAMETERS:")
    print(best["parameters"])
    print(f"CV normalized MAE: {best['mean_NMAE']:.4f} +/- {best['std_NMAE']:.4f}")

    return best, configurations


# ============================================================================
# CV PER-TARGET RESULTS
# ============================================================================

def generate_mlp_per_target_cv(development_df, composition_columns, folds):
    records = []

    for fold in folds:
        train_df = development_df.iloc[fold["train_idx"]].copy()
        val_df = development_df.iloc[fold["val_idx"]].copy()

        target_stats = compute_target_stats(train_df)

        X_train = get_X(train_df, composition_columns)
        X_val = get_X(val_df, composition_columns)

        # PATCHED: same per-fold composition standardization as
        # evaluate_mlp_cv — this function retrains MLP independently,
        # so it needs the fix applied here too.
        comp_means, comp_stds = fit_composition_stats(train_df, composition_columns)
        X_train = standardize_X(X_train, comp_means, comp_stds)
        X_val = standardize_X(X_val, comp_means, comp_stds)

        y_train_scaled = standardize_targets(train_df, target_stats)
        y_val_scaled = standardize_targets(val_df, target_stats)

        _, predictions_scaled, _, _ = train_mlp(
            X_train, y_train_scaled, X_val, y_val_scaled, seed=SEED + fold["fold"]
        )

        predictions_real = destandardize_predictions(predictions_scaled, target_stats)
        targets_real = get_y_real(val_df)
        metrics = calculate_metrics(predictions_real, targets_real, target_stats)

        for target in TARGET_COLUMNS:
            records.append({
                "model": "MLP",
                "fold": fold["fold"],
                "target": target,
                "MAE": metrics[target]["MAE"],
                "RMSE": metrics[target]["RMSE"],
                "R2": metrics[target]["R2"],
                "NMAE": metrics[target]["NMAE"],
            })

    return pd.DataFrame(records)


# ============================================================================
# FINAL MODEL TRAINING
# ============================================================================

def train_final_mlp(development_df, test_df, composition_columns, selected_epochs):
    print("\n" + "=" * 70)
    print("FINAL MLP TRAINING")
    print("=" * 70)
    print(f"Training rows: {len(development_df)}")
    print(f"Training alloys: {development_df['Alloy'].nunique()}")
    print(f"Selected epochs: {selected_epochs}")

    target_stats = compute_target_stats(development_df)

    X_train = get_X(development_df, composition_columns)

    # PATCHED: fit composition scaling on development data only, apply
    # the same stats to the outer test set.
    comp_means, comp_stds = fit_composition_stats(development_df, composition_columns)
    X_train = standardize_X(X_train, comp_means, comp_stds)

    y_train_scaled = standardize_targets(development_df, target_stats)

    X_test = get_X(test_df, composition_columns)
    X_test = standardize_X(X_test, comp_means, comp_stds)

    model = CompositionMLP()
    set_global_seed(SEED)
    optimizer = torch.optim.Adam(model.parameters(), lr=MLP_LEARNING_RATE)
    loss_function = nn.MSELoss()

    dataset = torch.utils.data.TensorDataset(
        torch.tensor(X_train, dtype=torch.float32), torch.tensor(y_train_scaled, dtype=torch.float32)
    )
    loader = torch.utils.data.DataLoader(dataset, batch_size=MLP_BATCH_SIZE, shuffle=True)

    model.train()
    for epoch in range(1, selected_epochs + 1):
        for x_batch, y_batch in loader:
            optimizer.zero_grad()
            prediction = model(x_batch)
            loss = loss_function(prediction, y_batch)
            loss.backward()
            optimizer.step()

    model.eval()
    with torch.no_grad():
        predictions_scaled = model(torch.tensor(X_test, dtype=torch.float32)).numpy()

    predictions_real = destandardize_predictions(predictions_scaled, target_stats)
    targets_real = get_y_real(test_df)
    metrics = calculate_metrics(predictions_real, targets_real, target_stats)

    return metrics, predictions_real, target_stats


# ============================================================================
# FINAL TREE TRAINING
# ============================================================================

def train_final_tree(model_name, params, development_df, test_df, composition_columns):
    target_stats = compute_target_stats(development_df)

    X_train = get_X(development_df, composition_columns)
    X_test = get_X(test_df, composition_columns)

    # PATCHED: fit composition scaling on development data only, apply
    # the same stats to the outer test set.
    comp_means, comp_stds = fit_composition_stats(development_df, composition_columns)
    X_train = standardize_X(X_train, comp_means, comp_stds)
    X_test = standardize_X(X_test, comp_means, comp_stds)

    y_train_scaled = standardize_targets(development_df, target_stats)

    if model_name == "Random Forest":
        model = create_rf(params, seed=SEED)
    elif model_name == "XGBoost":
        model = MultiOutputRegressor(create_xgb(params, seed=SEED))
    else:
        raise ValueError(model_name)

    model.fit(X_train, y_train_scaled)
    predictions_scaled = model.predict(X_test)
    predictions_real = destandardize_predictions(predictions_scaled, target_stats)
    targets_real = get_y_real(test_df)
    metrics = calculate_metrics(predictions_real, targets_real, target_stats)

    return metrics, predictions_real, target_stats


# ============================================================================
# TEST PER-TARGET / PER-ALLOY
# ============================================================================

def save_test_per_target(model_name, metrics):
    records = []
    for target in TARGET_COLUMNS:
        records.append({
            "model": model_name, "target": target,
            "MAE": metrics[target]["MAE"], "RMSE": metrics[target]["RMSE"],
            "R2": metrics[target]["R2"], "NMAE": metrics[target]["NMAE"],
        })
    records.append({
        "model": model_name, "target": "Average",
        "MAE": metrics["Average"]["MAE"], "RMSE": metrics["Average"]["RMSE"],
        "R2": metrics["Average"]["R2"], "NMAE": metrics["Average"]["NMAE"],
    })
    return records


def save_test_per_alloy(model_name, test_df, predictions):
    records = []
    for alloy in sorted(test_df["Alloy"].unique()):
        mask = (test_df["Alloy"].values == alloy)
        alloy_targets = get_y_real(test_df.loc[mask])
        alloy_predictions = predictions[mask]

        row = {"model": model_name, "Alloy": alloy, "n_rows": int(mask.sum())}
        for i, target in enumerate(TARGET_COLUMNS):
            row[f"{target}__MAE"] = float(np.mean(np.abs(alloy_predictions[:, i] - alloy_targets[:, i])))
        records.append(row)

    return records


# ============================================================================
# SUMMARY HELPERS
# ============================================================================

def summarize_cv(model_name, cv_df):
    return {
        "Model": model_name,
        "CV_NMAE_mean": float(cv_df["NMAE"].mean()),
        "CV_NMAE_std": float(cv_df["NMAE"].std(ddof=1)),
        "CV_MAE_mean": float(cv_df["MAE"].mean()),
        "CV_MAE_std": float(cv_df["MAE"].std(ddof=1)),
        "CV_RMSE_mean": float(cv_df["RMSE"].mean()),
        "CV_RMSE_std": float(cv_df["RMSE"].std(ddof=1)),
        "CV_R2_mean": float(cv_df["R2"].mean()),
        "CV_R2_std": float(cv_df["R2"].std(ddof=1)),
    }


# ============================================================================
# MAIN
# ============================================================================

def run_stage_a_v3_1():
    set_global_seed(SEED)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 78)
    print("STAGE A v3.1 — RIGOROUS COMPOSITION ARCHITECTURE COMPARISON (leakage-patched)")
    print("=" * 78)

    df, composition_columns = load_dataset()
    run_data_quality_audit(df, composition_columns)
    audit_scaled_features(df, composition_columns)

    development_df, test_df, test_alloys = make_outer_split(df)

    print("\n" + "=" * 70)
    print("OUTER SPLIT")
    print("=" * 70)
    print(f"Development rows:   {len(development_df)}")
    print(f"Development alloys: {development_df['Alloy'].nunique()}")
    print(f"Test rows:          {len(test_df)}")
    print(f"Test alloys:        {test_df['Alloy'].nunique()}")
    print(f"Test alloys:        {test_alloys}")

    outer_overlap = set(development_df["Alloy"]) & set(test_df["Alloy"])
    print(f"Development/test alloy overlap: {outer_overlap}")
    if outer_overlap:
        raise RuntimeError("OUTER TEST LEAKAGE DETECTED.")

    folds = create_cv_folds(development_df)
    save_fold_assignments(development_df, folds, test_df)

    mlp_cv_df, mlp_best_epochs, median_mlp_epoch = evaluate_mlp_cv(development_df, composition_columns, folds)
    mlp_per_target_cv_df = generate_mlp_per_target_cv(development_df, composition_columns, folds)

    best_rf, all_rf_configs = tune_tree_model("Random Forest", RF_GRID, development_df, composition_columns, folds)
    rf_cv_df = best_rf["fold_results"]
    rf_per_target_cv_df = best_rf["per_target_results"]

    best_xgb, all_xgb_configs = tune_tree_model("XGBoost", XGB_GRID, development_df, composition_columns, folds)
    xgb_cv_df = best_xgb["fold_results"]
    xgb_per_target_cv_df = best_xgb["per_target_results"]

    print("\n" + "=" * 70)
    print("LINEAR REGRESSION CROSS-VALIDATION")
    print("=" * 70)

    linear_records = []
    linear_target_records = []

    for fold in folds:
        train_df = development_df.iloc[fold["train_idx"]].copy()
        val_df = development_df.iloc[fold["val_idx"]].copy()

        target_stats = compute_target_stats(train_df)

        X_train = get_X(train_df, composition_columns)
        X_val = get_X(val_df, composition_columns)

        # PATCHED: same per-fold composition standardization.
        comp_means, comp_stds = fit_composition_stats(train_df, composition_columns)
        X_train = standardize_X(X_train, comp_means, comp_stds)
        X_val = standardize_X(X_val, comp_means, comp_stds)

        y_train_scaled = standardize_targets(train_df, target_stats)
        y_val_real = get_y_real(val_df)

        model = LinearRegression()
        model.fit(X_train, y_train_scaled)
        predictions_scaled = model.predict(X_val)
        predictions_real = destandardize_predictions(predictions_scaled, target_stats)
        metrics = calculate_metrics(predictions_real, y_val_real, target_stats)

        linear_records.append({
            "model": "Linear Regression", "fold": fold["fold"],
            "MAE": metrics["Average"]["MAE"], "RMSE": metrics["Average"]["RMSE"],
            "R2": metrics["Average"]["R2"], "NMAE": metrics["Average"]["NMAE"],
        })

        for target in TARGET_COLUMNS:
            linear_target_records.append({
                "model": "Linear Regression", "fold": fold["fold"], "target": target,
                "MAE": metrics[target]["MAE"], "RMSE": metrics[target]["RMSE"],
                "R2": metrics[target]["R2"], "NMAE": metrics[target]["NMAE"],
            })

    linear_cv_df = pd.DataFrame(linear_records)
    linear_per_target_cv_df = pd.DataFrame(linear_target_records)

    cv_summary = [
        summarize_cv("Linear Regression", linear_cv_df),
        summarize_cv("Random Forest", rf_cv_df),
        summarize_cv("XGBoost", xgb_cv_df),
        summarize_cv("MLP", mlp_cv_df),
    ]
    cv_summary_df = pd.DataFrame(cv_summary).sort_values("CV_NMAE_mean").reset_index(drop=True)
    cv_winner = cv_summary_df.iloc[0]["Model"]

    print("\n" + "=" * 78)
    print("CROSS-VALIDATION COMPARISON")
    print("=" * 78)
    print(cv_summary_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"\nCV WINNER: {cv_winner}")

    final_test_metrics = {}
    final_predictions = {}

    mlp_test_metrics, mlp_predictions, mlp_final_target_stats = train_final_mlp(
        development_df, test_df, composition_columns, median_mlp_epoch
    )
    final_test_metrics["MLP"] = mlp_test_metrics
    final_predictions["MLP"] = mlp_predictions

    rf_test_metrics, rf_predictions, rf_final_target_stats = train_final_tree(
        "Random Forest", best_rf["parameters"], development_df, test_df, composition_columns
    )
    final_test_metrics["Random Forest"] = rf_test_metrics
    final_predictions["Random Forest"] = rf_predictions

    xgb_test_metrics, xgb_predictions, xgb_final_target_stats = train_final_tree(
        "XGBoost", best_xgb["parameters"], development_df, test_df, composition_columns
    )
    final_test_metrics["XGBoost"] = xgb_test_metrics
    final_predictions["XGBoost"] = xgb_predictions

    linear_target_stats = compute_target_stats(development_df)
    linear_comp_means, linear_comp_stds = fit_composition_stats(development_df, composition_columns)

    linear_model = LinearRegression()
    linear_X_train = standardize_X(get_X(development_df, composition_columns), linear_comp_means, linear_comp_stds)
    linear_model.fit(linear_X_train, standardize_targets(development_df, linear_target_stats))

    linear_X_test = standardize_X(get_X(test_df, composition_columns), linear_comp_means, linear_comp_stds)
    linear_predictions_scaled = linear_model.predict(linear_X_test)
    linear_predictions = destandardize_predictions(linear_predictions_scaled, linear_target_stats)
    linear_test_metrics = calculate_metrics(linear_predictions, get_y_real(test_df), linear_target_stats)

    final_test_metrics["Linear Regression"] = linear_test_metrics
    final_predictions["Linear Regression"] = linear_predictions

    test_summary_records = []
    test_target_records = []
    test_alloy_records = []

    for model_name in ["Linear Regression", "Random Forest", "XGBoost", "MLP"]:
        metrics = final_test_metrics[model_name]
        test_summary_records.append({
            "Model": model_name,
            "Test_Avg_MAE": metrics["Average"]["MAE"],
            "Test_Avg_RMSE": metrics["Average"]["RMSE"],
            "Test_Avg_R2": metrics["Average"]["R2"],
            "Test_Avg_NMAE": metrics["Average"]["NMAE"],
        })
        test_target_records.extend(save_test_per_target(model_name, metrics))
        test_alloy_records.extend(save_test_per_alloy(model_name, test_df, final_predictions[model_name]))

    test_summary_df = pd.DataFrame(test_summary_records)
    test_target_df = pd.DataFrame(test_target_records)
    test_alloy_df = pd.DataFrame(test_alloy_records)

    paper_summary = []
    for _, row in cv_summary_df.iterrows():
        model_name = row["Model"]
        test_row = test_summary_df[test_summary_df["Model"] == model_name].iloc[0]

        if model_name == "Random Forest":
            selected_parameter = json.dumps(best_rf["parameters"])
        elif model_name == "XGBoost":
            selected_parameter = json.dumps(best_xgb["parameters"])
        elif model_name == "MLP":
            selected_parameter = json.dumps({
                "hidden1": MLP_HIDDEN1, "hidden2": MLP_HIDDEN2, "dropout": MLP_DROPOUT,
                "learning_rate": MLP_LEARNING_RATE, "batch_size": MLP_BATCH_SIZE,
                "max_epochs": MLP_MAX_EPOCHS, "patience": MLP_PATIENCE,
                "selected_epochs": median_mlp_epoch,
            })
        else:
            selected_parameter = "{}"

        paper_summary.append({
            "Model": model_name,
            "CV_NMAE_mean": row["CV_NMAE_mean"], "CV_NMAE_std": row["CV_NMAE_std"],
            "CV_MAE_mean": row["CV_MAE_mean"], "CV_MAE_std": row["CV_MAE_std"],
            "CV_RMSE_mean": row["CV_RMSE_mean"], "CV_RMSE_std": row["CV_RMSE_std"],
            "CV_R2_mean": row["CV_R2_mean"], "CV_R2_std": row["CV_R2_std"],
            "Test_Avg_NMAE": test_row["Test_Avg_NMAE"], "Test_Avg_MAE": test_row["Test_Avg_MAE"],
            "Test_Avg_RMSE": test_row["Test_Avg_RMSE"], "Test_Avg_R2": test_row["Test_Avg_R2"],
            "Selected_Parameters": selected_parameter,
        })

    paper_summary_df = pd.DataFrame(paper_summary)

    paper_summary_df.to_csv(OUTPUT_DIR / "stage_a_v3_1_summary.csv", index=False)

    combined_cv_df = pd.concat([
        linear_cv_df, rf_cv_df.assign(model="Random Forest"),
        xgb_cv_df.assign(model="XGBoost"), mlp_cv_df,
    ], ignore_index=True)
    combined_cv_df.to_csv(OUTPUT_DIR / "stage_a_v3_1_cv_results.csv", index=False)

    combined_cv_target_df = pd.concat([
        linear_per_target_cv_df, rf_per_target_cv_df.assign(model="Random Forest"),
        xgb_per_target_cv_df.assign(model="XGBoost"), mlp_per_target_cv_df,
    ], ignore_index=True)
    combined_cv_target_df.to_csv(OUTPUT_DIR / "stage_a_v3_1_cv_per_target.csv", index=False)

    test_summary_df.to_csv(OUTPUT_DIR / "stage_a_v3_1_test_results.csv", index=False)
    test_alloy_df.to_csv(OUTPUT_DIR / "stage_a_v3_1_test_per_alloy.csv", index=False)

    selected_parameters = {
        "seed": SEED, "cv_folds": N_CV_FOLDS, "test_fraction": TEST_ALLOY_FRACTION,
        "test_alloys": test_alloys,
        "mlp": {
            "hidden1": MLP_HIDDEN1, "hidden2": MLP_HIDDEN2, "dropout": MLP_DROPOUT,
            "learning_rate": MLP_LEARNING_RATE, "batch_size": MLP_BATCH_SIZE,
            "max_epochs": MLP_MAX_EPOCHS, "patience": MLP_PATIENCE,
            "best_epochs_by_fold": mlp_best_epochs, "median_selected_epoch": median_mlp_epoch,
        },
        "random_forest": best_rf["parameters"],
        "xgboost": best_xgb["parameters"],
    }

    with open(OUTPUT_DIR / "stage_a_v3_1_selected_parameters.json", "w", encoding="utf-8") as f:
        json.dump(selected_parameters, f, indent=2)

    complete_results = {
        "experiment": {
            "name": "Stage A v3.1 (leakage-patched)",
            "description": "Rigorous grouped architecture comparison for composition-only prediction. "
                            "Composition features standardized per-split (never globally).",
            "seed": SEED,
            "n_total_rows": len(df),
            "n_total_alloys": int(df["Alloy"].nunique()),
            "n_development_rows": len(development_df),
            "n_development_alloys": int(development_df["Alloy"].nunique()),
            "n_test_rows": len(test_df),
            "n_test_alloys": int(test_df["Alloy"].nunique()),
            "test_alloys": test_alloys,
            "n_composition_features": len(composition_columns),
            "n_targets": len(TARGET_COLUMNS),
            "cv_folds": N_CV_FOLDS,
        },
        "selection": {
            "criterion": "lowest mean grouped-CV normalized MAE",
            "cv_winner": cv_winner,
            "selected_mlp_epochs": median_mlp_epoch,
            "test_used_for_selection": False,
        },
        "cv_summary": cv_summary_df.to_dict(orient="records"),
        "test_summary": test_summary_df.to_dict(orient="records"),
        "test_per_target": test_target_df.to_dict(orient="records"),
        "selected_parameters": selected_parameters,
        "scientific_checks": {
            "outer_alloy_overlap": sorted(outer_overlap),
            "test_used_for_model_selection": False,
            "same_cv_folds_for_models": True,
            "target_stats_fit_inside_each_cv_train_fold": True,
            "composition_stats_fit_inside_each_cv_train_fold": True,
            "final_target_stats_fit_on_development_only": True,
            "final_composition_stats_fit_on_development_only": True,
            "test_evaluated_after_selection": True,
            "mlp_max_epochs": MLP_MAX_EPOCHS,
            "mlp_early_stopping_patience": MLP_PATIENCE,
        },
        "warnings": [
            "Composition scaling leakage (flagged in earlier versions) is now resolved — see "
            "composition_stats_fit_inside_each_cv_train_fold and "
            "final_composition_stats_fit_on_development_only above.",
            "Only 29 total alloys are available; CV uncertainty should be reported and "
            "conclusions should remain cautious.",
            "MLP versus Random Forest should not be described as a decisive superiority if "
            "their CV uncertainty intervals overlap.",
        ],
    }

    with open(OUTPUT_DIR / "stage_a_v3_1_complete_results.json", "w", encoding="utf-8") as f:
        json.dump(complete_results, f, indent=2)

    print("\n")
    print("=" * 90)
    print("FINAL STAGE A v3.1 RESULTS (leakage-patched)")
    print("=" * 90)
    print("\nCV RESULTS")
    print("-" * 90)
    print(paper_summary_df[["Model", "CV_NMAE_mean", "CV_NMAE_std", "CV_MAE_mean", "CV_R2_mean"]]
          .to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\nUNTOUCHED OUTER TEST RESULTS")
    print("-" * 90)
    print(test_summary_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\n")
    print("=" * 90)
    print(f"ARCHITECTURE SELECTED BY GROUPED CV: {cv_winner}")
    print("=" * 90)
    print("\nIMPORTANT:")
    print("The outer test set was not used for architecture or hyperparameter selection.")
    print("The final test result is therefore an independent estimate of generalization to the six held-out alloys.")
    print("\nTest alloys:")
    for alloy in test_alloys:
        print(f"  - {alloy}")
    print("\nOutput files:")
    for path in sorted(OUTPUT_DIR.iterdir()):
        print(f"  {path}")
    print("\nStage A v3.1 complete.")

    return {"cv_summary": cv_summary_df, "test_summary": test_summary_df, "winner": cv_winner, "test_alloys": test_alloys}


if __name__ == "__main__":
    run_stage_a_v3_1()
