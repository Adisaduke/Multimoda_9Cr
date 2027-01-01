"""
STAGE A — IMAGE ARCHITECTURE COMPARISON

Scientific question
--------------------
How well can SEM microstructure images alone predict the four mechanical
properties, and which architecture should be selected for the image
branch?

Models
------
1. CNN trained from scratch
2. ResNet18 (pretrained, layer1+layer2 frozen, layer3+layer4+head fine-tuned)
3. EfficientNet-B0 (pretrained), IF available in this environment

Experimental design — mirrors composition_architecture_comparison_v3_1.py
--------------------------------------------------------------------------
OUTER TEST SET
    - SAME 6 alloys as composition Stage A (CPJ-1, CPJ-12, CPJ-16, CPJ-17,
      HR60-T1, HR67-T1) — reused deliberately, not re-sampled, so both
      Stage A comparisons are evaluated on the same held-out alloys.

CROSS-VALIDATION
    - 5 grouped folds at alloy level. No alloy in both train and val.

AUGMENTATION (locked, training data only, never val/test)
    - 90/180/270-degree rotations only (lossless).
    - Horizontal + vertical flip (p=0.5 each).
    - Mild brightness/contrast jitter (+/-10%, deliberately conservative
      to avoid washing out real compositional/phase banding contrast).
    - No random cropping/zooming.

TARGET STANDARDIZATION
    - Computed from the training portion of each CV fold only.

GPU / DEVICE SUPPORT (this run — Colab-oriented)
    - Uses src.utils.device.get_device() to automatically train on GPU
      if available, CPU otherwise. Designed to run on Google Colab: the
      only things this script needs are src/, data/metadata/dataset_
      manifest.csv, data/processed/, and configs/ — copy just those to
      Colab, run there, review results, then copy the trained checkpoint
      and any output tables back to the local project.

NO HYPERPARAMETER GRID SEARCH (explicit, reasoned design choice)
    - Unlike RF/XGBoost in composition Stage A, CNN training is too slow
      to grid-search across 5 CV folds. Each model uses one fixed,
      reasoned configuration instead.

FINAL MODEL SELECTION
    - Primary criterion: mean CV normalized MAE.

Outputs
-------
outputs/tables/stage_a_image/
    stage_a_image_summary.csv
    stage_a_image_cv_results.csv
    stage_a_image_test_results.csv
    stage_a_image_fold_assignments.csv
    stage_a_image_complete_results.json

checkpoints/
    stage_a_image_<model_name>_best.pt   (one per model type, from the
    final full-development-set training — these are the weights you'd
    carry back from Colab to local once satisfied with the results)

Run
---
python -m src.ablation.image_architecture_comparison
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
from torch.utils.data import Dataset, DataLoader

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold

import torchvision.models as tv_models

from src.utils.device import get_device

try:
    from torchvision.models import efficientnet_b0
    EFFICIENTNET_AVAILABLE = True
except ImportError:
    EFFICIENTNET_AVAILABLE = False


# ============================================================================
# CONFIGURATION
# ============================================================================

SEED = 42

MANIFEST_PATH = Path("data/metadata/dataset_manifest.csv")
OUTPUT_DIR = Path("outputs/tables/stage_a_image")
CHECKPOINT_DIR = Path("checkpoints")

N_CV_FOLDS = 5

# LOCKED: same 6 alloys as composition Stage A's outer test set.
TEST_ALLOYS = ["CPJ-1", "CPJ-12", "CPJ-16", "CPJ-17", "HR60-T1", "HR67-T1"]

TARGET_COLUMNS = [
    "Yield Stress, [MPa]",
    "Ultimate Tensile Stress, [MPa]",
    "Tensile elongation [%]",
    "Reduction area [%]",
]

BATCH_SIZE = 16
LEARNING_RATE = 0.0001
MAX_EPOCHS = 100
PATIENCE = 15

DEVICE = get_device()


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

    missing = [c for c in ["Alloy", "image_path"] + TARGET_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError("Missing required columns:\n" + "\n".join(missing))

    missing_targets = int(df[TARGET_COLUMNS].isna().sum().sum())
    if missing_targets > 0:
        raise ValueError(
            f"Missing target values detected ({missing_targets}) — "
            "dataset_builder.py should already exclude these rows. Rebuild the manifest."
        )

    missing_images = df[~df["image_path"].apply(lambda p: Path(p).exists())]
    if len(missing_images) > 0:
        raise FileNotFoundError(
            f"{len(missing_images)} row(s) reference an image_path that doesn't exist on disk. "
            f"Alloys affected: {sorted(missing_images['Alloy'].unique())}"
        )

    return df


def make_outer_split(df):
    test_alloys_set = set(TEST_ALLOYS)

    missing_from_data = test_alloys_set - set(df["Alloy"].unique())
    if missing_from_data:
        raise RuntimeError(
            f"Expected test alloys not found in the current manifest: {missing_from_data}. "
            "The manifest may have changed since composition Stage A ran — investigate."
        )

    development_df = df[~df["Alloy"].isin(test_alloys_set)].copy().reset_index(drop=True)
    test_df = df[df["Alloy"].isin(test_alloys_set)].copy().reset_index(drop=True)

    overlap = set(development_df["Alloy"]) & set(test_df["Alloy"])
    if overlap:
        raise RuntimeError(f"OUTER SPLIT LEAKAGE: {overlap}")

    return development_df, test_df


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
        y[col] = (y[col] - stats[col]["mean"]) / stats[col]["std"]
    return y.values.astype(np.float32)


def destandardize_predictions(predictions, stats):
    predictions = np.asarray(predictions, dtype=np.float64).copy()
    for i, col in enumerate(TARGET_COLUMNS):
        predictions[:, i] = predictions[:, i] * stats[col]["std"] + stats[col]["mean"]
    return predictions


# ============================================================================
# AUGMENTATION (locked strategy)
# ============================================================================

def augment_image(array):
    """array: (H, W, 3) float32, [0,1]. Training data only."""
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

class MicrostructureDataset(Dataset):
    def __init__(self, df, target_stats, augment=False):
        self.image_paths = df["image_path"].values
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
# MODELS
# ============================================================================

class CNNFromScratch(nn.Module):
    def __init__(self, output_dim=4, dropout=0.3):
        super().__init__()

        def conv_block(in_ch, out_ch):
            return nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(),
                nn.MaxPool2d(2),
            )

        self.features = nn.Sequential(
            conv_block(3, 16), conv_block(16, 32), conv_block(32, 64), conv_block(64, 128),
        )
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(128, output_dim))

    def forward(self, x):
        x = self.features(x)
        x = self.gap(x)
        x = torch.flatten(x, 1)
        return self.head(x)


def build_resnet18(output_dim=4):
    model = tv_models.resnet18(weights=tv_models.ResNet18_Weights.DEFAULT)
    for param in model.layer1.parameters():
        param.requires_grad = False
    for param in model.layer2.parameters():
        param.requires_grad = False
    model.fc = nn.Linear(model.fc.in_features, output_dim)
    return model


def build_efficientnet(output_dim=4):
    model = efficientnet_b0(weights=tv_models.EfficientNet_B0_Weights.DEFAULT)
    n_blocks = len(model.features)
    freeze_up_to = n_blocks // 2
    for i, block in enumerate(model.features):
        if i < freeze_up_to:
            for param in block.parameters():
                param.requires_grad = False
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, output_dim)
    return model


# ============================================================================
# TRAINING (device-aware — model and every batch moved to DEVICE)
# ============================================================================

def train_image_model(model, train_loader, val_loader, seed,
                       max_epochs=MAX_EPOCHS, patience=PATIENCE):
    set_global_seed(seed)
    model = model.to(DEVICE)

    optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=LEARNING_RATE)
    loss_function = nn.MSELoss()

    best_val_loss = float("inf")
    best_state = None
    best_epoch = 1
    epochs_without_improvement = 0

    for epoch in range(1, max_epochs + 1):
        model.train()
        for x_batch, y_batch in train_loader:
            x_batch, y_batch = x_batch.to(DEVICE), y_batch.to(DEVICE)
            optimizer.zero_grad()
            prediction = model(x_batch)
            loss = loss_function(prediction, y_batch)
            loss.backward()
            optimizer.step()

        model.eval()
        val_losses = []
        with torch.no_grad():
            for x_batch, y_batch in val_loader:
                x_batch, y_batch = x_batch.to(DEVICE), y_batch.to(DEVICE)
                prediction = model(x_batch)
                loss = loss_function(prediction, y_batch)
                val_losses.append(loss.item())
        val_loss = float(np.mean(val_losses))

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
        raise RuntimeError("Training did not produce a checkpoint.")

    model.load_state_dict(best_state)
    model.eval()

    all_preds = []
    with torch.no_grad():
        for x_batch, _ in val_loader:
            x_batch = x_batch.to(DEVICE)
            all_preds.append(model(x_batch).cpu().numpy())  # .cpu() before .numpy() — required if on GPU
    predictions_scaled = np.concatenate(all_preds, axis=0)

    return model, predictions_scaled, best_epoch, best_val_loss


# ============================================================================
# METRICS
# ============================================================================

def calculate_metrics(predictions, targets, target_stats):
    predictions = np.asarray(predictions, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.float64)

    mae = mean_absolute_error(targets, predictions, multioutput="raw_values")
    rmse = np.sqrt(mean_squared_error(targets, predictions, multioutput="raw_values"))
    r2 = r2_score(targets, predictions, multioutput="raw_values")

    normalized_mae = np.array([mae[i] / target_stats[col]["std"] for i, col in enumerate(TARGET_COLUMNS)])

    result = {}
    for i, col in enumerate(TARGET_COLUMNS):
        result[col] = {"MAE": float(mae[i]), "RMSE": float(rmse[i]),
                        "R2": float(r2[i]), "NMAE": float(normalized_mae[i])}
    result["Average"] = {
        "MAE": float(np.mean(mae)), "RMSE": float(np.mean(rmse)),
        "R2": float(np.mean(r2)), "NMAE": float(np.mean(normalized_mae)),
    }
    return result


# ============================================================================
# CV FOLDS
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
        folds.append({"fold": fold_id, "train_idx": train_idx, "val_idx": val_idx,
                       "train_alloys": train_alloys, "val_alloys": val_alloys})
    return folds


# ============================================================================
# CV EVALUATION
# ============================================================================

def evaluate_model_cv(model_name, model_builder, development_df, folds):
    print("\n" + "=" * 70)
    print(f"{model_name.upper()} CROSS-VALIDATION")
    print("=" * 70)

    fold_results = []
    best_epochs = []

    for fold in folds:
        fold_id = fold["fold"]
        train_df = development_df.iloc[fold["train_idx"]].copy()
        val_df = development_df.iloc[fold["val_idx"]].copy()

        print(f"\n{model_name} Fold {fold_id}/{N_CV_FOLDS} "
              f"(train alloys: {len(fold['train_alloys'])}, val alloys: {len(fold['val_alloys'])})")

        target_stats = compute_target_stats(train_df)

        train_dataset = MicrostructureDataset(train_df, target_stats, augment=True)
        val_dataset = MicrostructureDataset(val_df, target_stats, augment=False)

        train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

        model = model_builder()
        _, predictions_scaled, best_epoch, best_val_loss = train_image_model(
            model, train_loader, val_loader, seed=SEED + fold_id
        )

        predictions_real = destandardize_predictions(predictions_scaled, target_stats)
        targets_real = val_df[TARGET_COLUMNS].values.astype(np.float64)
        metrics = calculate_metrics(predictions_real, targets_real, target_stats)

        best_epochs.append(best_epoch)
        fold_results.append({
            "model": model_name, "fold": fold_id, "best_epoch": best_epoch,
            "best_validation_loss": best_val_loss,
            "MAE": metrics["Average"]["MAE"], "RMSE": metrics["Average"]["RMSE"],
            "R2": metrics["Average"]["R2"], "NMAE": metrics["Average"]["NMAE"],
        })

        print(f"Best epoch: {best_epoch} | Fold NMAE: {metrics['Average']['NMAE']:.4f}")

    result_df = pd.DataFrame(fold_results)

    print(f"\n{model_name} CV summary:")
    print(f"Average NMAE: {result_df['NMAE'].mean():.4f} +/- {result_df['NMAE'].std(ddof=1):.4f}")
    print(f"Average MAE:  {result_df['MAE'].mean():.4f} +/- {result_df['MAE'].std(ddof=1):.4f}")
    print(f"Average R2:   {result_df['R2'].mean():.4f} +/- {result_df['R2'].std(ddof=1):.4f}")

    median_epoch = int(round(np.median(best_epochs)))
    print(f"Median selected epoch: {median_epoch}")

    return result_df, median_epoch


# ============================================================================
# FINAL MODEL TRAINING — also saves the checkpoint (what you'd carry back from Colab)
# ============================================================================

def train_final_model(model_name, model_builder, development_df, test_df, selected_epochs):
    print("\n" + "=" * 70)
    print(f"FINAL {model_name.upper()} TRAINING")
    print("=" * 70)
    print(f"Training rows: {len(development_df)} | alloys: {development_df['Alloy'].nunique()}")
    print(f"Selected epochs: {selected_epochs}")

    target_stats = compute_target_stats(development_df)

    train_dataset = MicrostructureDataset(development_df, target_stats, augment=True)
    test_dataset = MicrostructureDataset(test_df, target_stats, augment=False)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    model = model_builder().to(DEVICE)
    set_global_seed(SEED)
    optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=LEARNING_RATE)
    loss_function = nn.MSELoss()

    model.train()
    for epoch in range(1, selected_epochs + 1):
        for x_batch, y_batch in train_loader:
            x_batch, y_batch = x_batch.to(DEVICE), y_batch.to(DEVICE)
            optimizer.zero_grad()
            prediction = model(x_batch)
            loss = loss_function(prediction, y_batch)
            loss.backward()
            optimizer.step()

    model.eval()
    all_preds = []
    with torch.no_grad():
        for x_batch, _ in test_loader:
            x_batch = x_batch.to(DEVICE)
            all_preds.append(model(x_batch).cpu().numpy())
    predictions_scaled = np.concatenate(all_preds, axis=0)

    predictions_real = destandardize_predictions(predictions_scaled, target_stats)
    targets_real = test_df[TARGET_COLUMNS].values.astype(np.float64)
    metrics = calculate_metrics(predictions_real, targets_real, target_stats)

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    safe_name = model_name.lower().replace(" ", "_").replace("-", "_")
    checkpoint_path = CHECKPOINT_DIR / f"stage_a_image_{safe_name}_best.pt"
    torch.save(model.state_dict(), checkpoint_path)
    print(f"Checkpoint saved to {checkpoint_path}")

    return metrics


# ============================================================================
# MAIN
# ============================================================================

def run_stage_a_image():
    set_global_seed(SEED)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 78)
    print("STAGE A — IMAGE ARCHITECTURE COMPARISON")
    print("=" * 78)
    print(f"Device: {DEVICE}")

    if not EFFICIENTNET_AVAILABLE:
        warnings.warn(
            "EfficientNet-B0 is not available in this torchvision installation. "
            "Run: pip install --upgrade torchvision   then re-run this script."
        )

    df = load_dataset()
    print(f"\nLoaded {len(df)} rows, {df['Alloy'].nunique()} unique alloys")

    development_df, test_df = make_outer_split(df)
    print(f"Development: {len(development_df)} rows, {development_df['Alloy'].nunique()} alloys")
    print(f"Test:        {len(test_df)} rows, {test_df['Alloy'].nunique()} alloys")
    print(f"Test alloys: {TEST_ALLOYS}")

    folds = create_cv_folds(development_df)

    model_builders = {
        "CNN-from-scratch": lambda: CNNFromScratch(),
        "ResNet18": lambda: build_resnet18(),
    }
    if EFFICIENTNET_AVAILABLE:
        model_builders["EfficientNet-B0"] = lambda: build_efficientnet()

    cv_summaries = []
    median_epochs = {}
    all_cv_dfs = []

    for model_name, builder in model_builders.items():
        cv_df, median_epoch = evaluate_model_cv(model_name, builder, development_df, folds)
        all_cv_dfs.append(cv_df)
        median_epochs[model_name] = median_epoch
        cv_summaries.append({
            "Model": model_name,
            "CV_NMAE_mean": float(cv_df["NMAE"].mean()), "CV_NMAE_std": float(cv_df["NMAE"].std(ddof=1)),
            "CV_MAE_mean": float(cv_df["MAE"].mean()), "CV_MAE_std": float(cv_df["MAE"].std(ddof=1)),
            "CV_R2_mean": float(cv_df["R2"].mean()), "CV_R2_std": float(cv_df["R2"].std(ddof=1)),
        })

    cv_summary_df = pd.DataFrame(cv_summaries).sort_values("CV_NMAE_mean").reset_index(drop=True)
    cv_winner = cv_summary_df.iloc[0]["Model"]

    print("\n" + "=" * 78)
    print("CROSS-VALIDATION COMPARISON")
    print("=" * 78)
    print(cv_summary_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"\nCV WINNER: {cv_winner}")

    test_summaries = []
    for model_name, builder in model_builders.items():
        test_metrics = train_final_model(model_name, builder, development_df, test_df, median_epochs[model_name])
        test_summaries.append({
            "Model": model_name,
            "Test_Avg_MAE": test_metrics["Average"]["MAE"], "Test_Avg_RMSE": test_metrics["Average"]["RMSE"],
            "Test_Avg_R2": test_metrics["Average"]["R2"], "Test_Avg_NMAE": test_metrics["Average"]["NMAE"],
        })

    test_summary_df = pd.DataFrame(test_summaries)

    combined_cv_df = pd.concat(all_cv_dfs, ignore_index=True)
    combined_cv_df.to_csv(OUTPUT_DIR / "stage_a_image_cv_results.csv", index=False)
    cv_summary_df.to_csv(OUTPUT_DIR / "stage_a_image_summary.csv", index=False)
    test_summary_df.to_csv(OUTPUT_DIR / "stage_a_image_test_results.csv", index=False)

    fold_records = []
    for alloy in sorted(development_df["Alloy"].unique()):
        assigned_fold = next((f["fold"] for f in folds if alloy in f["val_alloys"]), None)
        fold_records.append({"Alloy": alloy, "dataset_role": "development", "cv_validation_fold": assigned_fold})
    for alloy in sorted(test_df["Alloy"].unique()):
        fold_records.append({"Alloy": alloy, "dataset_role": "outer_test", "cv_validation_fold": ""})
    pd.DataFrame(fold_records).to_csv(OUTPUT_DIR / "stage_a_image_fold_assignments.csv", index=False)

    complete_results = {
        "experiment": {
            "name": "Stage A Image Architecture Comparison", "seed": SEED, "device": str(DEVICE),
            "n_total_rows": len(df), "n_total_alloys": int(df["Alloy"].nunique()),
            "n_development_alloys": int(development_df["Alloy"].nunique()),
            "n_test_alloys": int(test_df["Alloy"].nunique()), "test_alloys": TEST_ALLOYS,
            "cv_folds": N_CV_FOLDS, "efficientnet_available": EFFICIENTNET_AVAILABLE,
        },
        "selection": {"criterion": "lowest mean grouped-CV normalized MAE", "cv_winner": cv_winner},
        "cv_summary": cv_summary_df.to_dict(orient="records"),
        "test_summary": test_summary_df.to_dict(orient="records"),
        "augmentation": {
            "rotation": "90/180/270 degrees only", "flip": "horizontal + vertical, p=0.5 each",
            "brightness_jitter": "+/-10%", "contrast_jitter": "+/-10%", "cropping": "none",
        },
        "warnings": [
            "No hyperparameter grid search was performed for image models.",
            "Only 23 development alloys are available; CV uncertainty should be reported.",
        ],
    }
    with open(OUTPUT_DIR / "stage_a_image_complete_results.json", "w", encoding="utf-8") as f:
        json.dump(complete_results, f, indent=2)

    print("\n" + "=" * 90)
    print("FINAL STAGE A IMAGE RESULTS")
    print("=" * 90)
    print("\nCV RESULTS")
    print(cv_summary_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\nUNTOUCHED OUTER TEST RESULTS")
    print(test_summary_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"\nARCHITECTURE SELECTED BY GROUPED CV: {cv_winner}")
    print(f"\nOutput files saved to {OUTPUT_DIR}")
    print(f"Checkpoints saved to {CHECKPOINT_DIR}")
    print("\nStage A image comparison complete.")

    return {"cv_summary": cv_summary_df, "test_summary": test_summary_df, "winner": cv_winner}


if __name__ == "__main__":
    run_stage_a_image()
