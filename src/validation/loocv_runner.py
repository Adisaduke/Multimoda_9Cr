"""
Final LOOCV Training Runner
Stage 3 Multimodal Materials Project

Runs:
    3 independent seeds x 29 leave-one-alloy-out folds x selected model

Supported models: composition, image, multimodal

For every fold:
    1. Hold out one alloy as TEST.
    2. Split remaining 28 alloys into TRAIN + VALIDATION.
    3. Fit preprocessing statistics on TRAIN only.
    4. Train model.
    5. Early-stop using VALIDATION only.
    6. Reload best checkpoint.
    7. Evaluate once on TEST alloy.
    8. Save predictions and metrics.

The held-out test alloy is never used for model selection.

PATCHED (Claude, after auditing Duke's original version):
    1. make_safe_train_loader() — image/multimodal use EfficientNet-B0,
       which has internal BatchNorm layers. BatchNorm crashes on a
       training batch of exactly 1 sample (does NOT affect eval mode,
       which uses running stats — val/test loaders are untouched).
    2. Skip-if-already-completed check at the top of run_fold() — a
       Colab disconnect + restart previously redid every fold from
       scratch even though results were already safely saved to disk.
"""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.utils.device import get_device
from src.validation.loocv import load_valid_manifest, generate_loocv_folds


TARGET_COLUMNS = [
    "Yield Stress, [MPa]",
    "Ultimate Tensile Stress, [MPa]",
    "Tensile elongation [%]",
    "Reduction area [%]",
]

MODEL_NAMES = ["composition", "image", "multimodal"]
SEEDS = [42, 123, 456]

DEVICE = get_device()


def make_safe_train_loader(dataset, batch_size, shuffle=True):
    """Only for TRAINING loaders — drops trailing batch only if it would be exactly size 1."""
    n = len(dataset)
    remainder = n % batch_size
    drop_last = (remainder == 1)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, drop_last=drop_last)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def compute_target_stats(df):
    stats = {}
    for col in TARGET_COLUMNS:
        mean = float(df[col].mean())
        std = float(df[col].std(ddof=1))
        if std <= 0:
            raise ValueError(f"Target '{col}' has zero standard deviation.")
        stats[col] = (mean, std)
    return stats


def standardize_targets(df, stats):
    values = df[TARGET_COLUMNS].copy()
    for col in TARGET_COLUMNS:
        mean, std = stats[col]
        values[col] = (values[col] - mean) / std
    return values.values.astype(np.float32)


def destandardize_targets(values, stats):
    values = values.clone()
    for i, col in enumerate(TARGET_COLUMNS):
        mean, std = stats[col]
        values[:, i] = values[:, i] * std + mean
    return values


def get_raw_composition_columns(df):
    columns = [c for c in df.columns if c.endswith("_raw")]
    if len(columns) != 21:
        raise ValueError(f"Expected 21 composition columns, found {len(columns)}:\n{columns}")
    return columns


def fit_composition_stats(train_df, columns):
    means = train_df[columns].mean().values.astype(np.float64)
    stds = train_df[columns].std(ddof=1).values.astype(np.float64)
    stds = np.where(stds <= 0, 1.0, stds)
    return means, stds


def standardize_composition(df, columns, means, stds):
    values = df[columns].values.astype(np.float64)
    return ((values - means) / stds).astype(np.float32)


def internal_split(development_df, val_fraction=0.2, seed=42):
    alloys = sorted(development_df["Alloy"].unique())
    rng = random.Random(seed)
    rng.shuffle(alloys)
    n_val = max(1, round(len(alloys) * val_fraction))
    val_alloys = set(alloys[:n_val])
    train_df = development_df[~development_df["Alloy"].isin(val_alloys)].reset_index(drop=True)
    val_df = development_df[development_df["Alloy"].isin(val_alloys)].reset_index(drop=True)
    return train_df, val_df


def build_composition_loaders(train_df, val_df, test_df, target_stats):
    columns = get_raw_composition_columns(train_df)
    means, stds = fit_composition_stats(train_df, columns)

    X_train = torch.tensor(standardize_composition(train_df, columns, means, stds))
    X_val = torch.tensor(standardize_composition(val_df, columns, means, stds))
    X_test = torch.tensor(standardize_composition(test_df, columns, means, stds))

    y_train = torch.tensor(standardize_targets(train_df, target_stats))
    y_val = torch.tensor(standardize_targets(val_df, target_stats))
    y_test = torch.tensor(standardize_targets(test_df, target_stats))

    # Plain MLP, no BatchNorm — batch-of-1 risk doesn't apply here.
    train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=32, shuffle=True)
    val_loader = DataLoader(TensorDataset(X_val, y_val), batch_size=32, shuffle=False)
    test_loader = DataLoader(TensorDataset(X_test, y_test), batch_size=32, shuffle=False)

    preprocessing = {"composition_columns": columns, "means": means.tolist(), "stds": stds.tolist()}
    return train_loader, val_loader, test_loader, preprocessing


def calculate_metrics(predictions, targets):
    predictions = np.asarray(predictions)
    targets = np.asarray(targets)
    results = {}
    mae_values, rmse_values, r2_values = [], [], []

    for i, target_name in enumerate(TARGET_COLUMNS):
        y_true = targets[:, i]
        y_pred = predictions[:, i]
        mae = np.mean(np.abs(y_true - y_pred))
        rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))
        ss_res = np.sum((y_true - y_pred) ** 2)
        ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
        r2 = np.nan if ss_tot == 0 else 1.0 - (ss_res / ss_tot)

        results[target_name] = {"MAE": float(mae), "RMSE": float(rmse), "R2": float(r2)}
        mae_values.append(mae)
        rmse_values.append(rmse)
        r2_values.append(r2)

    results["overall"] = {
        "MAE_mean": float(np.mean(mae_values)),
        "RMSE_mean": float(np.mean(rmse_values)),
        "R2_mean": float(np.nanmean(r2_values)),
    }
    return results


def build_composition_model():
    from src.ablation.composition_only import CompositionOnlyModel
    return CompositionOnlyModel()


def build_image_model():
    from src.ablation.image_only import ImageOnlyDataset, EfficientNetImageOnlyModel
    return ImageOnlyDataset, EfficientNetImageOnlyModel()


def build_multimodal_model():
    from src.models.multimodal_model import MultimodalDataset, MultimodalModel
    return MultimodalDataset, MultimodalModel()


def train_model(model, train_loader, val_loader, target_stats, checkpoint_path, epochs, patience, model_type):
    model = model.to(DEVICE)
    optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-4)
    loss_function = nn.MSELoss()

    best_val_loss = float("inf")
    epochs_without_improvement = 0

    for epoch in range(epochs):
        model.train()
        train_losses = []

        for batch in train_loader:
            optimizer.zero_grad()

            if model_type in ("composition", "image"):
                x, y = batch
                x, y = x.to(DEVICE), y.to(DEVICE)
                output = model(x)
            else:
                image, composition, image_present, composition_present, y = batch
                image, composition = image.to(DEVICE), composition.to(DEVICE)
                image_present, composition_present = image_present.to(DEVICE), composition_present.to(DEVICE)
                y = y.to(DEVICE)
                output = model(image, composition, image_present, composition_present)

            loss = loss_function(output, y)
            loss.backward()
            optimizer.step()
            train_losses.append(loss.item())

        model.eval()
        val_losses = []

        with torch.no_grad():
            for batch in val_loader:
                if model_type in ("composition", "image"):
                    x, y = batch
                    x, y = x.to(DEVICE), y.to(DEVICE)
                    output = model(x)
                else:
                    image, composition, image_present, composition_present, y = batch
                    image, composition = image.to(DEVICE), composition.to(DEVICE)
                    image_present, composition_present = image_present.to(DEVICE), composition_present.to(DEVICE)
                    y = y.to(DEVICE)
                    output = model(image, composition, image_present, composition_present)

                loss = loss_function(output, y)
                val_losses.append(loss.item())

        train_loss = np.mean(train_losses)
        val_loss = np.mean(val_losses)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            epochs_without_improvement = 0
            torch.save(model.state_dict(), checkpoint_path)
        else:
            epochs_without_improvement += 1

        if epoch == 0 or (epoch + 1) % 10 == 0:
            print(f"    Epoch {epoch + 1:03d} | Train {train_loss:.4f} | Val {val_loss:.4f} | Best {best_val_loss:.4f}")

        if epochs_without_improvement >= patience:
            print(f"    Early stopping at epoch {epoch + 1}")
            break

    model.load_state_dict(torch.load(checkpoint_path, map_location=DEVICE))
    return model, best_val_loss


def predict_test(model, test_loader, target_stats, model_type):
    model.eval()
    predictions, targets = [], []

    with torch.no_grad():
        for batch in test_loader:
            if model_type in ("composition", "image"):
                x, y = batch
                x = x.to(DEVICE)
                output = model(x)
            else:
                image, composition, image_present, composition_present, y = batch
                image, composition = image.to(DEVICE), composition.to(DEVICE)
                image_present, composition_present = image_present.to(DEVICE), composition_present.to(DEVICE)
                output = model(image, composition, image_present, composition_present)

            predictions.append(output.cpu())
            targets.append(y.cpu())

    predictions = torch.cat(predictions)
    targets = torch.cat(targets)
    predictions = destandardize_targets(predictions, target_stats)
    targets = destandardize_targets(targets, target_stats)
    return predictions.numpy(), targets.numpy()


def run_fold(fold, model_type, seed, output_root, epochs, patience):
    fold_number = fold["fold"]
    test_alloy = fold["test_alloy"]

    fold_dir = Path(output_root) / model_type / f"seed_{seed}" / f"fold_{fold_number:02d}"

    # PATCH 2: skip if already completed.
    if (fold_dir / "results.json").exists():
        print(f"Skipping already-completed: {model_type} seed={seed} fold={fold_number:02d}")
        return None

    development_df = fold["development_df"]
    test_df = fold["test_df"]

    print()
    print("=" * 70)
    print(f"MODEL={model_type.upper()} | SEED={seed} | FOLD={fold_number:02d}")
    print("=" * 70)

    train_df, val_df = internal_split(development_df, val_fraction=0.2, seed=seed)

    print(f"Test alloy: {test_alloy}")
    print(f"Train: {len(train_df)} rows / {train_df['Alloy'].nunique()} alloys")
    print(f"Validation: {len(val_df)} rows / {val_df['Alloy'].nunique()} alloys")
    print(f"Test: {len(test_df)} rows / {test_df['Alloy'].nunique()} alloy")

    target_stats = compute_target_stats(train_df)

    fold_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = fold_dir / "best_model.pt"

    if model_type == "composition":
        train_loader, val_loader, test_loader, preprocessing = build_composition_loaders(
            train_df, val_df, test_df, target_stats
        )
        model = build_composition_model()

    elif model_type == "image":
        ImageOnlyDataset, ImageOnlyModel = build_image_model()

        train_dataset = ImageOnlyDataset(train_df, target_stats, augment=True)
        val_dataset = ImageOnlyDataset(val_df, target_stats, augment=False)
        test_dataset = ImageOnlyDataset(test_df, target_stats, augment=False)

        # PATCH 1: safe train loader.
        train_loader = make_safe_train_loader(train_dataset, batch_size=16)
        val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False)
        test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)

        preprocessing = {}
        model = ImageOnlyModel

    elif model_type == "multimodal":
        MultimodalDataset, MultimodalModel = build_multimodal_model()

        composition_columns = get_raw_composition_columns(train_df)
        composition_means, composition_stds = fit_composition_stats(train_df, composition_columns)

        train_dataset = MultimodalDataset(
            train_df, target_stats, composition_columns, composition_means, composition_stds,
            augment=True, modality_dropout=True,
        )
        val_dataset = MultimodalDataset(
            val_df, target_stats, composition_columns, composition_means, composition_stds,
            augment=False, modality_dropout=False,
        )
        test_dataset = MultimodalDataset(
            test_df, target_stats, composition_columns, composition_means, composition_stds,
            augment=False, modality_dropout=False,
        )

        # PATCH 1: safe train loader.
        train_loader = make_safe_train_loader(train_dataset, batch_size=16)
        val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False)
        test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)

        preprocessing = {
            "composition_columns": composition_columns,
            "composition_means": composition_means.tolist(),
            "composition_stds": composition_stds.tolist(),
        }
        model = MultimodalModel

    else:
        raise ValueError(f"Unknown model: {model_type}")

    model, best_val_loss = train_model(
        model=model, train_loader=train_loader, val_loader=val_loader, target_stats=target_stats,
        checkpoint_path=str(checkpoint_path), epochs=epochs, patience=patience, model_type=model_type,
    )

    predictions, targets = predict_test(model, test_loader, target_stats, model_type)
    metrics = calculate_metrics(predictions, targets)

    prediction_df = test_df[["Alloy"]].copy()
    for i, col in enumerate(TARGET_COLUMNS):
        prediction_df[f"{col}_true"] = targets[:, i]
        prediction_df[f"{col}_pred"] = predictions[:, i]
    prediction_df.to_csv(fold_dir / "predictions.csv", index=False)

    metadata = {
        "model": model_type, "seed": seed, "fold": fold_number, "test_alloy": test_alloy,
        "train_rows": len(train_df), "validation_rows": len(val_df), "test_rows": len(test_df),
        "train_alloys": sorted(train_df["Alloy"].unique()),
        "validation_alloys": sorted(val_df["Alloy"].unique()),
        "target_stats": {k: [float(v[0]), float(v[1])] for k, v in target_stats.items()},
        "preprocessing": preprocessing,
        "best_validation_loss": float(best_val_loss),
        "metrics": metrics,
    }
    with open(fold_dir / "results.json", "w") as f:
        json.dump(metadata, f, indent=2)

    print()
    print("TEST RESULTS")
    for target_name in TARGET_COLUMNS:
        m = metrics[target_name]
        print(f"{target_name}: MAE={m['MAE']:.3f} | RMSE={m['RMSE']:.3f} | R2={m['R2']:.3f}")
    print(f"Overall MAE: {metrics['overall']['MAE_mean']:.3f}")

    return metrics


def aggregate_results(output_root, model_type):
    root = Path(output_root) / model_type
    rows = []

    for results_file in root.glob("seed_*/fold_*/results.json"):
        with open(results_file) as f:
            data = json.load(f)

        row = {"model": data["model"], "seed": data["seed"], "fold": data["fold"], "test_alloy": data["test_alloy"]}

        for target_name in TARGET_COLUMNS:
            metrics = data["metrics"][target_name]
            safe_name = target_name.replace(" ", "_").replace(",", "").replace("[", "").replace("]", "").replace("%", "pct")
            row[f"{safe_name}_MAE"] = metrics["MAE"]
            row[f"{safe_name}_RMSE"] = metrics["RMSE"]
            row[f"{safe_name}_R2"] = metrics["R2"]

        rows.append(row)

    if not rows:
        return

    df = pd.DataFrame(rows)
    df.to_csv(root / "all_fold_results.csv", index=False)

    summary_rows = []
    for target_name in TARGET_COLUMNS:
        safe_name = target_name.replace(" ", "_").replace(",", "").replace("[", "").replace("]", "").replace("%", "pct")
        for metric in ["MAE", "RMSE", "R2"]:
            column = f"{safe_name}_{metric}"
            summary_rows.append({
                "property": target_name, "metric": metric,
                "mean": df[column].mean(), "std": df[column].std(ddof=1), "median": df[column].median(),
            })

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(root / "summary.csv", index=False)

    print()
    print("=" * 70)
    print(f"FINAL SUMMARY — {model_type.upper()}")
    print("=" * 70)
    print(summary.to_string(index=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=MODEL_NAMES, required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--output", default="outputs/loocv")
    args = parser.parse_args()

    print("=" * 70)
    print("FINAL LOOCV TRAINING RUNNER")
    print("=" * 70)
    print(f"Device: {DEVICE}")
    print(f"Model: {args.model}")
    print(f"Seeds: {args.seeds}")

    df = load_valid_manifest()
    folds = generate_loocv_folds(df, seed=42)

    print(f"Rows: {len(df)}")
    print(f"Alloys: {df['Alloy'].nunique()}")
    print(f"LOOCV folds: {len(folds)}")

    for seed in args.seeds:
        print()
        print("#" * 70)
        print(f"STARTING INDEPENDENT RUN SEED={seed}")
        print("#" * 70)

        set_seed(seed)

        for fold in folds:
            set_seed(seed + fold["fold"])
            run_fold(fold=fold, model_type=args.model, seed=seed, output_root=args.output, epochs=200, patience=20)

    aggregate_results(args.output, args.model)


if __name__ == "__main__":
    main()
