
import random
import pandas as pd
from pathlib import Path


TARGET_COLUMNS = [
    "Yield Stress, [MPa]",
    "Ultimate Tensile Stress, [MPa]",
    "Tensile elongation [%]",
    "Reduction area [%]",
]


def quick_split(val_fraction=0.2, seed=42):
    manifest_path = Path("data/metadata/dataset_manifest.csv")
    df = pd.read_csv(manifest_path)

    # Keep only rows with all four target properties available.
    # The composition-only model predicts all four targets simultaneously,
    # so rows with any missing target cannot be used for training or validation.
    df = df.dropna(subset=TARGET_COLUMNS).reset_index(drop=True)

    unique_alloys = sorted(df["Alloy"].unique())
    rng = random.Random(seed)

    n_val = round(len(unique_alloys) * val_fraction)
    val_alloys = set(rng.sample(unique_alloys, n_val))

    train_df = df[~df["Alloy"].isin(val_alloys)].reset_index(drop=True)
    val_df = df[df["Alloy"].isin(val_alloys)].reset_index(drop=True)

    return train_df, val_df


if __name__ == "__main__":
    train_df, val_df = quick_split()

    print(f"Train: {len(train_df)} rows, {train_df['Alloy'].nunique()} alloys")
    print(f"Val:   {len(val_df)} rows, {val_df['Alloy'].nunique()} alloys")

    overlap = set(train_df["Alloy"]) & set(val_df["Alloy"])
    print(f"Alloy overlap between train/val (should be empty set): {overlap}")
