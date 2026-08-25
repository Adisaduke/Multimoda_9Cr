"""
Leave-One-Alloy-Out Cross-Validation (LOOCV)

Final validation protocol for the Stage 3 multimodal project.

The unit of splitting is the ALLOY, not the individual row.

For N unique alloys:
    Fold 1: 1 alloy held out for test
    Fold 2: another alloy held out for test
    ...
    Fold N: final alloy held out for test

This prevents rows belonging to the same alloy from appearing
simultaneously in training and test data.
"""

import random
import pandas as pd

from pathlib import Path


TARGET_COLUMNS = [
    "Yield Stress, [MPa]",
    "Ultimate Tensile Stress, [MPa]",
    "Tensile elongation [%]",
    "Reduction area [%]",
]


def load_valid_manifest():
    """
    Load the dataset manifest and keep only rows that contain
    all four target properties.
    """

    manifest_path = Path("data/metadata/dataset_manifest.csv")

    df = pd.read_csv(manifest_path)

    df = df.dropna(
        subset=TARGET_COLUMNS
    ).reset_index(drop=True)

    return df


def get_alloy_groups(df):
    """
    Return the unique alloy identifiers.

    Sorting makes the initial ordering deterministic.
    """

    return sorted(df["Alloy"].unique())


def generate_loocv_folds(df, seed=42):
    """
    Generate Leave-One-Alloy-Out folds.

    Each fold contains:

        train_development_df
        test_df
        test_alloy

    The test alloy is completely separated from the
    development data.

    Parameters
    ----------
    df : pandas.DataFrame
        Complete valid dataset.

    seed : int
        Seed controlling the order in which alloys are visited.

    Returns
    -------
    list of dictionaries
        One dictionary per LOOCV fold.
    """

    alloys = get_alloy_groups(df)

    # Make the order reproducible.
    rng = random.Random(seed)
    rng.shuffle(alloys)

    folds = []

    for fold_number, test_alloy in enumerate(alloys, start=1):

        test_mask = df["Alloy"] == test_alloy

        test_df = df[test_mask].reset_index(drop=True)

        development_df = df[
            ~test_mask
        ].reset_index(drop=True)

        folds.append(
            {
                "fold": fold_number,
                "test_alloy": test_alloy,
                "development_df": development_df,
                "test_df": test_df,
            }
        )

    return folds

def split_development_data(development_df, val_fraction=0.2, seed=42):
    """
    Split the LOOCV development set into training and validation
    sets at the ALLOY level.

    The held-out LOOCV test set is not passed into this function,
    so it remains completely untouched.

    Parameters
    ----------
    development_df : pandas.DataFrame
        The 28-alloy development set from one LOOCV fold.

    val_fraction : float
        Fraction of unique development alloys used for validation.

    seed : int
        Seed controlling the validation-alloy selection.

    Returns
    -------
    train_df : pandas.DataFrame
        Training rows from the selected training alloys.

    val_df : pandas.DataFrame
        Validation rows from the selected validation alloys.
    """

    unique_alloys = sorted(development_df["Alloy"].unique())

    rng = random.Random(seed)

    n_val = round(len(unique_alloys) * val_fraction)

    if n_val < 1:
        n_val = 1

    val_alloys = set(
        rng.sample(unique_alloys, n_val)
    )

    train_df = development_df[
        ~development_df["Alloy"].isin(val_alloys)
    ].reset_index(drop=True)

    val_df = development_df[
        development_df["Alloy"].isin(val_alloys)
    ].reset_index(drop=True)

    return train_df, val_df


def inspect_folds(df, seed=42):
    """
    Print a human-readable summary of the LOOCV structure.
    """

    folds = generate_loocv_folds(
        df,
        seed=seed
    )

    print("=" * 70)
    print("LOOCV FOLD STRUCTURE")
    print("=" * 70)

    print(
        f"Total rows: {len(df)}"
    )

    print(
        f"Total alloys: {df['Alloy'].nunique()}"
    )

    print(
        f"Total folds: {len(folds)}"
    )

    print()

    for fold in folds:

        development_df = fold["development_df"]
        test_df = fold["test_df"]

        development_alloys = set(
            development_df["Alloy"]
        )

        test_alloys = set(
            test_df["Alloy"]
        )

        overlap = (
            development_alloys
            & test_alloys
        )

        print(
            f"Fold {fold['fold']:02d} | "
            f"Test alloy: {fold['test_alloy']} | "
            f"Development: "
            f"{len(development_df)} rows / "
            f"{development_df['Alloy'].nunique()} alloys | "
            f"Test: "
            f"{len(test_df)} rows / "
            f"{test_df['Alloy'].nunique()} alloy | "
            f"Overlap: {overlap}"
        )


if __name__ == "__main__":

    df = load_valid_manifest()

    folds = generate_loocv_folds(
        df,
        seed=42
    )

    # Test only Fold 1
    fold = folds[0]

    development_df = fold["development_df"]
    test_df = fold["test_df"]

    train_df, val_df = split_development_data(
        development_df,
        val_fraction=0.2,
        seed=42
    )

    print()
    print("=" * 70)
    print("FOLD 1 INTERNAL SPLIT")
    print("=" * 70)

    print(
        f"Test alloy: {fold['test_alloy']}"
    )

    print(
        f"Train: {len(train_df)} rows / "
        f"{train_df['Alloy'].nunique()} alloys"
    )

    print(
        f"Validation: {len(val_df)} rows / "
        f"{val_df['Alloy'].nunique()} alloys"
    )

    print(
        f"Test: {len(test_df)} rows / "
        f"{test_df['Alloy'].nunique()} alloy"
    )

    train_alloys = set(train_df["Alloy"])
    val_alloys = set(val_df["Alloy"])
    test_alloys = set(test_df["Alloy"])

    print(
        f"Train/Val overlap: "
        f"{train_alloys & val_alloys}"
    )

    print(
        f"Train/Test overlap: "
        f"{train_alloys & test_alloys}"
    )

    print(
        f"Val/Test overlap: "
        f"{val_alloys & test_alloys}"
    )