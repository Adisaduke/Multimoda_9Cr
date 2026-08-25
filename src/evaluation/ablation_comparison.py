"""
Ablation Comparison — Module 9/10: Evaluation + Ablation Study.

Reads every LOOCV fold's results.json (already on disk from Phase 8,
for composition/image/multimodal), computes NMAE per fold using that
fold's own saved target_stats (no leakage — stats were already fit
per-fold during LOOCV), and produces the fair, scale-normalized
comparison table that actually answers H1: does multimodal beat
composition-only and image-only?

Raw MAE/R2 alone are misleading here — Yield/UTS (hundreds of MPa)
dominate any raw average over Elongation/RA (tens of %). NMAE fixes
this the same way it did in Stage A.

Run: python -m src.evaluation.ablation_comparison
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

MODELS = ["composition", "image", "multimodal"]
TARGET_COLUMNS = [
    "Yield Stress, [MPa]",
    "Ultimate Tensile Stress, [MPa]",
    "Tensile elongation [%]",
    "Reduction area [%]",
]

LOOCV_ROOT = Path("outputs/loocv")
OUTPUT_PATH = Path("outputs/reports/ablation_comparison.csv")


def load_fold_nmae(model_name):
    """
    Walk every results.json for one model, compute per-property NMAE
    per fold using that fold's own target_stats (std), return a
    DataFrame: one row per fold, one column per property's NMAE,
    plus an 'overall_NMAE' column (mean across the 4 properties).
    """
    rows = []
    root = LOOCV_ROOT / model_name

    for results_file in root.glob("seed_*/fold_*/results.json"):
        with open(results_file) as f:
            data = json.load(f)

        target_stats = data["target_stats"]  # {property: [mean, std]}
        metrics = data["metrics"]

        row = {"seed": data["seed"], "fold": data["fold"], "test_alloy": data["test_alloy"]}
        nmae_values = []

        for col in TARGET_COLUMNS:
            mae = metrics[col]["MAE"]
            std = target_stats[col][1]
            nmae = mae / std
            row[col] = nmae
            nmae_values.append(nmae)

        row["overall_NMAE"] = float(np.mean(nmae_values))
        rows.append(row)

    if not rows:
        raise FileNotFoundError(
            f"No results.json files found under {root} — has LOOCV been run for '{model_name}'?"
        )

    return pd.DataFrame(rows)


def summarize_model(model_name):
    fold_df = load_fold_nmae(model_name)

    summary = {"model": model_name}
    for col in TARGET_COLUMNS:
        summary[f"{col}_NMAE_mean"] = fold_df[col].mean()
        summary[f"{col}_NMAE_std"] = fold_df[col].std(ddof=1)

    summary["Overall_NMAE_mean"] = fold_df["overall_NMAE"].mean()
    summary["Overall_NMAE_std"] = fold_df["overall_NMAE"].std(ddof=1)
    summary["n_folds"] = len(fold_df)

    return summary, fold_df


def run_ablation_comparison():
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    summaries = []
    all_fold_dfs = {}

    for model_name in MODELS:
        summary, fold_df = summarize_model(model_name)
        summaries.append(summary)
        all_fold_dfs[model_name] = fold_df
        print(f"{model_name}: {summary['n_folds']} folds loaded, "
              f"Overall NMAE = {summary['Overall_NMAE_mean']:.4f} +/- {summary['Overall_NMAE_std']:.4f}")

    comparison_df = pd.DataFrame(summaries).sort_values("Overall_NMAE_mean").reset_index(drop=True)
    comparison_df.to_csv(OUTPUT_PATH, index=False)

    print("\n" + "=" * 90)
    print("H1 ABLATION COMPARISON — NMAE (lower = better, fair across all 4 properties)")
    print("=" * 90)
    print(comparison_df[["model", "Overall_NMAE_mean", "Overall_NMAE_std", "n_folds"]]
          .to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    winner = comparison_df.iloc[0]["model"]
    print(f"\nLowest overall NMAE: {winner}")

    print("\nPer-property NMAE:")
    per_property_cols = ["model"] + [f"{c}_NMAE_mean" for c in TARGET_COLUMNS]
    print(comparison_df[per_property_cols].to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print(f"\nSaved to {OUTPUT_PATH}")

    return comparison_df, all_fold_dfs


if __name__ == "__main__":
    run_ablation_comparison()
