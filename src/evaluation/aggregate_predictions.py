"""
aggregate_predictions.py — Phase 14 add-on (parity plot support)

Purpose
-------
Your LOOCV run already saved a predictions.csv (real per-sample true/predicted
values) inside every seed/fold subfolder, one per model:

    outputs/loocv/<model>/seed_<seed>/fold_<fold>/predictions.csv

That's 3 models x 3 seeds x 29 folds = 261 separate small files. This script
walks all of them, tags each row with which model/seed/fold/alloy it came
from (pulled from the folder path, so it works even without opening
results.json), and concatenates everything into one file:

    outputs/reports/all_predictions.csv

That single file is what actually enables a parity plot (predicted vs true
scatter) — the per-fold aggregate CSVs you sent earlier (all_fold_results.csv)
only have summary metrics, not individual points, which is why that request
was blocked until now.

USAGE
-----
    python -m src.evaluation.aggregate_predictions

WHAT'S UNVERIFIED / WHAT TO CHECK
----------------------------------
- Assumes the folder layout is exactly outputs/loocv/<model>/seed_<N>/fold_<M>/
  predictions.csv, matching the one example file you sent me. If any model's
  folder uses a different naming pattern, this script will simply find 0
  files for that model and print a warning rather than silently skip it.
- Assumes predictions.csv always has the same column layout as the one you
  sent (Alloy, then <property>_true/<property>_pred pairs for all 4
  properties). If a file doesn't match, it's skipped with a printed warning
  rather than crashing the whole run — check the warnings at the end.
"""

import glob
import os
import re
import pandas as pd


LOOCV_ROOT = "outputs/loocv"
OUTPUT_PATH = "outputs/reports/all_predictions.csv"

MODELS = ["composition", "image", "multimodal"]

# matches .../seed_42/fold_1/predictions.csv (or fold_01, either works)
PATH_PATTERN = re.compile(r"seed_(\d+)[\\/]fold_(\d+)[\\/]predictions\.csv$")


def find_prediction_files(model_name):
    pattern = os.path.join(LOOCV_ROOT, model_name, "seed_*", "fold_*", "predictions.csv")
    return sorted(glob.glob(pattern))


def main():
    all_rows = []
    skipped = []

    for model_name in MODELS:
        files = find_prediction_files(model_name)
        print(f"{model_name}: found {len(files)} predictions.csv files")

        if len(files) == 0:
            print(f"  WARNING: no files found for '{model_name}' — check that "
                  f"{os.path.join(LOOCV_ROOT, model_name)} exists and has the "
                  f"expected seed_*/fold_*/predictions.csv structure.")
            continue

        for path in files:
            match = PATH_PATTERN.search(path.replace("\\", "/"))
            if not match:
                skipped.append((path, "path did not match expected seed_N/fold_M pattern"))
                continue
            seed, fold = match.group(1), match.group(2)

            try:
                df = pd.read_csv(path)
            except Exception as e:
                skipped.append((path, f"failed to read: {e}"))
                continue

            if "Alloy" not in df.columns:
                skipped.append((path, "no 'Alloy' column found"))
                continue

            df.insert(0, "model", model_name)
            df.insert(1, "seed", int(seed))
            df.insert(2, "fold", int(fold))
            all_rows.append(df)

    if not all_rows:
        print("\nNo prediction files were successfully read. Nothing to save.")
        return

    combined = pd.concat(all_rows, ignore_index=True)

    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    combined.to_csv(OUTPUT_PATH, index=False)

    print(f"\nCombined {len(all_rows)} files into {len(combined)} total rows.")
    print(f"Saved to: {OUTPUT_PATH}")

    if skipped:
        print(f"\n{len(skipped)} file(s) skipped — check these before trusting the "
              f"result is complete:")
        for path, reason in skipped:
            print(f"  {path}: {reason}")
    else:
        print("No files skipped — every predictions.csv found was successfully included.")


if __name__ == "__main__":
    main()
