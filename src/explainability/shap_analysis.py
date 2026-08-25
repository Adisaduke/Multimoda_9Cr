"""
SHAP Analysis — Module 11 (composition branch). Tests H4: do the
elements SHAP identifies as important match established strengthening
mechanisms (Hall-Petch, precipitation, solid solution, phase)?

Requires checkpoints/composition_final.pt (run train_final_composition.py first).

Run: python -m src.explainability.shap_analysis
"""

import shap
import torch
import pandas as pd
import numpy as np

from src.ablation.composition_only import CompositionOnlyModel, TARGET_COLUMNS


def run_shap():
    # ------------------------------------------------------------
    # REPRODUCIBILITY FIX (added — this script had the same unseeded-
    # background-sampling bug already found and fixed on the multimodal
    # explainability script). shap.sample()'s background selection AND
    # KernelExplainer's internal perturbation sampling during
    # shap_values() both draw on numpy's global random state by default;
    # seeding it once here, before either happens, makes both
    # deterministic. Verify by running this 2-3 times and confirming the
    # top-10 rankings printed below come back identical each time —
    # same verification standard already used for the multimodal fix.
    # ------------------------------------------------------------
    np.random.seed(42)

    manifest = pd.read_csv("data/metadata/dataset_manifest.csv")
    manifest = manifest.dropna(subset=TARGET_COLUMNS).reset_index(drop=True)

    composition_cols = [c for c in manifest.columns if c.endswith("_scaled")]
    X = manifest[composition_cols].values.astype("float32")

    model = CompositionOnlyModel()
    model.load_state_dict(torch.load("checkpoints/composition_final.pt", map_location="cpu"))
    model.eval()

    def predict_fn(x):
        with torch.no_grad():
            return model(torch.tensor(x, dtype=torch.float32)).numpy()

    # KernelExplainer works for any model but is slower — fine here since
    # the dataset is small (246 rows, 21 features).
    background = shap.sample(X, 50)
    explainer = shap.KernelExplainer(predict_fn, background)
    shap_values = explainer.shap_values(X, nsamples=100)

    element_names = [c.replace("_scaled", "") for c in composition_cols]

    # ------------------------------------------------------------
    # BUG FIX: this SHAP library version returns explainer.shap_values()
    # as a SINGLE array of shape (n_samples, n_features, n_targets),
    # not a list of one (n_samples, n_features) array per target as the
    # original code assumed. The old code did `shap_values[i]` in the
    # loop below expecting "target i", but was actually indexing
    # SAMPLE i — then zip() silently truncated 21 element names against
    # 4 unrelated numbers, always printing the first 4 column names
    # (Fe, C, Cr, Mn) paired with meaningless values. This is why the
    # console always showed exactly 4 lines instead of top 10, and why
    # it never changed no matter what the real importances were.
    #
    # Fix: detect which shape we actually got and index correctly
    # either way, so this can't silently misalign again.
    # ------------------------------------------------------------
    shap_array = np.asarray(shap_values)
    if shap_array.ndim == 3 and shap_array.shape[-1] == len(TARGET_COLUMNS):
        # (n_samples, n_features, n_targets) — index the LAST axis for target i
        get_target_slice = lambda i: shap_array[:, :, i]
    else:
        # list-like: (n_targets, n_samples, n_features) — index the FIRST axis
        get_target_slice = lambda i: np.asarray(shap_values[i])

    # shap_values is a list (one array per output target) since this is
    # multi-output regression — one summary per property.
    for i, target_name in enumerate(TARGET_COLUMNS):
        importance = np.abs(get_target_slice(i)).mean(axis=0)
        assert len(importance) == len(element_names), (
            f"Shape mismatch: {len(importance)} importance values vs "
            f"{len(element_names)} element names — do not trust this "
            f"ranking, investigate before using."
        )
        ranking = sorted(zip(element_names, importance), key=lambda x: -x[1])

        print(f"\n{target_name} — top 10 elements by SHAP importance:")
        for element, value in ranking[:10]:
            print(f"  {element}: {value:.4f}")

    np.save("outputs/reports/shap_values.npy", shap_array)
    print("\nFull SHAP values saved to outputs/reports/shap_values.npy")


if __name__ == "__main__":
    run_shap()