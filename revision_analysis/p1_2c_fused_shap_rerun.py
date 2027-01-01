"""
P1.2 (step A) - Corrected multimodal SHAP, with a built-in stability test.

WHY THIS FILE EXISTS
    The original multimodal SHAP (multimodal_explainability.py) explained only the first 20 rows of the
    manifest. All 20 belong to ONE alloy (CPJ-7), used a fixed image, and only 20 KernelSHAP coalitions
    for 21 features. This script explains ONE ROW FROM EVERY ALLOY (29 alloys), each with its own image,
    with many more coalitions, and repeats everything for several random seeds so that the stability of
    the ranking can be measured.

WHERE TO PUT IT
    <project root>/revision_analysis/p1_2c_fused_shap_rerun.py

HOW TO RUN (from the project root, e.g. in Colab)
    python revision_analysis/p1_2c_fused_shap_rerun.py --quick     # 2-minute test first
    python revision_analysis/p1_2c_fused_shap_rerun.py             # the real run

OUTPUTS  (outputs/reports/revision/p1_2c_fused_shap/)
    explained_rows.csv              which manifest row / alloy / image was explained
    shap_values_seed<S>.npy         shape (n_alloys, 21 elements, 4 properties), one file per seed
    shap_importance_by_seed.csv     mean |SHAP| per element, property and seed
    run_settings.json               every setting used (for the Methods section)
"""
import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import shap

# --- make "src" importable and paths relative to the project root, wherever the script is launched ---
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
os.chdir(PROJECT_ROOT)

from src.models.multimodal_model import (  # same helpers the original script used
    MultimodalModel,
    TARGET_COLUMNS,
    get_composition_columns,
    fit_composition_stats,
    normalize_path,
)

# ============================================================
# SETTINGS
# ============================================================
SEEDS = [42, 123, 456, 789, 2024]      # five independent repeats
N_COALITIONS = 2000                    # KernelSHAP evaluations per row (original used 20)
N_BACKGROUND = 20                      # background rows per seed (drawn from all rows)
CHUNK = 4096                           # trial rows sent through the small network at once
OUT_DIR = Path("outputs/reports/revision/p1_2c_fused_shap")

# checkpoint / manifest locations: first one that exists is used
CHECKPOINT_CANDIDATES = ["checkpoints/multimodal_final.pt", "outputs/checkpoints/multimodal_final.pt"]
MANIFEST_CANDIDATES = ["data/metadata/dataset_manifest.csv"]

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def first_existing(paths, what):
    for p in paths:
        if Path(p).exists():
            return p
    raise FileNotFoundError(f"Could not find {what}. Tried: {paths}")


def set_all_seeds(seed):
    random.seed(seed)
    np.random.seed(seed)          # KernelSHAP draws its coalitions from NumPy's global generator
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_image_tensor(image_path):
    """Same image handling as the original script: npy -> 3 channels -> channels-first -> batch of 1."""
    arr = np.load(normalize_path(image_path)).astype(np.float32)
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).float()


def image_features_once(model, image_tensor):
    """Run the EfficientNet image branch ONE time for this alloy's image -> (1, 1280) features."""
    with torch.no_grad():
        return model.image_branch(image_tensor.to(DEVICE))


def fast_forward(model, img_feat, comp):
    """Same maths as MultimodalModel.forward, but re-using the already-computed image features.
    comp: standardized composition (b, 21). Returns (b, 4)."""
    b = comp.shape[0]
    comp_feat = model.composition_branch(comp)                       # (b, 32)
    presence = torch.ones(b, 2, device=comp.device)                  # [image present, composition present] = 1, 1
    combined = torch.cat([img_feat.expand(b, -1), comp_feat, presence], dim=1)   # (b, 1280 + 32 + 2)
    return model.fusion(combined)                                    # (b, 4)


def check_fast_path(model, image_tensor, img_feat, X, means, stds, n=8):
    """Proof that the shortcut equals the full model on n real compositions. Returns the max difference."""
    comp = torch.from_numpy((X[:n] - means) / stds).float().to(DEVICE)
    b = comp.shape[0]
    ones = torch.ones(b, device=DEVICE)
    with torch.no_grad():
        full = model(image_tensor.to(DEVICE).expand(b, -1, -1, -1), comp, ones, ones)
        fast = fast_forward(model, img_feat, comp)
    diff = (full - fast).abs().max().item()
    if diff > 1e-3:
        raise RuntimeError(f"Fast path differs from the full model (max diff {diff}). Do not use these results.")
    return diff


def make_predict_fn(model, img_feat, means, stds):
    """Prediction function for ONE explained row: perturbed raw composition + that row's fixed image features."""

    def predict_fn(x):
        x = np.asarray(x, dtype=np.float32)
        outputs = []
        for start in range(0, len(x), CHUNK):
            part = x[start:start + CHUNK]
            comp = torch.from_numpy((part - means) / stds).float().to(DEVICE)   # raw -> standardized
            with torch.no_grad():
                out = fast_forward(model, img_feat, comp)                        # image part is reused, not recomputed
            outputs.append(out.detach().cpu().numpy())
        return np.concatenate(outputs, axis=0)

    return predict_fn


def to_elements_by_properties(sv, n_elements, n_props):
    """Different shap versions return different layouts for one explained row. Return shape (21, 4)."""
    if isinstance(sv, list):                                   # list of 4 arrays, each (1, 21)
        arr = np.stack([np.asarray(v)[0] for v in sv], axis=-1)
    else:
        arr = np.asarray(sv)
        if arr.ndim == 3:                                      # (1, 21, 4)
            arr = arr[0]
        elif arr.ndim == 2 and arr.shape == (n_props, n_elements):
            arr = arr.T
    if arr.shape != (n_elements, n_props):
        raise ValueError(f"Unexpected SHAP output shape {arr.shape}")
    return arr


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="tiny test: 3 alloys, 1 seed, few coalitions")
    args = parser.parse_args()

    seeds, n_coal, n_bg = SEEDS, N_COALITIONS, N_BACKGROUND
    out_dir = OUT_DIR
    if args.quick:
        seeds, n_coal, n_bg = SEEDS[:1], 200, 5
        out_dir = OUT_DIR / "quick_test_v2"
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Device: {DEVICE} | seeds: {seeds} | coalitions: {n_coal} | background rows: {n_bg}")

    # ---------------- data and model (same preparation as the original script) ----------------
    manifest = pd.read_csv(first_existing(MANIFEST_CANDIDATES, "dataset_manifest.csv"))
    manifest = manifest.dropna(subset=TARGET_COLUMNS).reset_index(drop=True)
    composition_columns = get_composition_columns(manifest)
    comp_means, comp_stds = fit_composition_stats(manifest, composition_columns)
    means = np.asarray(comp_means, dtype=np.float32)
    stds = np.asarray(comp_stds, dtype=np.float32)
    stds = np.where(stds == 0, 1.0, stds)
    element_names = [c.replace("_raw", "") for c in composition_columns]

    model = MultimodalModel().to(DEVICE)
    model.load_state_dict(torch.load(first_existing(CHECKPOINT_CANDIDATES, "multimodal_final.pt"), map_location=DEVICE))
    model.eval()

    X = manifest[composition_columns].values.astype(np.float32)        # (rows, 21) raw composition

    # ---------------- which rows are explained: the first row of every alloy ----------------
    explain_idx = manifest.groupby("Alloy").head(1).index.to_numpy()
    if args.quick:
        explain_idx = explain_idx[:3]
    explained = manifest.loc[explain_idx, ["Alloy", "image_path"]].copy()
    explained.insert(0, "manifest_row", explain_idx)
    explained.to_csv(out_dir / "explained_rows.csv", index=False)
    print(f"Explaining {len(explain_idx)} rows, one per alloy. X shape {X.shape} -> explained {X[explain_idx].shape}")

    settings = dict(seeds=seeds, coalitions=n_coal, background_rows=n_bg, explained_rows=int(len(explain_idx)),
                    explained_per_alloy="first manifest row of each alloy, with its own image",
                    image="that row's own image, held fixed while composition is perturbed",
                    output_units="raw model output = standardized targets (z-scores), as in the original script", speedup="image features computed once per alloy; fast path verified against the full model", elements=element_names,
                    properties=list(TARGET_COLUMNS), shap_version=shap.__version__, torch_version=torch.__version__)
    (out_dir / "run_settings.json").write_text(json.dumps(settings, indent=2))

    importance_rows = []
    for seed in seeds:
        out_file = out_dir / f"shap_values_seed{seed}.npy"
        if out_file.exists():
            print(f"Seed {seed}: already done, skipping (delete {out_file.name} to redo)")
            arr = np.load(out_file)
        else:
            set_all_seeds(seed)
            rng = np.random.default_rng(seed)
            background = X[np.sort(rng.choice(len(X), size=min(n_bg, len(X)), replace=False))]
            arr = np.zeros((len(explain_idx), len(element_names), len(TARGET_COLUMNS)), dtype=np.float64)
            t0 = time.time()
            for k, row in enumerate(explain_idx):
                image_tensor = load_image_tensor(manifest.loc[row, "image_path"])
                img_feat = image_features_once(model, image_tensor)                        # (1, 1280), computed once
                max_diff = check_fast_path(model, image_tensor, img_feat, X, means, stds)  # shortcut == full model?
                explainer = shap.KernelExplainer(make_predict_fn(model, img_feat, means, stds), background)
                np.random.seed(seed * 1000 + int(row))             # fixed coalition sampling for this row
                sv = explainer.shap_values(X[row:row + 1], nsamples=n_coal, silent=True)
                arr[k] = to_elements_by_properties(sv, len(element_names), len(TARGET_COLUMNS))
                print(f"  seed {seed}: {k + 1}/{len(explain_idx)} done ({manifest.loc[row, 'Alloy']}), "
                      f"{time.time() - t0:.0f}s elapsed, fast-path check diff {max_diff:.1e}", flush=True)
            np.save(out_file, arr)
            print(f"Seed {seed}: saved {out_file.name} with shape {arr.shape}")

        imp = np.abs(arr).mean(axis=0)                                  # (21, 4): mean |SHAP| over explained rows
        for j, prop in enumerate(TARGET_COLUMNS):
            for i, el in enumerate(element_names):
                importance_rows.append(dict(seed=seed, property=prop, element=el, mean_abs_shap=float(imp[i, j])))

    pd.DataFrame(importance_rows).to_csv(out_dir / "shap_importance_by_seed.csv", index=False)
    print("\nShape journey: manifest rows", X.shape, "-> explained rows", X[explain_idx].shape,
          "-> SHAP per seed", arr.shape, "(alloys, elements, properties)")
    print("Finished. Outputs in:", out_dir)


if __name__ == "__main__":
    main()
