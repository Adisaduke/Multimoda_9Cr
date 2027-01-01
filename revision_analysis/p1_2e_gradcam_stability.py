"""
P1.2 (step B) - How stable and how specific are the Grad-CAM heatmaps?

Reviewer 1 asked for the stability of the explanations to be quantified. This script reuses the project's own
Grad-CAM code (multimodal_explainability.py) and the SAME 20 images (random.seed(42)) as the paper, then:

  A) checks that the heatmaps recomputed here match the 80 heatmaps saved earlier (gradcam_raw),
  B) STABILITY: re-computes each heatmap after tiny image changes (noise, +-5 % brightness, small shift) and
     measures how much the heatmap changes,
  C) SPECIFICITY: compares the four property heatmaps of the same image with each other, and compares
     heatmaps of different images (a heatmap that looks the same for every image says little about the image),
  D) EDGE BIAS: how much of the heatmap sits in the outer frame of the image.

WHERE TO PUT IT : <project root>/revision_analysis/p1_2e_gradcam_stability.py
HOW TO RUN      : python revision_analysis/p1_2e_gradcam_stability.py --quick     (2 images, test)
                  python revision_analysis/p1_2e_gradcam_stability.py             (all 20 images; GPU helps)
OUTPUTS         : outputs/reports/revision/p1_2e_gradcam_stability/*.csv  (small files, send these)
"""
import argparse
import importlib.util
import random
import sys
import os
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
os.chdir(PROJECT_ROOT)

OUT_DIR = Path("outputs/reports/revision/p1_2e_gradcam_stability")
CHECKPOINT_CANDIDATES = ["checkpoints/multimodal_final.pt", "outputs/checkpoints/multimodal_final.pt"]
RAW_DIR_CANDIDATES = ["outputs/reports/gradcam_raw", "outputs/reports/multimodal_explainability/gradcam_raw"]
BORDER_FRAC = 0.10          # outer 10 % of the image on every side counts as the "edge frame"
TOP_FRAC = 0.20             # "where the model looks" = the hottest 20 % of pixels


def load_project_module():
    """Import the project's multimodal_explainability.py wherever it sits (its main() is guarded, so nothing runs)."""
    hits = sorted(PROJECT_ROOT.glob("**/multimodal_explainability.py"))
    if not hits:
        raise FileNotFoundError("multimodal_explainability.py not found in the project folder")
    spec = importlib.util.spec_from_file_location("multimodal_explainability", hits[0])
    mod = importlib.util.module_from_spec(spec)
    sys.modules["multimodal_explainability"] = mod
    spec.loader.exec_module(mod)
    print("Using project code from:", hits[0])
    return mod


def corr(a, b):
    a, b = a.ravel().astype(np.float64), b.ravel().astype(np.float64)
    if a.std() < 1e-12 or b.std() < 1e-12:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


def top_iou(a, b, frac=TOP_FRAC):
    """Overlap of the hottest 20 % pixels of two heatmaps (1 = same region, about 0.11 = unrelated)."""
    ta, tb = a >= np.quantile(a, 1 - frac), b >= np.quantile(b, 1 - frac)
    return float((ta & tb).sum() / max((ta | tb).sum(), 1))


def border_share(cam, frac=BORDER_FRAC):
    h, w = cam.shape
    bh, bw = int(h * frac), int(w * frac)
    inner = cam[bh:h - bh, bw:w - bw].sum()
    total = cam.sum() + 1e-12
    return float(1 - inner / total)         # share of heatmap mass in the outer frame (frame covers 36 % of the area)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    mod = load_project_module()
    for c in CHECKPOINT_CANDIDATES:                       # make sure the project loader finds the checkpoint
        if Path(c).exists():
            mod.CHECKPOINT = c
            break
    manifest, target_stats, comp_cols, comp_means, comp_stds, composition, model = mod.load_everything()
    device = mod.DEVICE
    model = model.to(device)
    model.eval()
    gradcam = mod.GradCAM(model, model.image_branch.features[-1])
    comp_all = torch.tensor(composition, dtype=torch.float32, device=device)
    props = list(mod.TARGET_COLUMNS)

    # the same 20 images as the paper
    random.seed(42)
    n_images = min(mod.N_GRADCAM_IMAGES, len(manifest))
    indices = random.sample(range(len(manifest)), n_images)
    if args.quick:
        indices = indices[:2]
    print(f"Images: {len(indices)} | properties: {len(props)} | device: {device}")

    raw_dir = next((Path(c) for c in RAW_DIR_CANDIDATES if Path(c).exists()), None)
    ones = torch.ones(1, device=device)

    def cams_for(image_tensor, comp):
        out = []
        for t in range(len(props)):
            cam, _ = gradcam.generate(image_tensor, comp, ones, ones, t)
            out.append(cam)
        return out                                        # 4 heatmaps, each (H, W)

    def noise(frac):
        return lambda x, g: x + torch.randn(x.shape, generator=g, device=x.device) * frac * (x.max() - x.min())

    perturbations = {
        "control_identical_input": lambda x, g: x.clone(),            # nothing changed: should give correlation 1
        "noise_0.5pct": noise(0.005),
        "noise_1pct": noise(0.01),
        "noise_2pct": noise(0.02),
        "brightness_plus5pct": lambda x, g: x * 1.05,
        "brightness_minus5pct": lambda x, g: x * 0.95,
        "shift_2pct": lambda x, g: torch.roll(x, shifts=(max(1, int(x.shape[-2] * 0.02)), max(1, int(x.shape[-1] * 0.02))), dims=(-2, -1)),
    }

    # which images did the paper's saved heatmaps use?
    if raw_dir is not None:
        import re
        saved_ids = sorted({int(m.group(1)) for f in raw_dir.glob("image_*_cam.npy") if (m := re.match(r"image_(\d+)_", f.name))})
        print(f"Saved heatmaps in {raw_dir}: {len(list(raw_dir.glob('image_*_cam.npy')))} files, image indices: {saved_ids}")
        print(f"Images in this run that also have a saved heatmap: {sorted(set(indices) & set(saved_ids))}")

    original, rows_pert, rows_check = {}, [], []
    gen = torch.Generator(device=device)
    for n, idx in enumerate(indices, start=1):
        arr = np.load(mod.normalize_path(manifest.iloc[idx]["image_path"])).astype(np.float32)
        if arr.ndim == 2:
            arr = np.stack([arr, arr, arr], axis=-1)
        img = torch.from_numpy(arr).permute(2, 0, 1).contiguous().unsqueeze(0).to(device)
        comp = comp_all[idx].unsqueeze(0)

        base = cams_for(img, comp)
        original[idx] = base
        # A) does it reproduce the heatmaps saved earlier?
        if raw_dir is not None:
            for t, pname in enumerate(props):
                f = raw_dir / f"image_{idx:03d}_{mod.safe_property_name(pname)}_cam.npy"
                if f.exists():
                    rows_check.append(dict(image=idx, property=pname, corr_with_saved=corr(base[t], np.load(f))))
        # B) stability under tiny perturbations
        for pert_name, fn in perturbations.items():
            gen.manual_seed(1000 + idx)
            pert = cams_for(fn(img, gen), comp)
            for t, pname in enumerate(props):
                rows_pert.append(dict(image=idx, property=pname, perturbation=pert_name,
                                      pearson=corr(base[t], pert[t]), top20_iou=top_iou(base[t], pert[t])))
        print(f"  image {idx:3d} done ({n}/{len(indices)})", flush=True)

    pert_df = pd.DataFrame(rows_pert)
    pert_df.to_csv(OUT_DIR / "gradcam_perturbation_stability.csv", index=False)
    if rows_check:
        pd.DataFrame(rows_check).to_csv(OUT_DIR / "gradcam_reproduces_saved.csv", index=False)

    # C) specificity: different properties of the same image, and different images with the same property
    rows_spec = []
    for idx, cams in original.items():
        for (a, b) in combinations(range(len(props)), 2):
            rows_spec.append(dict(kind="same image, two properties", image=idx, pair=f"{props[a]} | {props[b]}",
                                  pearson=corr(cams[a], cams[b]), top20_iou=top_iou(cams[a], cams[b])))
    keys = list(original.keys())
    for t, pname in enumerate(props):
        for i, j in combinations(keys, 2):
            rows_spec.append(dict(kind="same property, two images", image=f"{i}|{j}", pair=pname,
                                  pearson=corr(original[i][t], original[j][t]), top20_iou=top_iou(original[i][t], original[j][t])))
    spec_df = pd.DataFrame(rows_spec)
    spec_df.to_csv(OUT_DIR / "gradcam_specificity.csv", index=False)

    # D) edge bias
    edge_df = pd.DataFrame([dict(image=idx, property=props[t], border_share=border_share(c)) for idx, cams in original.items()
                            for t, c in enumerate(cams)])
    edge_df.to_csv(OUT_DIR / "gradcam_edge_share.csv", index=False)

    # ---- short summary ----
    pd.set_option("display.width", 200)
    print("\n== B) stability under small image changes (1 = identical heatmap)")
    print(pert_df.groupby("perturbation")[["pearson", "top20_iou"]].agg(["mean", "min"]).round(3))
    print("  share of cases with correlation above 0.8:", round(float((pert_df.pearson > 0.8).mean()), 3))
    print("\n== C) specificity")
    print(spec_df.groupby("kind")[["pearson", "top20_iou"]].agg(["mean", "min", "max"]).round(3))
    print("\n== D) edge frame share of heatmap mass (frame covers 36% of the area): mean",
          round(float(edge_df.border_share.mean()), 3))
    if rows_check:
        print("\n== A) recomputed vs saved heatmaps, min correlation:", round(float(pd.DataFrame(rows_check).corr_with_saved.min()), 4))
    print("\nSaved small CSV files in", OUT_DIR)


if __name__ == "__main__":
    main()
