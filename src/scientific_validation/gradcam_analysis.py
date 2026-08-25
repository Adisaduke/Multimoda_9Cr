"""
Grad-CAM Analysis — Final Image Model

Uses:
    checkpoints/image_final.pt

Produces Grad-CAM heatmaps showing which microstructure regions
influenced the image-only model's predictions.

Run:
    python -m src.explainability.gradcam_analysis

Designed for GPU, but will fall back to CPU.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

from src.ablation.image_only import (
    ImageOnlyDataset,
    EfficientNetImageOnlyModel,
    compute_target_stats,
    TARGET_COLUMNS,
)

from src.utils.device import get_device


# ============================================================
# CONFIG
# ============================================================

DEVICE = get_device()

MANIFEST_PATH = "data/metadata/dataset_manifest.csv"
CHECKPOINT_PATH = "checkpoints/image_final.pt"

OUTPUT_DIR = Path("outputs/reports/gradcam")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------
# RAW CAM ARRAYS (added for Phase 12 image-only vs multimodal
# edge-artifact comparison)
#
# save_heatmap() only ever wrote the colorized overlay PNG; the
# raw 0-1 activation array was computed but discarded. This
# folder stores that raw array too, one .npy per (image, target),
# so it can be run through the same ring/edge classifier used on
# the multimodal model's heatmaps, for a direct comparison.
# ------------------------------------------------------------

CAM_ARRAY_DIR = Path("outputs/reports/gradcam_raw")
CAM_ARRAY_DIR.mkdir(parents=True, exist_ok=True)

N_IMAGES = 20


# ============================================================
# GRAD-CAM
# ============================================================

class GradCAM:
    """
    Grad-CAM for the final EfficientNet image model.
    """

    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer

        self.activations = None
        self.gradients = None

        self.forward_handle = target_layer.register_forward_hook(
            self._save_activation
        )

        self.backward_handle = target_layer.register_full_backward_hook(
            self._save_gradient
        )

    def _save_activation(self, module, inputs, output):
        self.activations = output

    def _save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0]

    def generate(self, image, target_index):
        """
        Generate Grad-CAM for one target property.

        image:
            Tensor shape [1, C, H, W]

        target_index:
            0 = Yield Stress
            1 = UTS
            2 = Elongation
            3 = Reduction Area
        """

        self.model.zero_grad(set_to_none=True)

        output = self.model(image)

        target = output[0, target_index]

        target.backward()

        activations = self.activations
        gradients = self.gradients

        # Global-average-pool gradients over spatial dimensions
        weights = gradients.mean(
            dim=(2, 3),
            keepdim=True,
        )

        # Weighted combination of feature maps
        cam = (weights * activations).sum(dim=1)

        # Only positive influence
        cam = F.relu(cam)

        # Resize CAM to image dimensions
        cam = F.interpolate(
            cam.unsqueeze(1),
            size=image.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )

        cam = cam.squeeze()

        # Normalize to 0–1
        cam_min = cam.min()
        cam_max = cam.max()

        if (cam_max - cam_min) > 1e-8:
            cam = (cam - cam_min) / (
                cam_max - cam_min
            )
        else:
            cam = torch.zeros_like(cam)

        return cam.detach().cpu().numpy(), output.detach().cpu()

    def close(self):
        self.forward_handle.remove()
        self.backward_handle.remove()


# ============================================================
# LOAD MODEL
# ============================================================

def load_model():

    model = EfficientNetImageOnlyModel().to(DEVICE)

    state_dict = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE,
    )

    model.load_state_dict(state_dict)

    model.eval()

    return model


# ============================================================
# LOAD DATA
# ============================================================

def load_data():

    manifest = pd.read_csv(MANIFEST_PATH)

    manifest = manifest.dropna(
        subset=TARGET_COLUMNS
    ).reset_index(drop=True)

    target_stats = compute_target_stats(manifest)

    dataset = ImageOnlyDataset(
        manifest,
        target_stats,
        augment=False,
    )

    return manifest, dataset, target_stats


# ============================================================
# SAVE HEATMAP
# ============================================================

def save_heatmap(
    image_tensor,
    cam,
    output,
    target,
    image_index,
    target_name,
):

    image = image_tensor.detach().cpu()

    # Convert CHW → HWC
    image = image.permute(1, 2, 0).numpy()

    # Normalize image for display
    image = image - image.min()

    if image.max() > 0:
        image = image / image.max()

    # SEM images may have one channel
    if image.shape[-1] == 1:
        image = image[:, :, 0]

    fig, ax = plt.subplots(figsize=(7, 7))

    if image.ndim == 2:
        ax.imshow(
            image,
            cmap="gray",
        )
    else:
        ax.imshow(image)

    ax.imshow(
        cam,
        cmap="jet",
        alpha=0.45,
    )

    ax.set_title(
        f"{target_name}\n"
        f"True: {target:.2f} | "
        f"Predicted: {output:.2f}"
    )

    ax.axis("off")

    safe_name = (
        target_name
        .replace(",", "")
        .replace("[", "")
        .replace("]", "")
        .replace(" ", "_")
        .replace("%", "pct")
    )

    # ----------------------------------------------------------
    # Save RAW CAM array (added for Phase 12)
    #
    # Same array used for the overlay below, saved before it gets
    # colorized, so it can be analyzed quantitatively.
    # ----------------------------------------------------------

    cam_array_filename = (
        CAM_ARRAY_DIR
        / f"image_{image_index:03d}_{safe_name}_cam.npy"
    )

    np.save(
        cam_array_filename,
        cam,
    )

    filename = (
        OUTPUT_DIR
        / f"image_{image_index:03d}_{safe_name}.png"
    )

    plt.tight_layout()
    plt.savefig(
        filename,
        dpi=200,
        bbox_inches="tight",
    )
    plt.close(fig)

    return filename, cam_array_filename


# ============================================================
# MAIN
# ============================================================

def run_gradcam():

    print("=" * 70)
    print("GRAD-CAM — FINAL IMAGE MODEL")
    print("=" * 70)

    print(f"Device: {DEVICE}")
    print(f"Checkpoint: {CHECKPOINT_PATH}")

    if not Path(CHECKPOINT_PATH).exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {CHECKPOINT_PATH}"
        )

    manifest, dataset, target_stats = load_data()

    model = load_model()

    # EfficientNet-B0 final convolutional feature block.
    #
    # The image-only model uses EfficientNet as its backbone.
    # features[-1] is the final convolutional block before
    # global pooling.
    target_layer = model.network.features[-1]
    gradcam = GradCAM(
        model,
        target_layer,
    )

    # --------------------------------------------------------
    # Select images
    # --------------------------------------------------------

    n = min(
        N_IMAGES,
        len(dataset),
    )

    print(f"Generating Grad-CAM for {n} images...")

    all_results = []

    for image_index in range(n):

        image, target = dataset[image_index]

        image_batch = image.unsqueeze(0).to(DEVICE)

        # ----------------------------------------------------
        # One explanation per target property
        # ----------------------------------------------------

        for target_index, target_name in enumerate(
            TARGET_COLUMNS
        ):

            cam, prediction = gradcam.generate(
                image_batch,
                target_index,
            )

            prediction_real = (
                prediction[0, target_index].item()
                * target_stats[target_name][1]
                + target_stats[target_name][0]
            )

            target_real = (
                target[target_index].item()
                * target_stats[target_name][1]
                + target_stats[target_name][0]
            )

            heatmap_file, cam_array_file = save_heatmap(
                image,
                cam,
                prediction_real,
                target_real,
                image_index,
                target_name,
            )

            all_results.append(
                {
                    "image_index": image_index,
                    "target": target_name,
                    "true_value": target_real,
                    "predicted_value": prediction_real,
                    "png_file": str(heatmap_file),
                    "cam_array_file": str(cam_array_file),
                }
            )

        print(
            f"Processed image "
            f"{image_index + 1}/{n}"
        )

    gradcam.close()

    # --------------------------------------------------------
    # Save numerical summary
    # --------------------------------------------------------

    results_df = pd.DataFrame(all_results)

    results_path = (
        OUTPUT_DIR / "gradcam_predictions.csv"
    )

    results_df.to_csv(
        results_path,
        index=False,
    )

    print()
    print("=" * 70)
    print("GRAD-CAM COMPLETE")
    print("=" * 70)

    print(
        f"Heatmaps saved to: {OUTPUT_DIR}"
    )

    print(
        f"Raw CAM arrays saved to: {CAM_ARRAY_DIR}"
    )

    print(
        f"Results saved to: {results_path}"
    )


if __name__ == "__main__":
    run_gradcam()