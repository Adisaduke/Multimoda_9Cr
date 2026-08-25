"""
Multimodal Explainability — Phase 11

Final multimodal explainability:

    SHAP
        -> composition contribution

    Grad-CAM
        -> image / microstructure contribution

Uses:
    checkpoints/multimodal_final.pt

Outputs:

    outputs/reports/multimodal_explainability/
        shap_values.npy
        shap_importance.csv

        gradcam/
            image_XXX_PROPERTY.png
            gradcam_predictions.csv
"""

from pathlib import Path
import random

import numpy as np
import pandas as pd
import torch
import shap
import matplotlib.pyplot as plt

from src.models.multimodal_model import (
    MultimodalModel,
    TARGET_COLUMNS,
    get_composition_columns,
    fit_composition_stats,
    standardize_composition,
    compute_target_stats,
    destandardize_targets,
    normalize_path,
)


# ============================================================
# CONFIG
# ============================================================

CHECKPOINT = "checkpoints/multimodal_final.pt"

OUTPUT_ROOT = Path(
    "outputs/reports/multimodal_explainability"
)

GRADCAM_ROOT = OUTPUT_ROOT / "gradcam"

# ------------------------------------------------------------
# RAW CAM ARRAYS (added for Phase 12 ring/donut pattern check)
#
# save_gradcam_png() only ever wrote the colorized overlay PNG;
# the raw 0-1 activation array was computed but discarded. This
# folder stores that raw array too, one .npy per (image, property),
# so it can be analyzed quantitatively without re-running the model.
# ------------------------------------------------------------

CAM_ARRAY_ROOT = OUTPUT_ROOT / "gradcam_raw"

# ------------------------------------------------------------
# SHAP SETTINGS
# ------------------------------------------------------------

N_SHAP_BACKGROUND = 10
N_SHAP_SAMPLES = 20
SHAP_NSAMPLES = 20

# ------------------------------------------------------------
# GRAD-CAM SETTINGS
# ------------------------------------------------------------

N_GRADCAM_IMAGES = 20

# ------------------------------------------------------------
# DEVICE
# ------------------------------------------------------------

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print(
    f"Using GPU: {torch.cuda.get_device_name(0)}"
    if torch.cuda.is_available()
    else "Using CPU"
)


# ============================================================
# LOAD DATA + MODEL
# ============================================================

def load_everything():

    # --------------------------------------------------------
    # Load manifest
    # --------------------------------------------------------

    manifest = pd.read_csv(
        "data/metadata/dataset_manifest.csv"
    )

    # --------------------------------------------------------
    # Remove rows with missing target values
    # --------------------------------------------------------

    manifest = manifest.dropna(
        subset=TARGET_COLUMNS
    ).reset_index(drop=True)

    # --------------------------------------------------------
    # Target statistics
    # --------------------------------------------------------

    target_stats = compute_target_stats(
        manifest
    )

    # --------------------------------------------------------
    # Composition columns
    # --------------------------------------------------------

    composition_columns = get_composition_columns(
        manifest
    )

    # --------------------------------------------------------
    # Fit composition standardization statistics
    # --------------------------------------------------------

    composition_means, composition_stds = (
        fit_composition_stats(
            manifest,
            composition_columns
        )
    )

    # --------------------------------------------------------
    # Standardized composition used by model
    # --------------------------------------------------------

    composition = standardize_composition(
        manifest,
        composition_columns,
        composition_means,
        composition_stds
    )

    # --------------------------------------------------------
    # Load model
    # --------------------------------------------------------

    model = MultimodalModel().to(DEVICE)

    state = torch.load(
        CHECKPOINT,
        map_location=DEVICE
    )

    model.load_state_dict(
        state
    )

    model.eval()

    return (
        manifest,
        target_stats,
        composition_columns,
        composition_means,
        composition_stds,
        composition,
        model,
    )


# ============================================================
# SHAP — COMPOSITION BRANCH
# ============================================================

def run_shap(
    model,
    manifest,
    target_stats,
    composition_columns,
    composition_means,
    composition_stds,
    background_size=30,
    explain_size=50,
    nsamples=50,
):

    print("\n" + "=" * 70)
    print("MULTIMODAL SHAP — COMPOSITION BRANCH")
    print("=" * 70)

    # ========================================================
    # REPRODUCIBILITY
    # ========================================================

    SHAP_SEED = 42

    print(
        f"SHAP random seed: {SHAP_SEED}"
    )

    # --------------------------------------------------------
    # Seed Python
    # --------------------------------------------------------

    random.seed(
        SHAP_SEED
    )

    # --------------------------------------------------------
    # Seed NumPy
    # --------------------------------------------------------

    np.random.seed(
        SHAP_SEED
    )

    # --------------------------------------------------------
    # Seed PyTorch
    # --------------------------------------------------------

    torch.manual_seed(
        SHAP_SEED
    )

    if torch.cuda.is_available():

        torch.cuda.manual_seed(
            SHAP_SEED
        )

        torch.cuda.manual_seed_all(
            SHAP_SEED
        )

    # --------------------------------------------------------
    # Deterministic PyTorch operations where possible
    # --------------------------------------------------------

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    # ========================================================
    # SHAP RUNS ON CPU
    # ========================================================

    model = model.cpu()
    model.eval()

    # ========================================================
    # RAW COMPOSITION
    # ========================================================

    X = (
        manifest[
            composition_columns
        ]
        .values
        .astype(np.float32)
    )

    # ========================================================
    # COMPOSITION STANDARDIZATION STATISTICS
    # ========================================================

    means = np.asarray(
        composition_means,
        dtype=np.float32
    )

    stds = np.asarray(
        composition_stds,
        dtype=np.float32
    )

    # --------------------------------------------------------
    # Protect against zero standard deviation
    # --------------------------------------------------------

    stds = np.where(
        stds == 0,
        1.0,
        stds
    )

    # ========================================================
    # CHECK REQUESTED SAMPLE SIZES
    # ========================================================

    background_size = min(
        background_size,
        len(X)
    )

    explain_size = min(
        explain_size,
        len(X)
    )

    # ========================================================
    # FIXED BACKGROUND SELECTION
    # ========================================================
    #
    # We deliberately DO NOT use:
    #
    #     shap.sample(...)
    #
    # here.
    #
    # Instead we choose the exact same rows every run using
    # a dedicated seeded random generator.
    #
    # ========================================================

    rng = np.random.default_rng(
        SHAP_SEED
    )

    background_indices = rng.choice(
        len(X),
        size=background_size,
        replace=False
    )

    background_indices = np.sort(
        background_indices
    )

    background = X[
        background_indices
    ]

    # ========================================================
    # FIXED EXPLANATION SAMPLES
    # ========================================================
    #
    # These are deliberately the first N rows.
    #
    # Therefore the exact same samples are explained every
    # time.
    #
    # ========================================================

    X_explain = X[
        :explain_size
    ]

    print(
        f"Background samples: {background_size}"
    )

    print(
        f"Explaining samples: {explain_size}"
    )

    print(
        f"SHAP evaluations per sample: {nsamples}"
    )

    print(
        "SHAP device: CPU"
    )

    print(
        "Background indices:",
        background_indices.tolist()
    )

    # ========================================================
    # FIXED IMAGE
    # ========================================================
    #
    # We explain composition while keeping the image
    # modality fixed.
    #
    # ========================================================

    first_image_path = normalize_path(
        manifest.iloc[0]["image_path"]
    )

    image_array = np.load(
        first_image_path
    ).astype(np.float32)

    # --------------------------------------------------------
    # Ensure image has 3 channels
    # --------------------------------------------------------

    if image_array.ndim == 2:

        image_array = np.stack(
            [
                image_array,
                image_array,
                image_array
            ],
            axis=-1
        )

    # --------------------------------------------------------
    # HWC -> CHW
    # --------------------------------------------------------

    image_tensor = (
        torch.from_numpy(
            image_array
        )
        .permute(
            2,
            0,
            1
        )
        .unsqueeze(0)
        .float()
    )

    # ========================================================
    # SHAP PREDICTION FUNCTION
    # ========================================================

    def predict_fn(x):

        x = np.asarray(
            x,
            dtype=np.float32
        )

        batch_size = x.shape[0]

        # ----------------------------------------------------
        # SHAP perturbs RAW composition values.
        #
        # The trained model expects standardized composition.
        #
        # Therefore:
        #
        # raw composition
        #       ↓
        # standardization
        #       ↓
        # multimodal model
        #
        # ----------------------------------------------------

        x_standardized = (
            x - means
        ) / stds

        composition_tensor = (
            torch.from_numpy(
                x_standardized
            )
            .float()
        )

        # ----------------------------------------------------
        # Keep the image fixed
        # ----------------------------------------------------

        images = image_tensor.repeat(
            batch_size,
            1,
            1,
            1
        )

        # ----------------------------------------------------
        # Both modalities are present
        # ----------------------------------------------------

        image_present = torch.ones(
            batch_size
        )

        composition_present = torch.ones(
            batch_size
        )

        # ----------------------------------------------------
        # Model prediction
        # ----------------------------------------------------

        with torch.no_grad():

            output = model(
                images,
                composition_tensor,
                image_present,
                composition_present
            )

        return output.numpy()

    # ========================================================
    # KERNEL EXPLAINER
    # ========================================================

    print(
        "\nCreating KernelExplainer..."
    )

    # --------------------------------------------------------
    # Reset random generators immediately before SHAP
    # --------------------------------------------------------
    #
    # KernelSHAP internally performs random coalition
    # sampling when nsamples is not exhaustive.
    #
    # We therefore reset the seeds immediately before the
    # actual SHAP computation.
    # --------------------------------------------------------

    random.seed(
        SHAP_SEED
    )

    np.random.seed(
        SHAP_SEED
    )

    torch.manual_seed(
        SHAP_SEED
    )

    explainer = shap.KernelExplainer(
        predict_fn,
        background
    )

    print(
        "Running SHAP..."
    )

    # ========================================================
    # ACTUAL SHAP COMPUTATION
    # ========================================================

    # --------------------------------------------------------
    # Reset NumPy immediately before shap_values.
    #
    # This is important because KernelSHAP uses NumPy's
    # random number generator internally.
    # --------------------------------------------------------

    np.random.seed(
        SHAP_SEED
    )

    random.seed(
        SHAP_SEED
    )

    shap_values = explainer.shap_values(
        X_explain,
        nsamples=nsamples
    )

    # ========================================================
    # NORMALIZE SHAP OUTPUT FORMAT
    # ========================================================

    if isinstance(
        shap_values,
        list
    ):

        shap_values_list = [
            np.asarray(
                values
            )
            for values in shap_values
        ]

    else:

        shap_array = np.asarray(
            shap_values
        )

        # ----------------------------------------------------
        # Newer SHAP format:
        #
        # samples × features × outputs
        # ----------------------------------------------------

        if shap_array.ndim == 3:

            shap_values_list = [
                shap_array[:, :, i]
                for i in range(
                    shap_array.shape[2]
                )
            ]

        # ----------------------------------------------------
        # Single-output case
        # ----------------------------------------------------

        elif shap_array.ndim == 2:

            shap_values_list = [
                shap_array
            ]

        else:

            raise ValueError(
                "Unexpected SHAP output shape: "
                f"{shap_array.shape}"
            )

    # ========================================================
    # VALIDATE NUMBER OF OUTPUTS
    # ========================================================

    if len(shap_values_list) != len(
        TARGET_COLUMNS
    ):

        raise ValueError(
            "Number of SHAP outputs does not match "
            "TARGET_COLUMNS.\n"
            f"SHAP outputs: {len(shap_values_list)}\n"
            f"Targets: {len(TARGET_COLUMNS)}"
        )

    # ========================================================
    # VALIDATE SHAP SHAPES
    # ========================================================

    for output_index, values in enumerate(
        shap_values_list
    ):

        expected_shape = (
            explain_size,
            len(composition_columns)
        )

        if values.shape != expected_shape:

            raise ValueError(
                f"Unexpected SHAP shape for "
                f"{TARGET_COLUMNS[output_index]}.\n"
                f"Expected: {expected_shape}\n"
                f"Received: {values.shape}"
            )

    # ========================================================
    # SAVE RAW SHAP VALUES
    # ========================================================

    OUTPUT_ROOT.mkdir(
        parents=True,
        exist_ok=True
    )

    shap_array_for_save = np.stack(
        shap_values_list,
        axis=0
    )

    shap_file = (
        OUTPUT_ROOT
        / "shap_values.npy"
    )

    np.save(
        shap_file,
        shap_array_for_save
    )

    # ========================================================
    # FEATURE IMPORTANCE
    # ========================================================

    element_names = [
        column.replace(
            "_raw",
            ""
        )
        for column in composition_columns
    ]

    importance_rows = []

    print("\n" + "=" * 70)
    print("COMPOSITION SHAP IMPORTANCE")
    print("=" * 70)

    # ========================================================
    # EACH MECHANICAL PROPERTY
    # ========================================================

    for output_index, target_name in enumerate(
        TARGET_COLUMNS
    ):

        values = shap_values_list[
            output_index
        ]

        # ----------------------------------------------------
        # Mean absolute SHAP
        # ----------------------------------------------------

        importance = np.abs(
            values
        ).mean(
            axis=0
        )

        ranking = sorted(
            zip(
                element_names,
                importance
            ),
            key=lambda item: -item[1]
        )

        print(
            f"\n{target_name} — top 10 elements:"
        )

        for element, value in ranking[:10]:

            print(
                f"  {element}: {value:.6f}"
            )

        # ----------------------------------------------------
        # Save all features
        # ----------------------------------------------------

        for element, value in ranking:

            importance_rows.append(
                {
                    "property": target_name,
                    "element": element,
                    "mean_abs_shap": float(
                        value
                    )
                }
            )

    # ========================================================
    # SAVE IMPORTANCE TABLE
    # ========================================================

    importance_df = pd.DataFrame(
        importance_rows
    )

    importance_file = (
        OUTPUT_ROOT
        / "shap_importance.csv"
    )

    importance_df.to_csv(
        importance_file,
        index=False
    )

    # ========================================================
    # SAVE REPRODUCIBILITY CONFIG
    # ========================================================

    reproducibility_file = (
        OUTPUT_ROOT
        / "shap_run_config.txt"
    )

    with open(
        reproducibility_file,
        "w"
    ) as file:

        file.write(
            "MULTIMODAL SHAP RUN CONFIGURATION\n"
        )

        file.write(
            "=================================\n"
        )

        file.write(
            f"Seed: {SHAP_SEED}\n"
        )

        file.write(
            f"Background samples: "
            f"{background_size}\n"
        )

        file.write(
            f"Explained samples: "
            f"{explain_size}\n"
        )

        file.write(
            f"SHAP nsamples: "
            f"{nsamples}\n"
        )

        file.write(
            f"Number of features: "
            f"{len(composition_columns)}\n"
        )

        file.write(
            f"Number of targets: "
            f"{len(TARGET_COLUMNS)}\n"
        )

        file.write(
            "Background indices: "
        )

        file.write(
            ",".join(
                map(
                    str,
                    background_indices.tolist()
                )
            )
        )

        file.write(
            "\n"
        )

    # ========================================================
    # COMPLETE
    # ========================================================

    print("\n")
    print("=" * 70)
    print("SHAP COMPLETE")
    print("=" * 70)

    print(
        "Raw SHAP values:",
        shap_file
    )

    print(
        "SHAP importance:",
        importance_file
    )

    print(
        "Run configuration:",
        reproducibility_file
    )

    return shap_array_for_save

# ============================================================
# GRAD-CAM
# ============================================================

class GradCAM:

    def __init__(
        self,
        model,
        target_layer
    ):

        self.model = model
        self.target_layer = target_layer

        self.activations = None
        self.gradients = None

        # ----------------------------------------------------
        # Forward hook
        # ----------------------------------------------------

        self.forward_handle = (
            target_layer.register_forward_hook(
                self.save_activation
            )
        )

        # ----------------------------------------------------
        # Backward hook
        # ----------------------------------------------------

        self.backward_handle = (
            target_layer.register_full_backward_hook(
                self.save_gradient
            )
        )

    # ========================================================
    # SAVE ACTIVATION
    # ========================================================

    def save_activation(
        self,
        module,
        inputs,
        output
    ):

        self.activations = output

    # ========================================================
    # SAVE GRADIENT
    # ========================================================

    def save_gradient(
        self,
        module,
        grad_input,
        grad_output
    ):

        self.gradients = grad_output[0]

    # ========================================================
    # GENERATE CAM
    # ========================================================

    def generate(
        self,
        image,
        composition,
        image_present,
        composition_present,
        target_index
    ):

        # ----------------------------------------------------
        # Clear previous gradients
        # ----------------------------------------------------

        self.model.zero_grad(
            set_to_none=True
        )

        # ----------------------------------------------------
        # Forward pass
        #
        # IMPORTANT:
        # This is the COMPLETE multimodal model.
        #
        # Image + composition enter the model together.
        # ----------------------------------------------------

        output = self.model(
            image,
            composition,
            image_present,
            composition_present
        )

        # ----------------------------------------------------
        # Select one mechanical property
        # ----------------------------------------------------

        score = output[
            0,
            target_index
        ]

        # ----------------------------------------------------
        # Backpropagate selected property
        # ----------------------------------------------------

        score.backward()

        # ----------------------------------------------------
        # Get activation maps
        # ----------------------------------------------------

        activations = self.activations

        # ----------------------------------------------------
        # Get gradients
        # ----------------------------------------------------

        gradients = self.gradients

        if activations is None:

            raise RuntimeError(
                "Grad-CAM activations were not captured."
            )

        if gradients is None:

            raise RuntimeError(
                "Grad-CAM gradients were not captured."
            )

        # ----------------------------------------------------
        # Global average pooling over spatial dimensions
        # ----------------------------------------------------

        weights = gradients.mean(
            dim=(2, 3),
            keepdim=True
        )

        # ----------------------------------------------------
        # Weighted activation maps
        # ----------------------------------------------------

        cam = (
            weights
            * activations
        ).sum(
            dim=1,
            keepdim=True
        )

        # ----------------------------------------------------
        # Keep positive influence
        # ----------------------------------------------------

        cam = torch.relu(
            cam
        )

        # ----------------------------------------------------
        # Resize CAM to original image size
        # ----------------------------------------------------

        cam = torch.nn.functional.interpolate(
            cam,
            size=image.shape[-2:],
            mode="bilinear",
            align_corners=False
        )

        # ----------------------------------------------------
        # Remove batch/channel dimensions
        # ----------------------------------------------------

        cam = cam[
            0,
            0
        ]

        # ----------------------------------------------------
        # Normalize 0 -> 1
        # ----------------------------------------------------

        cam_min = cam.min()
        cam_max = cam.max()

        cam = (
            cam - cam_min
        ) / (
            cam_max - cam_min + 1e-8
        )

        # ----------------------------------------------------
        # Return heatmap + prediction
        # ----------------------------------------------------

        return (
            cam.detach().cpu().numpy(),
            output.detach().cpu()
        )


# ============================================================
# IMAGE PREPARATION FOR DISPLAY
# ============================================================

def prepare_display_image(
    image_array
):

    image = np.asarray(
        image_array
    )

    # --------------------------------------------------------
    # Grayscale image
    # --------------------------------------------------------

    if image.ndim == 2:

        return image, "gray"

    # --------------------------------------------------------
    # HWC image
    # --------------------------------------------------------

    if image.ndim == 3:

        # Remove single-channel dimension
        if image.shape[-1] == 1:

            return (
                image[..., 0],
                "gray"
            )

        # RGB image
        if image.shape[-1] >= 3:

            image = image[..., :3]

            return image, None

    raise ValueError(
        "Unsupported image shape for display: "
        f"{image.shape}"
    )


# ============================================================
# SAVE MULTIMODAL GRAD-CAM PNG
# ============================================================

def save_gradcam_png(
    image_array,
    heatmap,
    property_name,
    true_value,
    predicted_value,
    output_file
):

    # --------------------------------------------------------
    # Prepare original image
    # --------------------------------------------------------

    display_image, cmap = (
        prepare_display_image(
            image_array
        )
    )

    # --------------------------------------------------------
    # Create figure
    # --------------------------------------------------------

    fig, ax = plt.subplots(
        figsize=(8, 7)
    )

    # --------------------------------------------------------
    # Display ORIGINAL SEM image
    # --------------------------------------------------------

    if cmap is not None:

        ax.imshow(
            display_image,
            cmap=cmap
        )

    else:

        ax.imshow(
            display_image
        )

    # --------------------------------------------------------
    # Grad-CAM overlay
    # --------------------------------------------------------

    heatmap_image = ax.imshow(
        heatmap,
        cmap="jet",
        alpha=0.45,
        vmin=0,
        vmax=1
    )

    # --------------------------------------------------------
    # Colorbar
    # --------------------------------------------------------

    colorbar = fig.colorbar(
        heatmap_image,
        ax=ax,
        fraction=0.046,
        pad=0.04
    )

    colorbar.set_label(
        "Grad-CAM activation"
    )

    # --------------------------------------------------------
    # Title
    # --------------------------------------------------------

    ax.set_title(
        (
            f"Multimodal Grad-CAM\n"
            f"{property_name}\n"
            f"True: {true_value:.4f}    "
            f"Predicted: {predicted_value:.4f}"
        ),
        fontsize=12,
        fontweight="bold"
    )

    # --------------------------------------------------------
    # Remove axes
    # --------------------------------------------------------

    ax.axis(
        "off"
    )

    # --------------------------------------------------------
    # Tight layout
    # --------------------------------------------------------

    plt.tight_layout()

    # --------------------------------------------------------
    # Save PNG
    # --------------------------------------------------------

    fig.savefig(
        output_file,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(
        fig
    )


# ============================================================
# SAFE PROPERTY FILENAME
# ============================================================

def safe_property_name(
    target_name
):

    return (
        target_name
        .replace(",", "")
        .replace("[", "")
        .replace("]", "")
        .replace("%", "pct")
        .replace(" ", "_")
        .replace("/", "_")
    )


# ============================================================
# GRAD-CAM RUNNER
# ============================================================

def run_gradcam(
    manifest,
    target_stats,
    composition,
    model
):

    print("\n")
    print("=" * 70)
    print("MULTIMODAL GRAD-CAM — IMAGE BRANCH")
    print("=" * 70)

    # --------------------------------------------------------
    # Make sure output directory exists
    # --------------------------------------------------------

    GRADCAM_ROOT.mkdir(
        parents=True,
        exist_ok=True
    )

    # --------------------------------------------------------
    # Raw CAM array output directory (added for Phase 12)
    # --------------------------------------------------------

    CAM_ARRAY_ROOT.mkdir(
        parents=True,
        exist_ok=True
    )

    # --------------------------------------------------------
    # IMPORTANT:
    #
    # SHAP moved model to CPU.
    #
    # Grad-CAM uses the GPU again if available.
    # --------------------------------------------------------

    model = model.to(
        DEVICE
    )

    model.eval()

    # --------------------------------------------------------
    # Multimodal image branch target
    #
    # EfficientNet is stored inside:
    #
    # model.image_branch
    #
    # and the convolutional feature extractor is:
    #
    # model.image_branch.features
    # --------------------------------------------------------

    target_layer = (
        model
        .image_branch
        .features[-1]
    )

    gradcam = GradCAM(
        model,
        target_layer
    )

    # --------------------------------------------------------
    # Number of images
    # --------------------------------------------------------

    n_images = min(
        N_GRADCAM_IMAGES,
        len(manifest)
    )

    # --------------------------------------------------------
    # Reproducible random selection
    # --------------------------------------------------------

    random.seed(
        42
    )

    indices = random.sample(
        range(len(manifest)),
        n_images
    )

    prediction_rows = []

    print(
        f"Generating Grad-CAM for {n_images} images..."
    )

    # --------------------------------------------------------
    # Composition tensor
    #
    # This is already standardized exactly as used by
    # the trained multimodal model.
    # --------------------------------------------------------

    composition_tensor = torch.tensor(
        composition,
        dtype=torch.float32,
        device=DEVICE
    )

    # ========================================================
    # PROCESS IMAGES
    # ========================================================

    for count, index in enumerate(
        indices,
        start=1
    ):

        row = manifest.iloc[
            index
        ]

        # ----------------------------------------------------
        # Image path
        # ----------------------------------------------------

        image_path = normalize_path(
            row["image_path"]
        )

        # ----------------------------------------------------
        # Load original image
        # ----------------------------------------------------

        image_array = np.load(
            image_path
        ).astype(np.float32)

        # ----------------------------------------------------
        # Prepare image for model
        # ----------------------------------------------------

        model_image_array = image_array

        if model_image_array.ndim == 2:

            model_image_array = np.stack(
                [
                    model_image_array,
                    model_image_array,
                    model_image_array
                ],
                axis=-1
            )

        image_tensor = (
            torch.from_numpy(
                model_image_array
            )
            .permute(
                2,
                0,
                1
            )
            .contiguous()
            .unsqueeze(0)
            .to(DEVICE)
        )

        # ----------------------------------------------------
        # Corresponding composition
        # ----------------------------------------------------

        comp_tensor = (
            composition_tensor[
                index
            ]
            .unsqueeze(0)
        )

        # ----------------------------------------------------
        # Both modalities present
        # ----------------------------------------------------

        image_present = torch.ones(
            1,
            device=DEVICE
        )

        composition_present = torch.ones(
            1,
            device=DEVICE
        )

        # ====================================================
        # FOUR MECHANICAL PROPERTIES
        # ====================================================

        for target_index, target_name in enumerate(
            TARGET_COLUMNS
        ):

            # ------------------------------------------------
            # Generate multimodal Grad-CAM
            # ------------------------------------------------

            heatmap, prediction = (
                gradcam.generate(
                    image_tensor,
                    comp_tensor,
                    image_present,
                    composition_present,
                    target_index
                )
            )

            # ------------------------------------------------
            # Convert predicted standardized target back to
            # real physical units
            # ------------------------------------------------

            prediction_real = (
                destandardize_targets(
                    prediction,
                    target_stats
                )[0, target_index].item()
            )

            # ------------------------------------------------
            # Get TRUE experimental value
            #
            # This comes directly from the manifest.
            # ------------------------------------------------

            true_value = float(
                row[target_name]
            )

            # ------------------------------------------------
            # Safe filename
            # ------------------------------------------------

            safe_target = safe_property_name(
                target_name
            )

            output_file = (
                GRADCAM_ROOT
                / (
                    f"image_{index:03d}_"
                    f"{safe_target}.png"
                )
            )

            # ------------------------------------------------
            # Save RAW CAM array (added for Phase 12)
            #
            # Same heatmap array that gets colorized/overlaid
            # below, saved before that happens so it can be
            # analyzed quantitatively (ring/donut pattern check)
            # without needing to reload the model.
            # ------------------------------------------------

            cam_array_file = (
                CAM_ARRAY_ROOT
                / (
                    f"image_{index:03d}_"
                    f"{safe_target}_cam.npy"
                )
            )

            np.save(
                cam_array_file,
                heatmap
            )

            # ------------------------------------------------
            # Save overlay PNG
            # ------------------------------------------------

            save_gradcam_png(
                image_array=image_array,
                heatmap=heatmap,
                property_name=target_name,
                true_value=true_value,
                predicted_value=prediction_real,
                output_file=output_file
            )

            # ------------------------------------------------
            # Save metadata
            # ------------------------------------------------

            prediction_rows.append(
                {
                    "row_index": index,
                    "alloy": row["Alloy"]
                    if "Alloy" in row
                    else "",
                    "image_path": image_path,
                    "property": target_name,
                    "true_value": true_value,
                    "predicted_value": prediction_real,
                    "png_file": str(
                        output_file
                    ),
                    "cam_array_file": str(
                        cam_array_file
                    ),
                }
            )

        print(
            f"Processed image "
            f"{count}/{n_images}"
        )

    # ========================================================
    # SAVE CSV
    # ========================================================

    predictions_df = pd.DataFrame(
        prediction_rows
    )

    predictions_file = (
        GRADCAM_ROOT
        / "gradcam_predictions.csv"
    )

    predictions_df.to_csv(
        predictions_file,
        index=False
    )

    # ========================================================
    # REMOVE HOOKS
    # ========================================================

    gradcam.forward_handle.remove()
    gradcam.backward_handle.remove()

    # ========================================================
    # COMPLETE
    # ========================================================

    print("\n")
    print("=" * 70)
    print("MULTIMODAL GRAD-CAM COMPLETE")
    print("=" * 70)

    print(
        "PNG overlays saved to:",
        GRADCAM_ROOT
    )

    print(
        "Raw CAM arrays saved to:",
        CAM_ARRAY_ROOT
    )

    print(
        "Results saved to:",
        predictions_file
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("MULTIMODAL EXPLAINABILITY — FINAL MODEL")
    print("=" * 70)

    print(
        "Device:",
        DEVICE
    )

    print(
        "Checkpoint:",
        CHECKPOINT
    )

    # ========================================================
    # LOAD EVERYTHING
    # ========================================================

    (
        manifest,
        target_stats,
        composition_columns,
        composition_means,
        composition_stds,
        composition,
        model,
    ) = load_everything()

    print(
        f"Rows: {len(manifest)}"
    )

    # ========================================================
    # SHAP
    # ========================================================

    run_shap(
    model=model,
    manifest=manifest,
    target_stats=target_stats,
    composition_columns=composition_columns,
    composition_means=composition_means,
    composition_stds=composition_stds,
    background_size=20,
    explain_size=20,
    nsamples=20,
    )

    # ========================================================
    # GRAD-CAM
    # ========================================================

    run_gradcam(
        manifest=manifest,
        target_stats=target_stats,
        composition=composition,
        model=model,
    )

    # ========================================================
    # FINAL MESSAGE
    # ========================================================

    print("\n")
    print("=" * 70)
    print("MULTIMODAL EXPLAINABILITY COMPLETE")
    print("=" * 70)

    print(
        "\nOutputs:"
    )

    print(
        "SHAP:",
        OUTPUT_ROOT
    )

    print(
        "GradCAM PNGs:",
        GRADCAM_ROOT
    )

    print(
        "GradCAM raw arrays:",
        CAM_ARRAY_ROOT
    )


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()