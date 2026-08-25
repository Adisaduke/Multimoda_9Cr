import torch
import torch.nn as nn
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights

from src.ablation.composition_only import CompositionOnlyModel


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # ============================================================
    # 1. COMPOSITION BRANCH
    # ============================================================

    composition_model = CompositionOnlyModel().to(device)

    x_composition = torch.randn(2, 21).to(device)

    print("\n==============================")
    print("COMPOSITION BRANCH")
    print("==============================")

    print("Input:", x_composition.shape)

    x = composition_model.network[0](x_composition)
    print("After Linear(21 -> 64):", x.shape)

    x = composition_model.network[1](x)
    print("After ReLU:", x.shape)

    x = composition_model.network[3](x)
    print("After Linear(64 -> 32):", x.shape)

    x = composition_model.network[4](x)
    print("After ReLU:", x.shape)

    composition_features = x

    print("Composition representation:", composition_features.shape)

    # ============================================================
    # 2. IMAGE BRANCH
    # ============================================================

    image_model = efficientnet_b0(
        weights=EfficientNet_B0_Weights.DEFAULT
    ).to(device)

    image_model.eval()

    # Replace final classifier temporarily so we can inspect
    # the feature extractor independently.
    x_image = torch.randn(2, 3, 224, 224).to(device)

    print("\n==============================")
    print("IMAGE BRANCH")
    print("==============================")

    print("Input:", x_image.shape)

    with torch.no_grad():
        x = image_model.features(x_image)
        print("After EfficientNet features:", x.shape)

        x = image_model.avgpool(x)
        print("After adaptive average pooling:", x.shape)

        x = torch.flatten(x, 1)
        print("After flatten:", x.shape)

        image_features = x

    print("Image representation:", image_features.shape)

    # ============================================================
    # 3. FUSION
    # ============================================================

    fused = torch.cat(
        [image_features, composition_features],
        dim=1
    )

    print("\n==============================")
    print("FUSION")
    print("==============================")

    print("Image features:", image_features.shape)
    print("Composition features:", composition_features.shape)
    print("Fused representation:", fused.shape)

    print("\nInspection complete.")


if __name__ == "__main__":
    main()