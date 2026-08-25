"""
Inference timing benchmark for Paper 3 (9% Cr multimodal).
Run this from the project root: python inference_timing_benchmark.py

What it does:
- Loads each of the 3 final trained models (composition, image, multimodal)
- Runs a warmup pass, then times 100 single-sample forward passes per model
- Reports mean/std inference time per model, plus your hardware info

Adjust the import paths / checkpoint filenames below if yours differ.
"""
import time
import platform
import torch
import numpy as np

# --- adjust these imports to match your actual module paths if needed ---
from src.ablation.composition_only import CompositionOnlyModel
from src.ablation.image_only import EfficientNetImageOnlyModel
from src.models.multimodal_model import MultimodalModel

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
print(f"CPU: {platform.processor() or platform.machine()}")
print(f"Python: {platform.python_version()}, PyTorch: {torch.__version__}")
print("-" * 60)

N_WARMUP = 10
N_TIMED = 100

def time_model(model, dummy_input_fn, name):
    model.eval()
    model.to(device)
    with torch.no_grad():
        # warmup
        for _ in range(N_WARMUP):
            _ = model(*dummy_input_fn())
        if device.type == "cuda":
            torch.cuda.synchronize()

        times = []
        for _ in range(N_TIMED):
            inp = dummy_input_fn()
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            _ = model(*inp)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t1 = time.perf_counter()
            times.append((t1 - t0) * 1000)  # ms

    times = np.array(times)
    print(f"{name}: {times.mean():.3f} ± {times.std():.3f} ms per sample "
          f"(min {times.min():.3f}, max {times.max():.3f})")
    return times.mean(), times.std()

# --- dummy inputs matching your architectures ---
def comp_input():
    return (torch.randn(1, 21).to(device),)

def image_input():
    return (torch.randn(1, 3, 224, 224).to(device),)

def multimodal_input():
    img = torch.randn(1, 3, 224, 224).to(device)
    comp = torch.randn(1, 21).to(device)
    img_flag = torch.ones(1).to(device)
    comp_flag = torch.ones(1).to(device)
    return (img, comp, img_flag, comp_flag)

# --- load checkpoints (adjust filenames if yours differ) ---
comp_model = CompositionOnlyModel()
comp_model.load_state_dict(torch.load("checkpoints/composition_final.pt", map_location=device))

image_model = EfficientNetImageOnlyModel()
image_model.load_state_dict(torch.load("checkpoints/image_final.pt", map_location=device))

multimodal_model = MultimodalModel()
multimodal_model.load_state_dict(torch.load("checkpoints/multimodal_final.pt", map_location=device))

# --- run ---
results = {}
results["Composition-only"] = time_model(comp_model, comp_input, "Composition-only")
results["Image-only"] = time_model(image_model, image_input, "Image-only")
results["Multimodal"] = time_model(multimodal_model, multimodal_input, "Multimodal")

print("-" * 60)
print("Copy the printed lines above (device info + all 3 model timings) and send them back.")
