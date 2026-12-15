import sys
import time
import platform
from pathlib import Path

import torch
import torch.nn as nn
import pandas as pd

from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from torch.ao.quantization import quantize_dynamic

ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(ROOT / "lab.07" / "src"))

from baseline import BaselineCNN

torch.set_num_threads(1)

if platform.machine().lower() in ["arm64", "aarch64"]:
    backend = "qnnpack"
else:
    backend = "fbgemm"

torch.backends.quantized.engine = backend

print("Quantization backend:", backend)

model = BaselineCNN()

model.load_state_dict(
    torch.load(
        ROOT / "lab.07/checkpoints/baseline_cnn.pt",
        map_location="cpu"
    )
)

model.eval()

quantized_model = quantize_dynamic(
    model,
    {nn.Linear},
    dtype=torch.qint8
)

quantized_model.eval()

test_dataset = datasets.FashionMNIST(
    root=str(ROOT / "data"),
    train=False,
    download=True,
    transform=transforms.ToTensor()
)

test_loader = DataLoader(
    test_dataset,
    batch_size=128,
    shuffle=False
)


def evaluate(model):
    correct = 0
    total = 0

    with torch.inference_mode():
        for images, labels in test_loader:
            outputs = model(images)
            predictions = outputs.argmax(dim=1)

            correct += (
                predictions == labels
            ).sum().item()

            total += labels.size(0)

    return 100 * correct / total


def measure_latency(model):
    x = torch.randn(1, 1, 28, 28)

    with torch.inference_mode():
        for _ in range(30):
            model(x)

        start = time.perf_counter()

        for _ in range(200):
            model(x)

        end = time.perf_counter()

    return (end - start) / 200 * 1000


results = []

for name, current_model in [
    ("baseline", model),
    ("dynamic_quantization", quantized_model)
]:
    path = ROOT / "lab.08/checkpoints" / f"{name}.pt"

    torch.save(current_model.state_dict(), path)

    accuracy = evaluate(current_model)
    size = path.stat().st_size / (1024 ** 2)
    latency = measure_latency(current_model)

    results.append({
        "model": name,
        "accuracy_percent": accuracy,
        "size_mb": size,
        "latency_ms": latency,
        "backend": backend
    })

    print(f"\nModel: {name}")
    print(f"Accuracy: {accuracy:.2f}%")
    print(f"Size: {size:.4f} MB")
    print(f"Latency: {latency:.4f} ms")

df = pd.DataFrame(results)

df.to_csv(
    ROOT / "lab.08/results/dynamic_quantization.csv",
    index=False
)

print("\nDynamic quantization completed successfully!")
