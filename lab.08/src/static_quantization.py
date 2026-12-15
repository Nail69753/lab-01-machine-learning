import sys
import time
from pathlib import Path

import torch
import pandas as pd
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset
from torch.ao.quantization import get_default_qconfig
from torch.ao.quantization.quantize_fx import prepare_fx, convert_fx

ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(ROOT / "lab.07" / "src"))

from baseline import BaselineCNN

torch.manual_seed(42)
torch.set_num_threads(1)

backend = "fbgemm"
torch.backends.quantized.engine = backend

model = BaselineCNN()

model.load_state_dict(
    torch.load(
        ROOT / "lab.07/checkpoints/baseline_cnn.pt",
        map_location="cpu"
    )
)

model.eval()

train_dataset = datasets.FashionMNIST(
    root=str(ROOT / "data"),
    train=True,
    download=True,
    transform=transforms.ToTensor()
)

test_dataset = datasets.FashionMNIST(
    root=str(ROOT / "data"),
    train=False,
    download=True,
    transform=transforms.ToTensor()
)

indices = torch.randperm(len(train_dataset))[:500].tolist()

calibration_dataset = Subset(train_dataset, indices)

calibration_loader = DataLoader(
    calibration_dataset,
    batch_size=50,
    shuffle=False
)

test_loader = DataLoader(
    test_dataset,
    batch_size=128,
    shuffle=False
)

example_inputs = (torch.randn(1, 1, 28, 28),)

qconfig = get_default_qconfig(backend)

prepared_model = prepare_fx(
    model,
    {"": qconfig},
    example_inputs
)

print("Calibrating on 500 training images...")

with torch.inference_mode():
    for images, _ in calibration_loader:
        prepared_model(images)

quantized_model = convert_fx(prepared_model)
quantized_model.eval()

correct = 0
total = 0

with torch.inference_mode():
    for images, labels in test_loader:
        outputs = quantized_model(images)
        predictions = outputs.argmax(dim=1)

        correct += (predictions == labels).sum().item()
        total += labels.size(0)

accuracy = 100 * correct / total

path = ROOT / "lab.08/checkpoints/static_quantization.pt"

torch.save(quantized_model.state_dict(), path)

size = path.stat().st_size / (1024 ** 2)

x = torch.randn(1, 1, 28, 28)

with torch.inference_mode():
    for _ in range(30):
        quantized_model(x)

    start = time.perf_counter()

    for _ in range(200):
        quantized_model(x)

    end = time.perf_counter()

latency = (end - start) / 200 * 1000

results = [{
    "model": "static_quantization",
    "accuracy_percent": accuracy,
    "size_mb": size,
    "latency_ms": latency,
    "backend": backend,
    "calibration_images": 500
}]

pd.DataFrame(results).to_csv(
    ROOT / "lab.08/results/static_quantization.csv",
    index=False
)

print(f"Accuracy: {accuracy:.2f}%")
print(f"Size: {size:.4f} MB")
print(f"Latency: {latency:.4f} ms")
print(f"Backend: {backend}")

print("\nStatic quantization completed successfully!")
