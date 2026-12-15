import sys
import time
import copy
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.utils.prune as prune
import pandas as pd
import matplotlib.pyplot as plt

from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset
from torch.ao.quantization import quantize_dynamic
from torch.ao.quantization import get_default_qconfig
from torch.ao.quantization.quantize_fx import prepare_fx, convert_fx

ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(ROOT / "lab.07/src"))

from baseline import BaselineCNN
from student import StudentCNN

torch.manual_seed(42)
torch.set_num_threads(1)
torch.backends.quantized.engine = "fbgemm"

baseline = BaselineCNN()

baseline.load_state_dict(
    torch.load(
        ROOT / "lab.07/checkpoints/baseline_cnn.pt",
        map_location="cpu"
    )
)

baseline.eval()

distilled = StudentCNN()

distilled.load_state_dict(
    torch.load(
        ROOT / "lab.07/checkpoints/student_distillation.pt",
        map_location="cpu"
    )
)

distilled.eval()

pruned = copy.deepcopy(baseline)

parameters = [
    (module, "weight")
    for module in pruned.modules()
    if isinstance(module, (nn.Conv2d, nn.Linear))
]

prune.global_unstructured(
    parameters,
    pruning_method=prune.L1Unstructured,
    amount=0.75
)

for module, name in parameters:
    prune.remove(module, name)

dynamic_model = quantize_dynamic(
    copy.deepcopy(baseline),
    {nn.Linear},
    dtype=torch.qint8
)

pruned_quant = quantize_dynamic(
    copy.deepcopy(pruned),
    {nn.Linear},
    dtype=torch.qint8
)

distilled_quant = quantize_dynamic(
    copy.deepcopy(distilled),
    {nn.Linear},
    dtype=torch.qint8
)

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

test_loader = DataLoader(
    test_dataset,
    batch_size=128,
    shuffle=False
)

indices = torch.randperm(len(train_dataset))[:500].tolist()

calibration_loader = DataLoader(
    Subset(train_dataset, indices),
    batch_size=50,
    shuffle=False
)

prepared = prepare_fx(
    copy.deepcopy(baseline),
    {"": get_default_qconfig("fbgemm")},
    (torch.randn(1, 1, 28, 28),)
)

with torch.inference_mode():
    for images, _ in calibration_loader:
        prepared(images)

static_model = convert_fx(prepared)


def evaluate(model):
    model.eval()

    correct = 0
    total = 0

    with torch.inference_mode():
        for images, labels in test_loader:
            predictions = model(images).argmax(dim=1)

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

    return (time.perf_counter() - start) / 200 * 1000


models = {
    "baseline": baseline,
    "pruned": pruned,
    "distilled": distilled,
    "dynamic_quant": dynamic_model,
    "static_quant": static_model,
    "pruned_quant": pruned_quant,
    "distilled_quant": distilled_quant
}

results = []

for name, model in models.items():
    print(f"\nEvaluating {name}...")

    model.eval()

    path = ROOT / "lab.08/checkpoints" / f"comparison_{name}.pt"

    torch.save(model.state_dict(), path)

    accuracy = evaluate(model)
    latency = measure_latency(model)
    size = path.stat().st_size / (1024 ** 2)

    results.append({
        "model": name,
        "accuracy_percent": accuracy,
        "size_mb": size,
        "latency_ms": latency
    })

    print(f"Accuracy: {accuracy:.2f}%")
    print(f"Size: {size:.4f} MB")
    print(f"Latency: {latency:.4f} ms")

df = pd.DataFrame(results)

df.to_csv(
    ROOT / "lab.08/results/model_comparison.csv",
    index=False
)

for metric, xlabel, filename in [
    ("latency_ms", "Latency (ms)", "accuracy_vs_latency.png"),
    ("size_mb", "Model size (MB)", "accuracy_vs_size.png")
]:
    fig, ax = plt.subplots(figsize=(11, 6))

    for _, row in df.iterrows():
        ax.scatter(
            row[metric],
            row["accuracy_percent"],
            s=80,
            label=row["model"]
        )

    ax.set_xlabel(xlabel)
    ax.set_ylabel("Test accuracy (%)")
    ax.set_title(f"Accuracy vs {xlabel}")
    ax.legend()
    ax.grid(alpha=0.3)

    fig.tight_layout()

    fig.savefig(
        ROOT / "lab.08/figures" / filename,
        dpi=150
    )

    plt.close(fig)

print("\nModel comparison completed successfully!")
