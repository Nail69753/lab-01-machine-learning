import json
import time
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models

torch.manual_seed(42)

DATA_DIR = Path("data/stanford_cars/processed")
OUTPUT_DIR = Path("lab.08/project")

EPOCHS = 3
BATCH_SIZE = 32
NUM_CLASSES = 196

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Training device:", device)

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

train_data = datasets.ImageFolder(
    DATA_DIR / "train", transform=transform
)

test_data = datasets.ImageFolder(
    DATA_DIR / "test", transform=transform
)

assert len(train_data.classes) == NUM_CLASSES
assert train_data.class_to_idx == test_data.class_to_idx

train_loader = DataLoader(
    train_data, batch_size=BATCH_SIZE, shuffle=True
)

test_loader = DataLoader(
    test_data, batch_size=BATCH_SIZE, shuffle=False
)

model = models.mobilenet_v3_small(
    weights=models.MobileNet_V3_Small_Weights.DEFAULT
)

for param in model.features.parameters():
    param.requires_grad = False

model.classifier[3] = nn.Linear(
    model.classifier[3].in_features,
    NUM_CLASSES
)

model = model.to(device)

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.classifier.parameters(), lr=0.001
)

start_time = time.perf_counter()
history = []

for epoch in range(EPOCHS):
    model.train()
    model.features.eval()

    total_loss = 0
    correct = 0
    total = 0

    for images, labels in train_loader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        total_loss += loss.item() * labels.size(0)
        correct += (
            outputs.argmax(1) == labels
        ).sum().item()
        total += labels.size(0)

    accuracy = 100 * correct / total

    history.append({
        "epoch": epoch + 1,
        "loss": total_loss / total,
        "accuracy_percent": accuracy
    })

    print(
        f"Epoch {epoch + 1}/{EPOCHS} | "
        f"Loss: {total_loss / total:.4f} | "
        f"Accuracy: {accuracy:.2f}%"
    )

training_time = time.perf_counter() - start_time

model.eval()
correct = 0
total = 0

with torch.no_grad():
    for images, labels in test_loader:
        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)

        correct += (
            outputs.argmax(1) == labels
        ).sum().item()
        total += labels.size(0)

test_accuracy = 100 * correct / total

model = model.cpu()
torch.set_num_threads(1)

model_path = OUTPUT_DIR / "baseline_model.pt"
torch.save(model.state_dict(), model_path)

sample = torch.randn(1, 3, 224, 224)

with torch.no_grad():
    for _ in range(30):
        model(sample)

    start = time.perf_counter()

    for _ in range(200):
        model(sample)

    latency = (
        time.perf_counter() - start
    ) / 200 * 1000

metrics = {
    "dataset": "Stanford Cars",
    "model": "MobileNetV3-Small",
    "pretrained": True,
    "frozen_features": True,
    "num_classes": NUM_CLASSES,
    "class_to_idx": train_data.class_to_idx,
    "train_images": len(train_data),
    "test_images": len(test_data),
    "epochs": EPOCHS,
    "batch_size": BATCH_SIZE,
    "training_device": str(device),
    "training_time_seconds": training_time,
    "test_accuracy_percent": test_accuracy,
    "parameters": sum(
        p.numel() for p in model.parameters()
    ),
    "model_size_mb": (
        model_path.stat().st_size / 1024**2
    ),
    "cpu_latency_ms": latency,
    "cpu_threads": 1,
    "latency_batch_size": 1,
    "training_history": history
}

with open(OUTPUT_DIR / "metrics.json", "w") as file:
    json.dump(metrics, file, indent=4)

print(f"Test accuracy: {test_accuracy:.2f}%")
print(f"CPU latency: {latency:.2f} ms")
print("Baseline model saved!")
print("Metrics saved successfully!")