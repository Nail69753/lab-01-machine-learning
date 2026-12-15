import sys
import time
import json
import platform
import os
from pathlib import Path

import torch
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path("lab.07/src").resolve()))

from baseline import BaselineCNN

torch.manual_seed(42)
np.random.seed(42)
torch.set_num_threads(1)

WARMUP = 10
REPETITIONS = 100

RESULTS = Path("lab.09/results")
FIGURES = Path("lab.09/figures")

RESULTS.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)

model = BaselineCNN()

model.load_state_dict(
    torch.load(
        "lab.07/checkpoints/baseline_cnn.pt",
        map_location="cpu"
    )
)

model.eval()

sample = torch.randn(1, 1, 28, 28)

latencies = []

with torch.inference_mode():

    start = time.perf_counter()
    model(sample)
    cold_start = (time.perf_counter() - start) * 1000

    for _ in range(WARMUP):
        model(sample)

    for _ in range(REPETITIONS):
        start = time.perf_counter()
        model(sample)
        elapsed = (time.perf_counter() - start) * 1000
        latencies.append(elapsed)

latencies = np.array(latencies)

results = {
    "model": "FashionMNIST Baseline CNN",
    "device": "CPU",
    "processor": platform.processor(),
    "operating_system": platform.platform(),
    "logical_cpus": os.cpu_count(),
    "pytorch_version": str(torch.__version__),
    "threads": 1,
    "batch_size": 1,
    "seed": 42,
    "warmup": WARMUP,
    "repetitions": REPETITIONS,
    "cold_start_ms": float(cold_start),
    "mean_ms": float(np.mean(latencies)),
    "p50_ms": float(np.percentile(latencies, 50)),
    "p95_ms": float(np.percentile(latencies, 95)),
    "p99_ms": float(np.percentile(latencies, 99)),
    "std_ms": float(np.std(latencies)),
    "throughput_images_per_second": float(
        1000 / np.mean(latencies)
    )
}

with open(RESULTS / "latency_results.json", "w") as file:
    json.dump(results, file, indent=4)

np.savetxt(
    RESULTS / "latency_samples.csv",
    latencies,
    delimiter=",",
    header="latency_ms",
    comments=""
)

plt.figure(figsize=(9, 5))
plt.hist(latencies, bins=20, color="steelblue",
         edgecolor="black")

for percentile, color in [(50, "green"),
                          (95, "orange"),
                          (99, "red")]:
    value = np.percentile(latencies, percentile)

    plt.axvline(
        value,
        color=color,
        linestyle="--",
        label=f"p{percentile}: {value:.3f} ms"
    )

plt.xlabel("Latency (ms)")
plt.ylabel("Frequency")
plt.title("Single-Sample Inference Latency")
plt.legend()
plt.tight_layout()

plt.savefig(
    FIGURES / "latency_histogram.png",
    dpi=150
)

plt.close()

print(json.dumps(results, indent=4))
print("Latency benchmark completed successfully!")