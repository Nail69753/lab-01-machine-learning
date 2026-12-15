import sys
import time
import csv
from pathlib import Path

import torch
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path("lab.07/src").resolve()))

from baseline import BaselineCNN

torch.manual_seed(42)
np.random.seed(42)
torch.set_num_threads(1)

BATCH_SIZES = [1, 2, 4, 8, 16, 32, 64, 128]
WARMUP = 10
REPETITIONS = 100

RESULTS = Path("lab.09/results")
FIGURES = Path("lab.09/figures")

model = BaselineCNN()

model.load_state_dict(
    torch.load(
        "lab.07/checkpoints/baseline_cnn.pt",
        map_location="cpu"
    )
)

model.eval()

results = []

with torch.inference_mode():

    for batch_size in BATCH_SIZES:

        sample = torch.randn(batch_size, 1, 28, 28)

        for _ in range(WARMUP):
            model(sample)

        latencies = []

        for _ in range(REPETITIONS):
            start = time.perf_counter()
            model(sample)
            elapsed = time.perf_counter() - start
            latencies.append(elapsed)

        mean_time = np.mean(latencies)
        throughput = batch_size / mean_time

        results.append({
            "batch_size": batch_size,
            "mean_latency_ms": mean_time * 1000,
            "throughput_images_per_second": throughput
        })

        print(
            f"Batch {batch_size:3d} | "
            f"Latency: {mean_time * 1000:.3f} ms | "
            f"Throughput: {throughput:.2f} images/sec"
        )

with open(
    RESULTS / "throughput_results.csv",
    "w",
    newline=""
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=results[0].keys()
    )

    writer.writeheader()
    writer.writerows(results)

throughputs = [
    row["throughput_images_per_second"]
    for row in results
]

best_index = int(np.argmax(throughputs))

print("Best batch size:", BATCH_SIZES[best_index])
print("Maximum throughput:", throughputs[best_index])

plt.figure(figsize=(9, 5))

plt.plot(
    BATCH_SIZES,
    throughputs,
    marker="o",
    color="steelblue"
)

plt.xscale("log", base=2)
plt.xticks(BATCH_SIZES, BATCH_SIZES)
plt.xlabel("Batch Size")
plt.ylabel("Throughput (images/second)")
plt.title("Throughput vs Batch Size")
plt.grid(True, alpha=0.3)
plt.tight_layout()

plt.savefig(
    FIGURES / "throughput_vs_batch_size.png",
    dpi=150
)

plt.close()

print("Throughput benchmark completed successfully!")