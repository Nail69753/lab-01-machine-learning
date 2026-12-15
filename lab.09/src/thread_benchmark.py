import sys
import os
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

MAX_THREADS = os.cpu_count() or 1
THREAD_COUNTS = sorted(set(
    [n for n in [1, 2, 4, 8, MAX_THREADS]
     if n <= MAX_THREADS]
))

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

sample = torch.randn(1, 1, 28, 28)

results = []
baseline_latency = None

with torch.inference_mode():

    for threads in THREAD_COUNTS:

        torch.set_num_threads(threads)

        for _ in range(WARMUP):
            model(sample)

        latencies = []

        for _ in range(REPETITIONS):
            start = time.perf_counter()
            model(sample)
            elapsed = time.perf_counter() - start
            latencies.append(elapsed * 1000)

        mean_latency = float(np.mean(latencies))

        if baseline_latency is None:
            baseline_latency = mean_latency

        speedup = baseline_latency / mean_latency

        results.append({
            "threads": threads,
            "mean_latency_ms": mean_latency,
            "p50_ms": float(np.percentile(latencies, 50)),
            "p95_ms": float(np.percentile(latencies, 95)),
            "p99_ms": float(np.percentile(latencies, 99)),
            "actual_speedup": speedup,
            "ideal_speedup": threads,
            "efficiency_percent": 100 * speedup / threads
        })

        print(
            f"Threads: {threads} | "
            f"Latency: {mean_latency:.4f} ms | "
            f"Speedup: {speedup:.3f}x"
        )

with open(
    RESULTS / "thread_scaling.csv",
    "w",
    newline=""
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=results[0].keys()
    )

    writer.writeheader()
    writer.writerows(results)

actual_speedups = [
    row["actual_speedup"] for row in results
]

plt.figure(figsize=(9, 5))

plt.plot(
    THREAD_COUNTS,
    actual_speedups,
    marker="o",
    label="Actual Speedup"
)

plt.plot(
    THREAD_COUNTS,
    THREAD_COUNTS,
    linestyle="--",
    marker="s",
    label="Ideal Linear Speedup"
)

plt.xticks(THREAD_COUNTS)
plt.xlabel("CPU Thread Count")
plt.ylabel("Speedup")
plt.title("CPU Thread Scaling")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()

plt.savefig(
    FIGURES / "cpu_thread_scaling.png",
    dpi=150
)

plt.close()

best = max(
    results,
    key=lambda row: row["actual_speedup"]
)

print("Best thread count:", best["threads"])
print("CPU thread benchmark completed successfully!")