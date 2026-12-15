import time
import csv
import os
from pathlib import Path

import torch
import numpy as np
import matplotlib.pyplot as plt

torch.manual_seed(42)
np.random.seed(42)

THREADS = os.cpu_count() or 1
torch.set_num_threads(THREADS)

SIZES = [128, 256, 512, 1024, 2048]
WARMUP = 10
REPETITIONS = 100

RESULTS = Path("lab.09/results")
FIGURES = Path("lab.09/figures")


def benchmark(operation):
    times = []

    for _ in range(WARMUP):
        operation()

    for _ in range(REPETITIONS):
        start = time.perf_counter()
        operation()
        times.append(time.perf_counter() - start)

    return float(np.median(times))


results = []

print("CPU threads:", THREADS)

with torch.inference_mode():

    for n in SIZES:
        a = torch.randn(n, n)
        b = torch.randn(n, n)
        c = torch.empty(n, n)

        elapsed = benchmark(
            lambda: torch.mm(a, b, out=c)
        )

        flops = 2 * n ** 3
        gflops = flops / elapsed / 1e9

        bytes_accessed = 3 * 4 * n ** 2
        intensity = flops / bytes_accessed

        results.append({
            "workload": "matrix_multiplication",
            "size": n,
            "latency_ms": elapsed * 1000,
            "gflops": gflops,
            "bandwidth_gb_s": "",
            "arithmetic_intensity": intensity
        })

        print(
            f"Matrix {n}x{n} | "
            f"{gflops:.2f} GFLOP/s"
        )

    N = 16_000_000

    a = torch.randn(N)
    b = torch.randn(N)
    c = torch.empty(N)

    elapsed = benchmark(
        lambda: torch.add(a, b, out=c)
    )

    bandwidth = (3 * 4 * N) / elapsed / 1e9

    results.append({
        "workload": "elementwise_add",
        "size": N,
        "latency_ms": elapsed * 1000,
        "gflops": N / elapsed / 1e9,
        "bandwidth_gb_s": bandwidth,
        "arithmetic_intensity": 1 / 12
    })

    print(f"Memory bandwidth: {bandwidth:.2f} GB/s")


with open(
    RESULTS / "roofline_results.csv",
    "w",
    newline=""
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=results[0].keys()
    )

    writer.writeheader()
    writer.writerows(results)


plt.figure(figsize=(9, 5))

plt.plot(
    SIZES,
    [row["gflops"] for row in results[:-1]],
    marker="o"
)

plt.xscale("log", base=2)
plt.xticks(SIZES, SIZES)
plt.xlabel("Matrix Size")
plt.ylabel("Achieved GFLOP/s")
plt.title("Matrix Multiplication Performance")
plt.grid(True, alpha=0.3)
plt.tight_layout()

plt.savefig(
    FIGURES / "matrix_performance.png",
    dpi=150
)

plt.close()

print("Roofline benchmark completed successfully!")