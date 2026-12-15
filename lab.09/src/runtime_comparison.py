import sys
import time
import csv
from pathlib import Path

import torch
import numpy as np
import onnxruntime as ort
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path("lab.07/src").resolve()))

from baseline import BaselineCNN

torch.manual_seed(42)
np.random.seed(42)
torch.set_num_threads(1)

WARMUP = 10
REPETITIONS = 100
TRIALS = 5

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

options = ort.SessionOptions()
options.intra_op_num_threads = 1
options.inter_op_num_threads = 1
options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

session = ort.InferenceSession(
    "lab.08/checkpoints/baseline.onnx",
    sess_options=options,
    providers=["CPUExecutionProvider"]
)

sample = torch.randn(1, 1, 28, 28)
sample_numpy = sample.numpy()
input_name = session.get_inputs()[0].name


def pytorch_run():
    return model(sample)


def onnx_run():
    return session.run(
        None, {input_name: sample_numpy}
    )


def benchmark(operation):
    for _ in range(WARMUP):
        operation()

    times = []

    for _ in range(REPETITIONS):
        start = time.perf_counter()
        operation()
        times.append(
            (time.perf_counter() - start) * 1000
        )

    return {
        "mean_ms": float(np.mean(times)),
        "p50_ms": float(np.percentile(times, 50)),
        "p95_ms": float(np.percentile(times, 95)),
        "p99_ms": float(np.percentile(times, 99)),
        "throughput": 1000 / float(np.mean(times))
    }


results = []

runtimes = [
    ("PyTorch", pytorch_run),
    ("ONNX Runtime", onnx_run)
]

with torch.inference_mode():
    for trial in range(1, TRIALS + 1):

        order = runtimes if trial % 2 else runtimes[::-1]

        for name, operation in order:
            metrics = benchmark(operation)

            results.append({
                "runtime": name,
                "trial": trial,
                **metrics
            })

            print(
                f"Trial {trial} | {name} | "
                f"p50: {metrics['p50_ms']:.4f} ms"
            )


with open(
    RESULTS / "runtime_comparison.csv",
    "w",
    newline=""
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=results[0].keys()
    )

    writer.writeheader()
    writer.writerows(results)


pytorch_values = [
    r["p50_ms"] for r in results
    if r["runtime"] == "PyTorch"
]

onnx_values = [
    r["p50_ms"] for r in results
    if r["runtime"] == "ONNX Runtime"
]

print("\n--- Runtime Comparison ---")

for name, values in [
    ("PyTorch", pytorch_values),
    ("ONNX Runtime", onnx_values)
]:
    print(f"\n{name}")
    print(f"Mean p50: {np.mean(values):.4f} ms")
    print(f"Trial std: {np.std(values, ddof=1):.4f} ms")
    print(f"Min: {min(values):.4f} ms")
    print(f"Max: {max(values):.4f} ms")

speedup = np.mean(pytorch_values) / np.mean(onnx_values)

print(f"\nONNX speedup: {speedup:.4f}x")

if max(onnx_values) < min(pytorch_values):
    print("ONNX is consistently faster across trials.")
elif max(pytorch_values) < min(onnx_values):
    print("PyTorch is consistently faster across trials.")
else:
    print("Trial ranges overlap. Speed difference is inconclusive.")


plt.figure(figsize=(8, 5))

plt.plot(
    range(1, TRIALS + 1),
    pytorch_values,
    marker="o",
    label="PyTorch"
)

plt.plot(
    range(1, TRIALS + 1),
    onnx_values,
    marker="s",
    label="ONNX Runtime"
)

plt.xlabel("Benchmark Trial")
plt.ylabel("Median Latency (ms)")
plt.title("PyTorch vs ONNX Runtime")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    FIGURES / "runtime_comparison.png",
    dpi=150
)

plt.close()

print("\nRuntime comparison completed successfully!")