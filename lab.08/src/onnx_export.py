import sys
import time
from pathlib import Path

import torch
import numpy as np
import pandas as pd
import onnx
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(ROOT / "lab.07" / "src"))

from baseline import BaselineCNN

torch.manual_seed(42)
torch.set_num_threads(1)

model = BaselineCNN()

model.load_state_dict(
    torch.load(
        ROOT / "lab.07/checkpoints/baseline_cnn.pt",
        map_location="cpu"
    )
)

model.eval()

x = torch.randn(1, 1, 28, 28)

onnx_path = ROOT / "lab.08/checkpoints/baseline.onnx"

torch.onnx.export(
    model,
    x,
    str(onnx_path),
    export_params=True,
    opset_version=17,
    input_names=["input"],
    output_names=["output"],
    dynamic_axes={
        "input": {0: "batch_size"},
        "output": {0: "batch_size"}
    }
)

onnx_model = onnx.load(str(onnx_path))
onnx.checker.check_model(onnx_model)

print("ONNX model exported successfully!")

options = ort.SessionOptions()
options.intra_op_num_threads = 1
options.inter_op_num_threads = 1

session = ort.InferenceSession(
    str(onnx_path),
    sess_options=options,
    providers=["CPUExecutionProvider"]
)

max_error = 0.0

for _ in range(100):
    sample = torch.randn(1, 1, 28, 28)

    with torch.inference_mode():
        pytorch_output = model(sample).numpy()

    onnx_output = session.run(
        None,
        {"input": sample.numpy()}
    )[0]

    error = np.max(
        np.abs(pytorch_output - onnx_output)
    )

    max_error = max(max_error, float(error))

passed = max_error <= 1e-4

print(f"Maximum absolute error: {max_error:.10f}")
print(f"Numerical validation passed: {passed}")

x_numpy = x.numpy()

with torch.inference_mode():
    for _ in range(30):
        model(x)

    start = time.perf_counter()

    for _ in range(200):
        model(x)

    pytorch_latency = (
        time.perf_counter() - start
    ) / 200 * 1000

for _ in range(30):
    session.run(None, {"input": x_numpy})

start = time.perf_counter()

for _ in range(200):
    session.run(None, {"input": x_numpy})

onnx_latency = (
    time.perf_counter() - start
) / 200 * 1000

size = onnx_path.stat().st_size / (1024 ** 2)

results = [{
    "max_absolute_error": max_error,
    "validation_passed": passed,
    "pytorch_latency_ms": pytorch_latency,
    "onnx_latency_ms": onnx_latency,
    "onnx_size_mb": size
}]

pd.DataFrame(results).to_csv(
    ROOT / "lab.08/results/onnx_export.csv",
    index=False
)

print(f"PyTorch latency: {pytorch_latency:.4f} ms")
print(f"ONNX latency: {onnx_latency:.4f} ms")
print(f"ONNX size: {size:.4f} MB")

if not passed:
    raise RuntimeError("ONNX numerical validation failed!")

print("\nONNX export completed successfully!")
