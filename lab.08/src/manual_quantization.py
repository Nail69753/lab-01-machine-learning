import sys
from pathlib import Path

import torch
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(ROOT / "lab.07" / "src"))

from baseline import BaselineCNN

model = BaselineCNN()

model.load_state_dict(
    torch.load(
        ROOT / "lab.07/checkpoints/baseline_cnn.pt",
        map_location="cpu"
    )
)

model.eval()

weights = next(
    layer.weight.detach()
    for layer in model.modules()
    if isinstance(layer, torch.nn.Conv2d)
)


def quantize(weights, bits, per_channel=False):
    qmax = 2 ** (bits - 1) - 1
    qmin = -qmax

    if per_channel:
        dims = tuple(range(1, weights.ndim))
        scale = weights.abs().amax(
            dim=dims, keepdim=True
        ) / qmax
    else:
        scale = weights.abs().max() / qmax

    scale = torch.clamp(scale, min=1e-8)

    quantized = torch.round(weights / scale)
    quantized = torch.clamp(
        quantized, qmin, qmax
    ).to(torch.int8)

    reconstructed = quantized.float() * scale

    mse = torch.mean(
        (weights - reconstructed) ** 2
    ).item()

    return mse


results = []

for bits in [8, 4, 2]:
    for method in ["per_tensor", "per_channel"]:
        mse = quantize(
            weights,
            bits,
            per_channel=(method == "per_channel")
        )

        results.append({
            "bits": bits,
            "method": method,
            "mse": mse
        })

        print(
            f"{bits}-bit | {method} | MSE: {mse:.10f}"
        )

df = pd.DataFrame(results)

output = ROOT / "lab.08/results/manual_quantization.csv"

df.to_csv(output, index=False)

print("\nManual quantization completed successfully!")
