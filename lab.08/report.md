# Lab 8: Quantization and Export

Student:Nail Murghuzlu  
Student ID:69753

## 1. Objective

The objective of this laboratory work is to investigate model quantization, reduce model storage requirements, evaluate inference performance, and export a trained neural network to ONNX.

## 2. Manual Quantization

Symmetric quantization was applied to the first convolutional weight tensor of the baseline CNN.

The quantization formulas are:

- Scale = max(abs(W)) / (2^(b-1) - 1)
- Zero-point = 0
- Quantized weight = round(W / Scale), clipped to the quantization range
- Reconstructed weight = Quantized weight × Scale
- MSE = mean((W - Reconstructed weight)^2)

| Bits | Per-tensor MSE | Per-channel MSE |
|---|---:|---:|
| 8 | 0.000005383 | 0.000001022 |
| 4 | 0.001911808 | 0.000347684 |
| 2 | 0.059008464 | 0.016991142 |

Per-channel quantization produced lower reconstruction errors at every bit width. Reducing the bit width increased information loss.

The 4-bit and 2-bit experiments simulated reduced numerical precision using integer storage rather than physically packed low-bit tensors.

## 3. Dynamic Quantization

Dynamic INT8 quantization was applied to the linear layers using the FBGEMM backend.

| Model | Accuracy (%) | Size (MB) | Latency (ms) |
|---|---:|---:|---:|
| Baseline | 91.03 | 3.148 | 0.672 |
| Dynamic Quantization | 91.04 | 0.846 | 0.843 |

Dynamic quantization reduced model size by approximately 73.1% while maintaining classification accuracy. However, inference latency increased in this experiment.

## 4. Static Quantization

Static quantization was performed using the FBGEMM backend and 500 randomly selected training images for calibration.

Representative calibration data is important because activation ranges must reflect the inputs encountered during actual inference. Unrepresentative calibration data may cause clipping and reduced accuracy.

| Accuracy (%) | Size (MB) | Latency (ms) |
|---:|---:|---:|
| 90.97 | 0.802 | 0.544 |

Static quantization significantly reduced model size while preserving accuracy.

## 5. ONNX Export

The baseline CNN was exported to ONNX and evaluated using ONNX Runtime.

| Metric | Result |
|---|---:|
| Maximum absolute error | 0.0000190735 |
| Validation threshold | 0.0001 |
| Validation passed | True |
| PyTorch latency | 0.776 ms |
| ONNX latency | 0.195 ms |
| ONNX model size | 3.147 MB |

The maximum absolute error was below the required tolerance. ONNX Runtime achieved approximately 3.98 times faster inference in this benchmark.

## 6. Combined Model Comparison

| Model | Accuracy (%) | Size (MB) | Latency (ms) |
|---|---:|---:|---:|
| Baseline | 91.03 | 3.148 | 0.779 |
| Pruned | 90.80 | 3.148 | 0.804 |
| Distilled | 89.15 | 0.407 | 0.466 |
| Dynamic Quantization | 91.04 | 0.846 | 0.955 |
| Static Quantization | 91.02 | 0.802 | 0.897 |
| Pruned + Quantization | 90.82 | 0.846 | 0.949 |
| Distilled + Quantization | 89.29 | 0.120 | 0.595 |

The pruning experiment used 75% global unstructured pruning without additional fine-tuning. Unstructured pruning did not significantly reduce serialized model size because the weights were still stored as dense tensors.

The distilled and quantized model achieved approximately 96.2% storage reduction compared with the baseline.

Latency and accuracy measurements from separate experimental runs may differ slightly.

