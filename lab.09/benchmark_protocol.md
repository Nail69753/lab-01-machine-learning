# Lab 9: Benchmark Protocol

Student:Nail Murghuzlu  
Student ID:69753

## 1. Objective

Evaluate the inference performance, throughput, CPU scaling, computational efficiency, energy consumption, and runtime performance of a Fashion-MNIST CNN.

## 2. Workload

- Dataset: Fashion-MNIST
- Model: Baseline CNN from Lab 7
- Input shape: (1, 1, 28, 28)
- Precision: FP32
- Device: CPU
- Runtimes: PyTorch and ONNX Runtime

## 3. Benchmark Configuration

- Random seed: 42
- Warm-up iterations: 10
- Measured repetitions: 100
- Default batch size: 1
- Default CPU thread count: 1
- Timing method: time.perf_counter()
- Model mode: Evaluation
- Gradient computation: Disabled

## 4. Performance Metrics

- Median latency (p50)
- 95th percentile latency (p95)
- 99th percentile latency (p99)
- Throughput (images per second)
- CPU thread speedup
- Achieved FLOP/s
- Memory bandwidth
- Estimated energy consumption
- Estimated carbon emissions

## 5. Controlled Conditions

Before collecting measurements:

- Connect the laptop to its power supply.
- Close unnecessary applications.
- Minimize background processes.
- Use identical inputs for runtime comparisons.
- Exclude model loading and data preprocessing from steady-state inference measurements.
- Measure the first inference separately to identify cold-start effects.
- Record hardware and software configurations.

## 6. Scaling Experiments

Batch sizes:

1, 2, 4, 8, 16, 32, 64, 128

CPU thread counts:

1, 2, 4