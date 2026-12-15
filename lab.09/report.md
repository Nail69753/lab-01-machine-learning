# Lab 09 — Performance Benchmarking and Efficiency

Student:Nail Murghuzlu  
Student ID:69753

## 1. Benchmark Protocol

The objective of this laboratory work is to evaluate the performance, scalability, and energy efficiency of a Fashion-MNIST convolutional neural network.

### Experimental Environment

| Parameter | Value |
|---|---|
| Processor | Intel Core i7-9750H |
| Physical cores | 6 |
| Logical processors | 12 |
| Base frequency | 2.60 GHz |
| Operating system | Windows |
| PyTorch version | 2.3.1+cpu |
| Device | CPU |
| Random seed | 42 |
| Warm-up iterations | 10 |
| Benchmark repetitions | 100 |
| Default CPU threads | 1 |
| Default batch size | 1 |
| Precision | FP32 |

The benchmark protocol was prepared before conducting the experiments and is available in `benchmark_protocol.md`.

Inference measurements were performed in evaluation mode with gradient computation disabled. Model loading and input preparation were excluded from the timed inference operations.

## 2. Single-Sample Inference Latency

The baseline CNN was evaluated using a single input sample.

| Metric | Result |
|---|---:|
| Cold-start latency | 4.0288 ms |
| Mean latency | 0.7641 ms |
| P50 latency | 0.7562 ms |
| P95 latency | 0.7975 ms |
| P99 latency | 1.0265 ms |
| Standard deviation | 0.0491 ms |
| Throughput | 1308.81 images/s |

![Latency Histogram](figures/latency_histogram.png)

The cold-start latency was approximately 5.33 times higher than the median steady-state latency. This difference may be explained by initial memory allocation, runtime initialization, and cache effects.

Most inference requests completed in less than one millisecond.

## 3. Throughput versus Batch Size

The experiment evaluated how batch size affects inference throughput.

| Batch Size | Mean Batch Latency (ms) | Through