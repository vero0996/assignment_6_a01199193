# Final Benchmark Summary

## CPU

Best implementation: Hybrid

- Execution time: 0.055946 seconds
- Throughput: 178,743.63 images/second
- Speedup: 16.10x
- Accuracy: 89.39%

## GPU

Best implementation: Optimized V1

- GPU: NVIDIA Tesla T4
- Execution time: 1.363347 seconds
- Throughput: 7,334.89 images/second
- Accuracy: 89.39%

## Machine Learning Models

Best model: CNN

- Validation accuracy: 92.89%

## Important Methodological Note

CPU results use native C++ inference implementations.
GPU results use PyTorch CUDA end-to-end inference, including data transfers.

Therefore, CPU and GPU results should be interpreted as measurements
of the evaluated implementations and pipelines, not as a perfectly
controlled hardware-only comparison.
