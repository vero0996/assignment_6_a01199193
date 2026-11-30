# CPU Benchmark Comparison

| Implementation | Threads | Time (s) | Throughput (img/s) | Speedup | Accuracy |
|---|---:|---:|---:|---:|---:|
| Sequential | 1 | 0.900493 | 11,105 | 1.00x | 89.39% |
| OpenMP | 12 | 0.215864 | 46,326 | 4.17x | 89.39% |
| SIMD (AVX2) | 1 | 0.168662 | 59,290 | 5.34x | 89.39% |
| Hybrid | 12 | 0.055946 | 178,744 | 16.10x | 89.39% |
