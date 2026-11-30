import csv
from pathlib import Path

import matplotlib.pyplot as plt

RESULTS = Path("results")
OUTPUT = RESULTS / "final"
FIGURES = OUTPUT / "figures"

FIGURES.mkdir(parents=True, exist_ok=True)


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


# Load results
cpu = read_csv(RESULTS / "cpu/cpu_comparison.csv")
gpu = read_csv(RESULTS / "gpu/gpu_comparison.csv")
models = read_csv(RESULTS / "figures/model_comparison.csv")


# --------------------------------------------------
# 1. Combined benchmark CSV
# --------------------------------------------------

combined = []

for row in cpu:
    combined.append({
        "device": "CPU",
        "implementation": row["implementation"],
        "time_seconds": float(row["time"]),
        "throughput_images_sec": float(row["throughput"]),
        "accuracy": float(row["accuracy"]),
        "speedup": float(row["speedup"]),
        "methodology": "Native C++ inference"
    })

for row in gpu:
    combined.append({
        "device": "GPU",
        "implementation": row["implementation"],
        "time_seconds": float(row["median_time"]),
        "throughput_images_sec": float(row["throughput"]),
        "accuracy": float(row["accuracy"]),
        "speedup": "",
        "methodology": "PyTorch CUDA end-to-end, including transfers"
    })

with open(OUTPUT / "combined_benchmarks.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=combined[0].keys())
    writer.writeheader()
    writer.writerows(combined)


# --------------------------------------------------
# 2. Throughput comparison
# --------------------------------------------------

labels = [x["implementation"] for x in combined]
throughputs = [x["throughput_images_sec"] for x in combined]

plt.figure(figsize=(12, 6))
bars = plt.bar(labels, throughputs)

plt.yscale("log")
plt.ylabel("Throughput (images/second, log scale)")
plt.title("CPU vs GPU Throughput Comparison")
plt.xticks(rotation=25, ha="right")
plt.grid(axis="y", alpha=0.3)

for bar, value in zip(bars, throughputs):
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        value,
        f"{value:,.0f}",
        ha="center",
        va="bottom",
        fontsize=8
    )

plt.tight_layout()
plt.savefig(FIGURES / "cpu_gpu_throughput.png", dpi=300)
plt.close()


# --------------------------------------------------
# 3. Execution time comparison
# --------------------------------------------------

times = [x["time_seconds"] for x in combined]

plt.figure(figsize=(12, 6))
bars = plt.bar(labels, times)

plt.yscale("log")
plt.ylabel("Execution time (seconds, log scale)")
plt.title("CPU vs GPU Execution Time")
plt.xticks(rotation=25, ha="right")
plt.grid(axis="y", alpha=0.3)

for bar, value in zip(bars, times):
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        value,
        f"{value:.3f}s",
        ha="center",
        va="bottom",
        fontsize=8
    )

plt.tight_layout()
plt.savefig(FIGURES / "cpu_gpu_execution_time.png", dpi=300)
plt.close()


# --------------------------------------------------
# 4. Accuracy comparison
# --------------------------------------------------

plt.figure(figsize=(12, 6))

plt.bar(
    [x["implementation"] for x in combined],
    [x["accuracy"] for x in combined]
)

plt.ylabel("Accuracy (%)")
plt.ylim(0, 105)
plt.title("Accuracy Across CPU and GPU Implementations")
plt.xticks(rotation=25, ha="right")
plt.grid(axis="y", alpha=0.3)

plt.tight_layout()
plt.savefig(FIGURES / "cpu_gpu_accuracy.png", dpi=300)
plt.close()


# --------------------------------------------------
# 5. Model comparison
# --------------------------------------------------

model_names = [x["model"] for x in models]
model_accuracy = [float(x["validation_accuracy"]) for x in models]

plt.figure(figsize=(9, 6))
bars = plt.bar(model_names, model_accuracy)

plt.ylabel("Validation accuracy (%)")
plt.ylim(0, 105)
plt.title("Machine Learning Model Comparison")
plt.grid(axis="y", alpha=0.3)

for bar, value in zip(bars, model_accuracy):
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        value,
        f"{value:.2f}%",
        ha="center",
        va="bottom"
    )

plt.tight_layout()
plt.savefig(FIGURES / "model_accuracy_final.png", dpi=300)
plt.close()


# --------------------------------------------------
# 6. Generate summary
# --------------------------------------------------

best_cpu = max(cpu, key=lambda x: float(x["throughput"]))
best_gpu = max(gpu, key=lambda x: float(x["throughput"]))
best_model = max(models, key=lambda x: float(x["validation_accuracy"]))

summary = f"""# Final Benchmark Summary

## CPU

Best implementation: {best_cpu['implementation']}

- Execution time: {float(best_cpu['time']):.6f} seconds
- Throughput: {float(best_cpu['throughput']):,.2f} images/second
- Speedup: {float(best_cpu['speedup']):.2f}x
- Accuracy: {float(best_cpu['accuracy']):.2f}%

## GPU

Best implementation: {best_gpu['implementation']}

- GPU: {best_gpu['gpu']}
- Execution time: {float(best_gpu['median_time']):.6f} seconds
- Throughput: {float(best_gpu['throughput']):,.2f} images/second
- Accuracy: {float(best_gpu['accuracy']):.2f}%

## Machine Learning Models

Best model: {best_model['model']}

- Validation accuracy: {float(best_model['validation_accuracy']):.2f}%

## Important Methodological Note

CPU results use native C++ inference implementations.
GPU results use PyTorch CUDA end-to-end inference, including data transfers.

Therefore, CPU and GPU results should be interpreted as measurements
of the evaluated implementations and pipelines, not as a perfectly
controlled hardware-only comparison.
"""

with open(OUTPUT / "summary.md", "w") as f:
    f.write(summary)


# --------------------------------------------------
# 7. Print results
# --------------------------------------------------

print("\nFINAL BENCHMARK SUMMARY")
print("=" * 55)

print(
    f"Best CPU: {best_cpu['implementation']} | "
    f"{float(best_cpu['throughput']):,.2f} images/s"
)

print(
    f"Best GPU: {best_gpu['implementation']} | "
    f"{float(best_gpu['throughput']):,.2f} images/s"
)

print(
    f"Best Model: {best_model['model']} | "
    f"{float(best_model['validation_accuracy']):.2f}% accuracy"
)

print("\nGenerated files:")

for path in sorted(OUTPUT.rglob("*")):
    if path.is_file():
        print(f"- {path}")

print("\nFINAL COMPARISON COMPLETED!")
