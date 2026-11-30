import json
import csv
import statistics
from pathlib import Path

import matplotlib.pyplot as plt


RESULTS_DIR = Path("results/gpu")
FIGURES_DIR = RESULTS_DIR / "figures"

FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# Original benchmark data recovered from Colab.
benchmarks = {
    "Original": {
        "runs": [
            2.169679552, 1.452349798, 1.395963016,
            1.419442796, 1.461409507, 1.415475839,
            1.430657324
        ],
        "accuracy": 89.39
    },
    "Optimized V1": {
        "runs": [
            1.363347045, 1.384176873, 1.330151353,
            1.357468425, 1.408134281, 1.356990384,
            2.180440681
        ],
        "accuracy": 89.39
    },
    "Optimized V2": {
        "runs": [
            1.399631030, 1.371167699, 1.982307485,
            2.022073244, 1.354011485, 1.637422863,
            1.330294054
        ],
        "accuracy": 89.39
    },
    "Optimized V3": {
        "runs": [
            1.598243571, 1.847385625, 1.534870236,
            1.905984412, 2.093543603, 1.568378206,
            1.589845609
        ],
        "accuracy": 89.39
    },
    "Optimized V4 FP16": {
        "runs": [
            1.991007179, 1.534781106, 1.519042423,
            1.556399770, 1.494939003, 1.550531214,
            1.498223546
        ],
        "accuracy": 89.39
    }
}

GPU = "NVIDIA Tesla T4"
SAMPLES = 10000
BATCH_SIZE = 1024

results = []

for name, data in benchmarks.items():

    median = statistics.median(data["runs"])

    results.append({
        "implementation": name,
        "gpu": GPU,
        "samples": SAMPLES,
        "batch_size": BATCH_SIZE,
        "median_time": median,
        "throughput": SAMPLES / median,
        "latency_ms": median * 1000 / SAMPLES,
        "accuracy": data["accuracy"],
        "runs": data["runs"]
    })


# Save consolidated JSON
with open(RESULTS_DIR / "gpu_comparison.json", "w") as f:
    json.dump(results, f, indent=4)


# Save CSV
with open(RESULTS_DIR / "gpu_comparison.csv", "w", newline="") as f:

    writer = csv.DictWriter(
        f,
        fieldnames=[
            "implementation",
            "gpu",
            "samples",
            "batch_size",
            "median_time",
            "throughput",
            "latency_ms",
            "accuracy"
        ]
    )

    writer.writeheader()

    for row in results:
        writer.writerow({
            key: value
            for key, value in row.items()
            if key != "runs"
        })


# Print results
print("\nGPU BENCHMARK COMPARISON")
print("-" * 95)

for r in results:
    print(
        f"{r['implementation']:<20}"
        f"{r['median_time']:.6f} s | "
        f"{r['throughput']:,.2f} img/s | "
        f"{r['accuracy']:.2f}%"
    )


# Generic chart function
def create_chart(values, title, ylabel, filename, decimals):

    labels = [r["implementation"] for r in results]

    fig, ax = plt.subplots(figsize=(11, 6))

    bars = ax.bar(labels, values)

    ax.set_title(title, fontsize=15)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)

    plt.xticks(rotation=15, ha="right")

    for bar, value in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{value:,.{decimals}f}",
            ha="center",
            va="bottom",
            fontsize=9
        )

    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR / filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


# Generate charts
create_chart(
    [r["median_time"] for r in results],
    "GPU End-to-End Execution Time",
    "Execution Time (seconds)",
    "execution_time.png",
    4
)

create_chart(
    [r["throughput"] for r in results],
    "GPU End-to-End Throughput",
    "Images per Second",
    "throughput.png",
    0
)

create_chart(
    [r["accuracy"] for r in results],
    "GPU Accuracy Comparison",
    "Accuracy (%)",
    "accuracy.png",
    2
)

# Relative speedup against original
baseline = results[0]["median_time"]

create_chart(
    [baseline / r["median_time"] for r in results],
    "GPU Relative Speedup",
    "Speedup (x)",
    "speedup.png",
    3
)

print("\nGenerated files:")
print("- gpu_comparison.json")
print("- gpu_comparison.csv")
print("- figures/execution_time.png")
print("- figures/throughput.png")
print("- figures/accuracy.png")
print("- figures/speedup.png")
