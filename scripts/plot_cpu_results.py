import json
import csv
from pathlib import Path

import matplotlib.pyplot as plt


RESULTS_DIR = Path("results/cpu")
OUTPUT_DIR = RESULTS_DIR / "figures"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# Load benchmark results
# --------------------------------------------------

def load_json(filename):
    with open(RESULTS_DIR / filename) as f:
        return json.load(f)


sequential = load_json("sequential.json")
openmp = load_json("openmp.json")
simd = load_json("simd.json")
hybrid = load_json("hybrid.json")


# --------------------------------------------------
# Extract best configurations
# --------------------------------------------------

openmp_best_threads, openmp_best = min(
    openmp["thread_results"].items(),
    key=lambda x: x[1]["median_time_seconds"]
)

hybrid_best = min(
    hybrid["results"],
    key=lambda x: x["median_time"]
)


# --------------------------------------------------
# Consolidate results
# --------------------------------------------------

baseline_time = sequential["median_time_seconds"]

results = [
    {
        "implementation": "Sequential",
        "threads": 1,
        "time": baseline_time,
        "throughput": sequential["throughput_images_per_second"],
        "accuracy": sequential["accuracy"]
    },
    {
        "implementation": "OpenMP",
        "threads": int(openmp_best_threads),
        "time": openmp_best["median_time_seconds"],
        "throughput": openmp_best["throughput_images_per_second"],
        "accuracy": openmp_best["accuracy"]
    },
    {
        "implementation": "SIMD (AVX2)",
        "threads": 1,
        "time": simd["median_time_seconds"],
        "throughput": simd["throughput_images_per_second"],
        "accuracy": simd["accuracy"]
    },
    {
        "implementation": "Hybrid",
        "threads": hybrid_best["threads"],
        "time": hybrid_best["median_time"],
        "throughput": hybrid_best["throughput"],
        "accuracy": hybrid_best["accuracy"]
    }
]


for result in results:
    result["speedup"] = baseline_time / result["time"]


# --------------------------------------------------
# Print comparison table
# --------------------------------------------------

print("\nCPU BENCHMARK COMPARISON")
print("-" * 95)

print(
    f"{'Implementation':<18}"
    f"{'Threads':<10}"
    f"{'Time (s)':<15}"
    f"{'Throughput':<18}"
    f"{'Speedup':<12}"
    f"{'Accuracy':<10}"
)

print("-" * 95)

for r in results:
    print(
        f"{r['implementation']:<18}"
        f"{r['threads']:<10}"
        f"{r['time']:<15.6f}"
        f"{r['throughput']:<18,.0f}"
        f"{r['speedup']:.2f}x"
        f"{r['accuracy']:.2f}%"
    )


# --------------------------------------------------
# Export CSV
# --------------------------------------------------

csv_path = RESULTS_DIR / "cpu_comparison.csv"

with open(csv_path, "w", newline="") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=[
            "implementation",
            "threads",
            "time",
            "throughput",
            "speedup",
            "accuracy"
        ]
    )

    writer.writeheader()
    writer.writerows(results)


# --------------------------------------------------
# Export Markdown table
# --------------------------------------------------

md_path = RESULTS_DIR / "cpu_comparison.md"

with open(md_path, "w") as f:
    f.write("# CPU Benchmark Comparison\n\n")

    f.write(
        "| Implementation | Threads | Time (s) | "
        "Throughput (img/s) | Speedup | Accuracy |\n"
    )

    f.write(
        "|---|---:|---:|---:|---:|---:|\n"
    )

    for r in results:
        f.write(
            f"| {r['implementation']} "
            f"| {r['threads']} "
            f"| {r['time']:.6f} "
            f"| {r['throughput']:,.0f} "
            f"| {r['speedup']:.2f}x "
            f"| {r['accuracy']:.2f}% |\n"
        )


# --------------------------------------------------
# Plot configuration
# --------------------------------------------------

implementations = [
    r["implementation"] for r in results
]

times = [r["time"] for r in results]

throughputs = [r["throughput"] for r in results]

speedups = [r["speedup"] for r in results]


def create_bar_chart(values, title, ylabel, filename, decimals):
    fig, ax = plt.subplots(figsize=(10, 6))

    bars = ax.bar(implementations, values)

    ax.set_title(title, fontsize=15)
    ax.set_ylabel(ylabel, fontsize=12)

    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)

    for bar, value in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{value:,.{decimals}f}",
            ha="center",
            va="bottom",
            fontsize=10
        )

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


# --------------------------------------------------
# Generate charts
# --------------------------------------------------

create_bar_chart(
    times,
    "CPU Execution Time Comparison",
    "Execution Time (seconds)",
    "execution_time.png",
    4
)

create_bar_chart(
    throughputs,
    "CPU Throughput Comparison",
    "Images per Second",
    "throughput.png",
    0
)

create_bar_chart(
    speedups,
    "CPU Speedup Comparison",
    "Speedup (x)",
    "speedup.png",
    2
)


# --------------------------------------------------
# Summary
# --------------------------------------------------

print("\nBEST CPU IMPLEMENTATION")
print("-" * 40)

best = min(results, key=lambda x: x["time"])

print(f"Implementation: {best['implementation']}")
print(f"Threads: {best['threads']}")
print(f"Execution time: {best['time']:.6f} s")
print(f"Throughput: {best['throughput']:,.0f} images/s")
print(f"Speedup: {best['speedup']:.2f}x")
print(f"Accuracy: {best['accuracy']:.2f}%")

print("\nGenerated files:")
print(f"- {csv_path}")
print(f"- {md_path}")
print(f"- {OUTPUT_DIR}/execution_time.png")
print(f"- {OUTPUT_DIR}/throughput.png")
print(f"- {OUTPUT_DIR}/speedup.png")

print("\nCPU ANALYSIS COMPLETED!")
