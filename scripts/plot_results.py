import json
import matplotlib.pyplot as plt
import numpy as np

with open("results/benchmark_results.json") as f:
    results = json.load(f)

models = ["flat", "cnn"]
labels = ["Flat Model", "CNN Model"]

# 1. Accuracy comparison
accuracies = [
    results[m]["batch_results"]["128"]["accuracy"] * 100
    for m in models
]

plt.figure(figsize=(8, 5))
plt.bar(labels, accuracies)
plt.ylabel("Accuracy (%)")
plt.title("Model Accuracy Comparison")
plt.ylim(0, 100)
plt.savefig("results/accuracy_comparison.png", dpi=300)
plt.close()

# 2. Throughput comparison
batch_sizes = [1, 32, 128, 256]

plt.figure(figsize=(8, 5))

for model, label in zip(models, labels):
    throughput = [
        results[model]["batch_results"][str(b)]["throughput_images_per_second"]
        for b in batch_sizes
    ]

    plt.plot(batch_sizes, throughput, marker="o", label=label)

plt.xlabel("Batch Size")
plt.ylabel("Throughput (images/second)")
plt.title("Inference Throughput Comparison")
plt.legend()
plt.grid(True)
plt.savefig("results/throughput_comparison.png", dpi=300)
plt.close()

# 3. Inference latency comparison
plt.figure(figsize=(8, 5))

for model, label in zip(models, labels):
    latency = [
        results[model]["batch_results"][str(b)]["average_image_latency_ms"]
        for b in batch_sizes
    ]

    plt.plot(batch_sizes, latency, marker="o", label=label)

plt.xlabel("Batch Size")
plt.ylabel("Latency per Image (ms)")
plt.title("Inference Latency Comparison")
plt.legend()
plt.grid(True)
plt.savefig("results/latency_comparison.png", dpi=300)
plt.close()

print("All comparison graphs generated successfully!")
print("Saved in results/")
