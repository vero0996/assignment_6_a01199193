import json
import csv
from pathlib import Path

import matplotlib.pyplot as plt


RESULTS_DIR = Path("results")
OUTPUT_DIR = RESULTS_DIR / "figures"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# Load model metrics
with open(RESULTS_DIR / "flat_metrics.json") as f:
    flat = json.load(f)

with open(RESULTS_DIR / "cnn_metrics.json") as f:
    cnn = json.load(f)

with open(RESULTS_DIR / "hierarchical_metrics.json") as f:
    hierarchical = json.load(f)


# Consolidate validation accuracy
models = [
    {
        "model": "Flat",
        "validation_accuracy": flat["final_validation_accuracy"] * 100,
        "training_accuracy": flat["final_train_accuracy"] * 100,
        "training_time": flat["training_time_seconds"],
        "parameters": 235146
    },
    {
        "model": "CNN",
        "validation_accuracy": cnn["final_validation_accuracy"] * 100,
        "training_accuracy": cnn["final_train_accuracy"] * 100,
        "training_time": cnn["training_time_seconds"],
        "parameters": 421642
    },
    {
        "model": "Hierarchical",
        "validation_accuracy": hierarchical["hierarchical_accuracy"] * 100,
        "training_accuracy": None,
        "training_time": None,
        "parameters": None
    }
]


# Export CSV
with open(OUTPUT_DIR / "model_comparison.csv", "w", newline="") as f:

    writer = csv.DictWriter(
        f,
        fieldnames=[
            "model",
            "validation_accuracy",
            "training_accuracy",
            "training_time",
            "parameters"
        ]
    )

    writer.writeheader()
    writer.writerows(models)


# Print comparison
print("\nMODEL ACCURACY COMPARISON")
print("-" * 65)

for model in models:
    print(
        f"{model['model']:<15}"
        f"Validation: {model['validation_accuracy']:.2f}%"
    )


# Validation accuracy chart
labels = [m["model"] for m in models]
accuracy = [m["validation_accuracy"] for m in models]

fig, ax = plt.subplots(figsize=(9, 6))

bars = ax.bar(labels, accuracy)

ax.set_title("Model Validation Accuracy Comparison", fontsize=15)
ax.set_ylabel("Validation Accuracy (%)")
ax.set_ylim(0, 105)
ax.grid(axis="y", alpha=0.3)
ax.set_axisbelow(True)

for bar, value in zip(bars, accuracy):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 1,
        f"{value:.2f}%",
        ha="center",
        fontsize=11
    )

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "model_accuracy_comparison.png", dpi=300)
plt.close()


# Training time chart
training_models = [m for m in models if m["training_time"] is not None]

labels = [m["model"] for m in training_models]
times = [m["training_time"] for m in training_models]

fig, ax = plt.subplots(figsize=(8, 5))

bars = ax.bar(labels, times)

ax.set_title("Model Training Time Comparison", fontsize=15)
ax.set_ylabel("Training Time (seconds)")
ax.grid(axis="y", alpha=0.3)
ax.set_axisbelow(True)

for bar, value in zip(bars, times):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height(),
        f"{value:.2f} s",
        ha="center",
        va="bottom"
    )

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "model_training_time.png", dpi=300)
plt.close()


# Hierarchical architecture metrics
hierarchical_summary = {
    "router_accuracy": hierarchical["router_accuracy"] * 100,
    "final_accuracy": hierarchical["hierarchical_accuracy"] * 100,
    "oracle_accuracy": hierarchical["oracle_hierarchical_accuracy"] * 100,
    "macro_f1": hierarchical["macro_f1"]
}

with open(OUTPUT_DIR / "hierarchical_summary.json", "w") as f:
    json.dump(hierarchical_summary, f, indent=4)


print("\nGenerated files:")
print("- results/figures/model_comparison.csv")
print("- results/figures/model_accuracy_comparison.png")
print("- results/figures/model_training_time.png")
print("- results/figures/hierarchical_summary.json")

print("\nMODEL COMPARISON COMPLETED!")
