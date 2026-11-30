import json
import matplotlib.pyplot as plt

models = ["Flat", "CNN", "Hierarchical"]

accuracies = []

for name in ["flat", "cnn", "hierarchical"]:

    with open(f"results/{name}_metrics.json") as f:
        metrics = json.load(f)

    if name == "hierarchical":
        accuracy = metrics["hierarchical_accuracy"]
    else:
        accuracy = metrics["final_validation_accuracy"]

    accuracies.append(accuracy * 100)

plt.figure(figsize=(8, 5))

bars = plt.bar(models, accuracies)

plt.ylabel("Validation Accuracy (%)")
plt.title("Fashion-MNIST Model Accuracy Comparison")
plt.ylim(0, 100)

for bar, value in zip(bars, accuracies):
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        value + 1,
        f"{value:.2f}%",
        ha="center"
    )

plt.tight_layout()
plt.savefig("results/model_accuracy_comparison.png", dpi=300)
plt.close()

print("Accuracy comparison saved!")
