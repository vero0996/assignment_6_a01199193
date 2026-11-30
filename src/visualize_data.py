import json
import numpy as np
import matplotlib.pyplot as plt

from torchvision.datasets import FashionMNIST

# Load dataset and saved configuration
dataset = FashionMNIST(root="data", train=True, download=False)

with open("data/config.json") as f:
    config = json.load(f)

splits = np.load("data/splits.npz")
train_idx = splits["train_indices"]

class_names = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"
]

# Display 10 training images
fig, axes = plt.subplots(2, 5, figsize=(12, 6))

for i, ax in enumerate(axes.flat):
    idx = train_idx[i]
    image = dataset.data[idx].numpy()
    label = int(dataset.targets[idx])

    ax.imshow(image, cmap="gray")
    ax.set_title(class_names[label])
    ax.axis("off")

plt.suptitle("Fashion-MNIST Training Samples")
plt.tight_layout()
plt.savefig("results/fashion_mnist_samples.png", dpi=150)
plt.show()

print("Visualization completed!")
print("Saved: results/fashion_mnist_samples.png")
print("Normalization mean:", config["mean"])
print("Normalization std:", config["std"])
