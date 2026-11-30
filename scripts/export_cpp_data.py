import json
import numpy as np
import torch
from torchvision.datasets import FashionMNIST

# Load preprocessing configuration
with open("data/config.json") as f:
    config = json.load(f)

# Load validation indices
splits = np.load("data/splits.npz")
val_indices = splits["val_indices"]

# Load dataset
dataset = FashionMNIST(
    root="data",
    train=True,
    download=False
)

# Prepare validation images
images = dataset.data[val_indices].numpy().astype(np.float32)

images = images / 255.0
images = (images - config["mean"]) / config["std"]

images = images.reshape(-1, 784)

# Prepare labels
labels = dataset.targets[val_indices].numpy().astype(np.uint8)

# Export validation data
images.tofile("data/cpp/validation_images.bin")
labels.tofile("data/cpp/validation_labels.bin")

# Load trained model weights
checkpoint = torch.load(
    "checkpoints/flat_model.pth",
    map_location="cpu",
    weights_only=True
)

# Export weights and biases
layers = {
    "w1": "network.1.weight",
    "b1": "network.1.bias",
    "w2": "network.3.weight",
    "b2": "network.3.bias",
    "w3": "network.5.weight",
    "b3": "network.5.bias"
}

for name, key in layers.items():

    tensor = checkpoint[key].numpy().astype(np.float32)

    tensor.tofile(f"data/cpp/{name}.bin")

    print(f"{name}: {tensor.shape}")

print("\nC++ data export completed!")
print("Validation images:", images.shape)
print("Validation labels:", labels.shape)
print("Output directory: data/cpp/")
