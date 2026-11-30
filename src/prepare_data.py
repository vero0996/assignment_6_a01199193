import json
import numpy as np
import torch

from torchvision.datasets import FashionMNIST
from sklearn.model_selection import train_test_split

# Reproducibility
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

# Download official training partition only
dataset = FashionMNIST(
    root="data",
    train=True,
    download=True
)

labels = np.array(dataset.targets)

# Stratified split: 50,000 training / 10,000 validation
train_idx, val_idx = train_test_split(
    np.arange(len(dataset)),
    test_size=10000,
    random_state=SEED,
    stratify=labels
)

# Calculate normalization statistics using training images only
images = dataset.data[train_idx].float() / 255.0

mean = images.mean().item()
std = images.std().item()

# Save split indices
np.savez(
    "data/splits.npz",
    train_indices=train_idx,
    val_indices=val_idx
)

# Save preprocessing configuration
config = {
    "seed": SEED,
    "training_samples": len(train_idx),
    "validation_samples": len(val_idx),
    "mean": mean,
    "std": std,
    "image_size": [28, 28],
    "num_classes": 10
}

with open("data/config.json", "w") as f:
    json.dump(config, f, indent=4)

print("Dataset preparation completed!")
print(f"Training images: {len(train_idx)}")
print(f"Validation images: {len(val_idx)}")
print(f"Mean: {mean:.6f}")
print(f"Std: {std:.6f}")
print(f"Seed: {SEED}")
print("Saved: data/splits.npz")
print("Saved: data/config.json")
