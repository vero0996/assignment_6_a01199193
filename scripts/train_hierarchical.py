import os
import json
import random
import numpy as np
import torch
import torch.nn as nn
import sys
sys.path.append(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import FashionMNIST
from torchvision import transforms

from src.models.hierarchical_model import (
    GROUPS,
    GROUP_TO_INDEX,
    RouterFashionModel,
    SpecialistFashionModel
)


SEED = 42
EPOCHS = 10
BATCH_SIZE = 128
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)


def train_model(model, train_loader, val_loader, epochs, name):

    model = model.to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(epochs):

        model.train()
        train_correct = 0
        train_total = 0

        for images, labels in train_loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            train_correct += (
                outputs.argmax(dim=1) == labels
            ).sum().item()

            train_total += labels.size(0)

        train_accuracy = train_correct / train_total

        model.eval()
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(DEVICE)
                labels = labels.to(DEVICE)

                outputs = model(images)

                val_correct += (
                    outputs.argmax(dim=1) == labels
                ).sum().item()

                val_total += labels.size(0)

        val_accuracy = val_correct / val_total

        print(
            f"{name} | Epoch {epoch + 1}/{epochs} "
            f"| Train: {train_accuracy:.4f} "
            f"| Validation: {val_accuracy:.4f}"
        )

    os.makedirs("checkpoints", exist_ok=True)
    os.makedirs("results", exist_ok=True)

    torch.save(
        model.state_dict(),
        f"checkpoints/{name}_model.pth"
    )

    metrics = {
        "model": name,
        "epochs": epochs,
        "training_accuracy": train_accuracy,
        "validation_accuracy": val_accuracy,
        "parameters": sum(
            p.numel() for p in model.parameters()
        )
    }

    with open(f"results/{name}_metrics.json", "w") as f:
        json.dump(metrics, f, indent=4)

    print(f"{name} saved successfully!\n")

    return model


def main():

    set_seed()

    print("Device:", DEVICE)

    with open("data/config.json") as f:
        config = json.load(f)

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(
            (config["mean"],),
            (config["std"],)
        )
    ])

    dataset = FashionMNIST(
        root="data",
        train=True,
        download=True,
        transform=transform
    )

    splits = np.load("data/splits.npz")

    train_indices = splits["train_indices"]
    val_indices = splits["val_indices"]

    labels = np.array(dataset.targets)

    # Generate router labels from original class labels
    class_to_group = {}

    for group_name, classes in GROUPS.items():
        for class_id in classes:
            class_to_group[class_id] = GROUP_TO_INDEX[group_name]

    router_labels = np.array([
        class_to_group[label] for label in labels
    ])

    # Train router
    train_router = Subset(
        dataset,
        train_indices.tolist()
    )

    val_router = Subset(
        dataset,
        val_indices.tolist()
    )

    train_router_loader = DataLoader(
        train_router,
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    val_router_loader = DataLoader(
        val_router,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    # Router targets are group IDs, not original classes
    train_router_loader = [
        (images, torch.tensor(router_labels[batch_indices]))
        for images, batch_indices in []
    ]

    class RouterDataset(torch.utils.data.Dataset):
        def __init__(self, base_dataset, indices):
            self.base_dataset = base_dataset
            self.indices = indices

        def __len__(self):
            return len(self.indices)

        def __getitem__(self, idx):
            original_idx = self.indices[idx]
            image, _ = self.base_dataset[original_idx]
            return image, int(router_labels[original_idx])

    train_router_loader = DataLoader(
        RouterDataset(dataset, train_indices),
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    val_router_loader = DataLoader(
        RouterDataset(dataset, val_indices),
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    print("\nTraining router...")
    train_model(
        RouterFashionModel(),
        train_router_loader,
        val_router_loader,
        EPOCHS,
        "router"
    )

    # Train specialists
    for group_name, classes in GROUPS.items():

        if group_name == "accessories":
            continue

        print(f"\nTraining {group_name} specialist...")

        class_to_local = {
            original: local
            for local, original in enumerate(classes)
        }

        specialist_train_indices = [
            idx for idx in train_indices
            if labels[idx] in classes
        ]

        specialist_val_indices = [
            idx for idx in val_indices
            if labels[idx] in classes
        ]

        class SpecialistDataset(torch.utils.data.Dataset):
            def __init__(self, indices):
                self.indices = indices

            def __len__(self):
                return len(self.indices)

            def __getitem__(self, idx):
                original_idx = self.indices[idx]
                image, _ = dataset[original_idx]
                local_label = class_to_local[
                    int(labels[original_idx])
                ]
                return image, local_label

        specialist_train_loader = DataLoader(
            SpecialistDataset(specialist_train_indices),
            batch_size=BATCH_SIZE,
            shuffle=True
        )

        specialist_val_loader = DataLoader(
            SpecialistDataset(specialist_val_indices),
            batch_size=BATCH_SIZE,
            shuffle=False
        )

        specialist = SpecialistFashionModel(len(classes))

        train_model(
            specialist,
            specialist_train_loader,
            specialist_val_loader,
            EPOCHS,
            group_name
        )


if __name__ == "__main__":
    main()
