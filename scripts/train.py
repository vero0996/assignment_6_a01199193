import os
import json
import time
import argparse
import random

import numpy as np
import torch
import torch.nn as nn
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import FashionMNIST
from torchvision import transforms

from src.models.flat_model import FlatFashionModel
from src.models.cnn_model import CNNFashionModel


def train_model(model, train_loader, val_loader, device, epochs, model_name):

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    history = {
        "train_loss": [],
        "val_loss": [],
        "train_accuracy": [],
        "val_accuracy": []
    }

    start_time = time.perf_counter()

    for epoch in range(epochs):

        model.train()
        train_loss = 0
        train_correct = 0
        train_total = 0

        for images, labels in train_loader:

            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            outputs = model(images)
            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            train_loss += loss.item() * images.size(0)

            predictions = outputs.argmax(dim=1)
            train_correct += (predictions == labels).sum().item()
            train_total += labels.size(0)

        train_loss /= train_total
        train_accuracy = train_correct / train_total

        model.eval()
        val_loss = 0
        val_correct = 0
        val_total = 0

        with torch.no_grad():

            for images, labels in val_loader:

                images = images.to(device)
                labels = labels.to(device)

                outputs = model(images)
                loss = criterion(outputs, labels)

                val_loss += loss.item() * images.size(0)

                predictions = outputs.argmax(dim=1)
                val_correct += (predictions == labels).sum().item()
                val_total += labels.size(0)

        val_loss /= val_total
        val_accuracy = val_correct / val_total

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_accuracy"].append(train_accuracy)
        history["val_accuracy"].append(val_accuracy)

        print(
            f"Epoch [{epoch + 1}/{epochs}] "
            f"Train Loss: {train_loss:.4f} "
            f"Val Loss: {val_loss:.4f} "
            f"Train Acc: {train_accuracy:.4f} "
            f"Val Acc: {val_accuracy:.4f}"
        )

    training_time = time.perf_counter() - start_time

    os.makedirs("checkpoints", exist_ok=True)
    os.makedirs("results", exist_ok=True)

    torch.save(
        model.state_dict(),
        f"checkpoints/{model_name}_model.pth"
    )

    metrics = {
        "model": model_name,
        "epochs": epochs,
        "training_time_seconds": training_time,
        "final_train_accuracy": history["train_accuracy"][-1],
        "final_validation_accuracy": history["val_accuracy"][-1],
        "final_train_loss": history["train_loss"][-1],
        "final_validation_loss": history["val_loss"][-1],
        "device": str(device),
        "history": history
    }

    with open(f"results/{model_name}_metrics.json", "w") as f:
        json.dump(metrics, f, indent=4)

    print(f"\n{model_name.upper()} training completed!")
    print(f"Training time: {training_time:.2f} seconds")
    print(f"Validation accuracy: {val_accuracy * 100:.2f}%")
    print(f"Checkpoint saved: checkpoints/{model_name}_model.pth")
    print(f"Metrics saved: results/{model_name}_metrics.json")


def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["flat", "cnn"], required=True)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=128)

    args = parser.parse_args()

    SEED = 42

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("Device:", device)
    print("Model:", args.model)
    print("Epochs:", args.epochs)
    print("Batch size:", args.batch_size)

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

    train_dataset = Subset(
        dataset,
        splits["train_indices"].tolist()
    )

    val_dataset = Subset(
        dataset,
        splits["val_indices"].tolist()
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False
    )

    if args.model == "flat":
        model = FlatFashionModel()
    else:
        model = CNNFashionModel()

    model = model.to(device)

    total_params = sum(p.numel() for p in model.parameters())

    print("Training samples:", len(train_dataset))
    print("Validation samples:", len(val_dataset))
    print("Parameters:", total_params)

    train_model(
        model,
        train_loader,
        val_loader,
        device,
        args.epochs,
        args.model
    )


if __name__ == "__main__":
    main()
