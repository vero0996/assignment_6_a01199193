import os
import sys
import json
import time
import resource
import argparse

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import FashionMNIST
from torchvision import transforms

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.models.flat_model import FlatFashionModel
from src.models.cnn_model import CNNFashionModel


def benchmark_model(model, loader, device):

    model.eval()

    total_correct = 0
    total_samples = 0
    total_time = 0
    total_batches = 0

    with torch.inference_mode():

        for images, labels in loader:

            images = images.to(device)
            labels = labels.to(device)

            start = time.perf_counter()
            outputs = model(images)
            elapsed = time.perf_counter() - start

            total_time += elapsed
            total_batches += 1

            predictions = outputs.argmax(dim=1)

            total_correct += (predictions == labels).sum().item()
            total_samples += labels.size(0)

    accuracy = total_correct / total_samples
    throughput = total_samples / total_time

    return {
        "accuracy": accuracy,
        "total_inference_time": total_time,
        "average_batch_latency_ms": (total_time / total_batches) * 1000,
        "average_image_latency_ms": (total_time / total_samples) * 1000,
        "throughput_images_per_second": throughput
    }


def main():

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--batch-sizes",
        nargs="+",
        type=int,
        default=[1, 32, 128, 256]
    )
    args = parser.parse_args()

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    torch.manual_seed(42)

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

    val_dataset = Subset(
        dataset,
        splits["val_indices"].tolist()
    )

    models = {
        "flat": FlatFashionModel(),
        "cnn": CNNFashionModel()
    }

    results = {}

    print("Device:", device)
    print("Validation samples:", len(val_dataset))

    for name, model in models.items():

        checkpoint = f"checkpoints/{name}_model.pth"

        model.load_state_dict(
            torch.load(checkpoint, map_location=device, weights_only=True)
        )

        model = model.to(device)

        parameters = sum(
            p.numel() for p in model.parameters()
        )

        results[name] = {
            "parameters": parameters,
            "batch_results": {}
        }

        print(f"\n{'=' * 40}")
        print(f"Benchmarking {name.upper()}")
        print(f"Parameters: {parameters:,}")

        for batch_size in args.batch_sizes:

            loader = DataLoader(
                val_dataset,
                batch_size=batch_size,
                shuffle=False
            )

            metrics = benchmark_model(
                model,
                loader,
                device
            )

            results[name]["batch_results"][str(batch_size)] = metrics

            print(f"\nBatch size: {batch_size}")
            print(f"Accuracy: {metrics['accuracy'] * 100:.2f}%")
            print(f"Average batch latency: {metrics['average_batch_latency_ms']:.4f} ms")
            print(f"Average image latency: {metrics['average_image_latency_ms']:.4f} ms")
            print(f"Throughput: {metrics['throughput_images_per_second']:.2f} images/sec")

    memory_mb = resource.getrusage(
        resource.RUSAGE_SELF
    ).ru_maxrss / 1024

    results["system"] = {
        "device": str(device),
        "peak_process_memory_mb": memory_mb
    }

    os.makedirs("results", exist_ok=True)

    with open("results/benchmark_results.json", "w") as f:
        json.dump(results, f, indent=4)

    print("\nBenchmark completed!")
    print(f"Peak process memory: {memory_mb:.2f} MB")
    print("Results saved: results/benchmark_results.json")


if __name__ == "__main__":
    main()
