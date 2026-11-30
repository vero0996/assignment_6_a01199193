import os
import sys
import json
import time
import statistics
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.models.flat_model import FlatFashionModel
from src.models.cnn_model import CNNFashionModel

# Configuration
THREAD_COUNTS = [1, 2, 4]
BATCH_SIZE = 128
REPEATS = 3

with open("data/config.json") as f:
    config = json.load(f)

splits = __import__("numpy").load("data/splits.npz")

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(config["mean"], config["std"])
])

dataset = datasets.FashionMNIST(
    root="data",
    train=True,
    download=True,
    transform=transform
)

val_dataset = Subset(dataset, splits["val_indices"])
loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

device = torch.device("cpu")

models = {
    "flat": FlatFashionModel(),
    "cnn": CNNFashionModel()
}

results = {}

for model_name, model in models.items():
    checkpoint = torch.load(
        f"checkpoints/{model_name}_model.pth",
        map_location=device,
        weights_only=True
    )
    model.load_state_dict(checkpoint)
    model.eval()

    results[model_name] = {}

    for threads in THREAD_COUNTS:
        torch.set_num_threads(threads)

        # Warm-up
        with torch.inference_mode():
            for i, (images, _) in enumerate(loader):
                model(images)
                if i == 4:
                    break

        times = []

        for _ in range(REPEATS):
            start = time.perf_counter()

            with torch.inference_mode():
                for images, _ in loader:
                    model(images)

            times.append(time.perf_counter() - start)

        median_time = statistics.median(times)

        results[model_name][str(threads)] = {
            "median_time_seconds": median_time,
            "throughput_images_per_second": len(val_dataset) / median_time
        }

        print(
            f"{model_name.upper()} | Threads: {threads} | "
            f"Time: {median_time:.4f}s | "
            f"Throughput: {len(val_dataset) / median_time:.2f} images/s"
        )

with open("results/thread_benchmark.json", "w") as f:
    json.dump(results, f, indent=4)

print("\nThread benchmark completed!")
