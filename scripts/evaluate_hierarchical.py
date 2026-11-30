import os
import sys
import json
import numpy as np
import torch

sys.path.append(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)

from torch.utils.data import DataLoader, Subset
from torchvision.datasets import FashionMNIST
from torchvision import transforms

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    recall_score,
    confusion_matrix
)

from src.models.hierarchical_model import (
    GROUPS,
    RouterFashionModel,
    SpecialistFashionModel
)


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 128

GROUP_NAMES = list(GROUPS.keys())

SPECIALISTS = {
    0: ("upper_body", [0, 2, 4, 6]),
    1: ("lower_body", [1, 3]),
    2: ("footwear", [5, 7, 9])
}


def load_model(model_class, checkpoint):
    model = model_class().to(DEVICE)
    model.load_state_dict(
        torch.load(checkpoint, map_location=DEVICE)
    )
    model.eval()
    return model


def predict_with_routes(images, routes, specialists):
    predictions = torch.empty(
        len(images), dtype=torch.long, device=DEVICE
    )

    # Accessories: original class 8
    accessory_mask = routes == 3
    predictions[accessory_mask] = 8

    # Route remaining images to their specialists
    for group_id, (name, classes) in SPECIALISTS.items():

        mask = routes == group_id

        if not mask.any():
            continue

        outputs = specialists[name](images[mask])
        local_predictions = outputs.argmax(dim=1)

        class_mapping = torch.tensor(
            classes, device=DEVICE
        )

        predictions[mask] = class_mapping[local_predictions]

    return predictions


def main():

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
    val_indices = splits["val_indices"]

    val_dataset = Subset(
        dataset, val_indices.tolist()
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    # Load trained models
    router = load_model(
        RouterFashionModel,
        "checkpoints/router_model.pth"
    )

    specialists = {}

    for name, classes in SPECIALISTS.values():
        specialists[name] = load_model(
            lambda: SpecialistFashionModel(len(classes)),
            f"checkpoints/{name}_model.pth"
        )

    all_labels = []
    all_predictions = []
    all_oracle_predictions = []
    all_router_predictions = []
    all_true_groups = []

    class_to_group = {}

    for group_id, classes in enumerate(GROUPS.values()):
        for class_id in classes:
            class_to_group[class_id] = group_id

    print("\nEvaluating hierarchical model...")

    with torch.no_grad():

        for images, labels in val_loader:

            images = images.to(DEVICE)

            # Router predicts groups using images only
            router_outputs = router(images)
            predicted_groups = router_outputs.argmax(dim=1)

            # True groups are used only for evaluation
            true_groups = torch.tensor(
                [class_to_group[int(label)] for label in labels],
                device=DEVICE
            )

            # Real hierarchical inference
            predictions = predict_with_routes(
                images, predicted_groups, specialists
            )

            # Oracle: specialists receive the correct group
            oracle_predictions = predict_with_routes(
                images, true_groups, specialists
            )

            all_labels.extend(labels.numpy())
            all_predictions.extend(predictions.cpu().numpy())
            all_oracle_predictions.extend(
                oracle_predictions.cpu().numpy()
            )
            all_router_predictions.extend(
                predicted_groups.cpu().numpy()
            )
            all_true_groups.extend(true_groups.cpu().numpy())

    y_true = np.array(all_labels)
    y_pred = np.array(all_predictions)
    y_oracle = np.array(all_oracle_predictions)

    router_accuracy = accuracy_score(
        all_true_groups, all_router_predictions
    )

    results = {
        "validation_samples": len(y_true),
        "router_accuracy": router_accuracy,
        "hierarchical_accuracy": accuracy_score(y_true, y_pred),
        "oracle_hierarchical_accuracy": accuracy_score(
            y_true, y_oracle
        ),
        "macro_f1": f1_score(
            y_true, y_pred, average="macro"
        ),
        "per_class_recall": recall_score(
            y_true, y_pred, average=None
        ).tolist(),
        "confusion_matrix": confusion_matrix(
            y_true, y_pred
        ).tolist(),
        "router_confusion_matrix": confusion_matrix(
            all_true_groups,
            all_router_predictions,
            labels=[0, 1, 2, 3]
        ).tolist(),
        "group_names": GROUP_NAMES
    }

    os.makedirs("results", exist_ok=True)

    with open(
        "results/hierarchical_metrics.json", "w"
    ) as f:
        json.dump(results, f, indent=4)

    print("\n========== RESULTS ==========")
    print(f"Router accuracy: {router_accuracy:.4f}")
    print(
        f"Hierarchical accuracy: "
        f"{results['hierarchical_accuracy']:.4f}"
    )
    print(
        f"Oracle accuracy: "
        f"{results['oracle_hierarchical_accuracy']:.4f}"
    )
    print(f"Macro F1: {results['macro_f1']:.4f}")

    print("\nPer-class recall:")

    for class_id, recall in enumerate(
        results["per_class_recall"]
    ):
        print(f"Class {class_id}: {recall:.4f}")

    print("\nSaved: results/hierarchical_metrics.json")


if __name__ == "__main__":
    main()
