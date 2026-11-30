import torch
import torch.nn as nn


# Original Fashion-MNIST labels
GROUPS = {
    "upper_body": [0, 2, 4, 6],
    "lower_body": [1, 3],
    "footwear": [5, 7, 9],
    "accessories": [8]
}

# Router output labels
GROUP_TO_INDEX = {
    "upper_body": 0,
    "lower_body": 1,
    "footwear": 2,
    "accessories": 3
}


class RouterFashionModel(nn.Module):
    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(28 * 28, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 4)
        )

    def forward(self, x):
        return self.network(x)


class SpecialistFashionModel(nn.Module):
    def __init__(self, num_classes):
        super().__init__()

        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(28 * 28, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        return self.network(x)

