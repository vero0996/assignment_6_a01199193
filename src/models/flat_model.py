import torch
import torch.nn as nn


class FlatFashionModel(nn.Module):
    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(28 * 28, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 10)
        )

    def forward(self, x):
        return self.network(x)


if __name__ == "__main__":
    model = FlatFashionModel()
    sample = torch.randn(1, 1, 28, 28)

    output = model(sample)

    total_params = sum(p.numel() for p in model.parameters())

    print("Flat model created successfully")
    print("Input shape:", sample.shape)
    print("Output shape:", output.shape)
    print("Total parameters:", total_params)
