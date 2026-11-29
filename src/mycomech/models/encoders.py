import torch
from torch import nn


class ImageCNN(nn.Module):
    """Small CNN: 64x64 grey image -> 16-d embedding and C-object count."""

    def __init__(self, dim=16):
        super().__init__()
        def block(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(),
                                 nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2))
        self.features = nn.Sequential(block(1, 16), block(16, 32), block(32, 64),
                                      nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.embed = nn.Linear(64, dim)
        self.count = nn.Linear(dim, 1)

    def forward(self, x):
        """x: (B, 64, 64) uint8 -> (embedding (B, dim), log expected count (B,))"""
        x = x.float().unsqueeze(1) / 255.0
        e = torch.relu(self.embed(self.features(x)))
        return e, self.count(e).squeeze(-1)
