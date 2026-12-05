"""Baseline smile classifier and its input conversion."""

import numpy as np
import torch
from torch import nn


def image_tensor(gray):
    """Convert a 96 x 96 grayscale crop into a normalized CHW tensor."""
    if gray is None or gray.shape != (96, 96):
        raise ValueError("Expected a 96 x 96 grayscale face crop.")
    return torch.from_numpy(gray.astype(np.float32)).unsqueeze(0) / 127.5 - 1


class SmileCNN(nn.Module):
    def __init__(self, input_channels=1, dropout=0.4):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(input_channels, 16, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.AdaptiveAvgPool2d((6, 6)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 6 * 6, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1),
        )

    def forward(self, images):
        return self.classifier(self.features(images)).squeeze(1)


def load_model(checkpoint_path, device="cpu"):
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model = SmileCNN().to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model, checkpoint
