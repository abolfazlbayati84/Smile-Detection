"""Pretrained CNNs with trainable final feature blocks for smile detection."""

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import (
    EfficientNet_B0_Weights,
    ResNet18_Weights,
    efficientnet_b0,
    resnet18,
)


class FineTuneSmileCNN(nn.Module):
    def __init__(self, architecture, image_size=160, pretrained=False):
        super().__init__()
        self.architecture = architecture
        self.image_size = image_size
        self.finetuning = False
        if architecture == "efficientnet_b0":
            network = efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None)
            self.features = network.features
            feature_count = 1280
            self.trainable_blocks = 2
        elif architecture == "resnet18":
            network = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
            self.features = nn.Sequential(*list(network.children())[:-2])
            feature_count = 512
            self.trainable_blocks = 1
        else:
            raise ValueError(f"Unsupported architecture: {architecture}")
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(nn.Dropout(0.4), nn.Linear(feature_count, 1))
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        self.features.requires_grad_(False)

    def enable_finetuning(self):
        self.finetuning = True
        for block in list(self.features.children())[-self.trainable_blocks:]:
            block.requires_grad_(True)

    def train(self, mode=True):
        super().train(mode)
        self.features.eval()
        if self.finetuning:
            for block in list(self.features.children())[-self.trainable_blocks:]:
                block.train(mode)
        # Small face batches should not overwrite ImageNet running statistics.
        for module in self.features.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.eval()
        return self

    def forward(self, images):
        # Accept the same [-1, 1] grayscale tensors as the baseline.
        rgb = ((images + 1) / 2).repeat(1, 3, 1, 1)
        rgb = F.interpolate(rgb, size=(self.image_size, self.image_size),
                            mode="bilinear", align_corners=False, antialias=True)
        normalized = (rgb - self.mean) / self.std
        features = self.pool(self.features(normalized)).flatten(1)
        return self.classifier(features).squeeze(1)


def load_finetuned_model(checkpoint_path, device="cpu"):
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    config = checkpoint["config"]
    model = FineTuneSmileCNN(config["architecture"], config["image_size"]).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model, checkpoint
