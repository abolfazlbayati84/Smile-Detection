"""Consistent model construction for controlled preprocessing and tuning trials."""

import torch
from torch import nn
from torch.nn import functional as F
from torchvision import models

from smile_model import SmileCNN


WEIGHTS = {
    "resnet18": models.ResNet18_Weights.IMAGENET1K_V1,
    "efficientnet_b0": models.EfficientNet_B0_Weights.IMAGENET1K_V1,
    "mobilenet_v3_small": models.MobileNet_V3_Small_Weights.IMAGENET1K_V1,
}


class CenterAveragePool(nn.Module):
    """Produce 6 x 6 features using deterministic, non-overlapping average pooling."""

    def forward(self, image):
        height, width = image.shape[-2:]
        kernel_height, kernel_width = height // 6, width // 6
        top, left = (height - 6 * kernel_height) // 2, (width - 6 * kernel_width) // 2
        image = image[:, :, top:top + 6 * kernel_height, left:left + 6 * kernel_width]
        return F.avg_pool2d(image, (kernel_height, kernel_width))


class StudyModel(nn.Module):
    def __init__(self, config, pretrained=False):
        super().__init__()
        self.config = config
        self.finetuning = config["architecture"] == "scratch_cnn"
        architecture = config["architecture"]
        if architecture == "scratch_cnn":
            network = SmileCNN(3 if config["color"] == "rgb" else 1, config["dropout"])
            self.features = network.features
            self.features[-1] = CenterAveragePool()
            self.pool = nn.Identity()
            self.classifier = network.classifier
            self.blocks_to_train = len(self.features)
        else:
            network = getattr(models, architecture)(weights=WEIGHTS[architecture] if pretrained else None)
            if architecture == "resnet18":
                self.features = nn.Sequential(*list(network.children())[:-2])
                feature_count = 512
                count = 1 if config["tune"] == "last" else 2
            else:
                self.features = network.features
                feature_count = 1280 if architecture == "efficientnet_b0" else 576
                count = 2 if config["tune"] == "last" else 4
            self.pool = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(1))
            if config["hidden"]:
                self.classifier = nn.Sequential(
                    nn.Linear(feature_count, config["hidden"]), nn.ReLU(),
                    nn.Dropout(config["dropout"]), nn.Linear(config["hidden"], 1), nn.Flatten(0),
                )
            else:
                self.classifier = nn.Sequential(
                    nn.Dropout(config["dropout"]), nn.Linear(feature_count, 1), nn.Flatten(0),
                )
            self.blocks_to_train = {
                "head": 0, "last": count, "last2": count, "all": len(self.features),
            }[config["tune"]]
            self.features.requires_grad_(False)
        mean = [0.5] if architecture == "scratch_cnn" else [0.485, 0.456, 0.406]
        std = [0.5] if architecture == "scratch_cnn" else [0.229, 0.224, 0.225]
        self.register_buffer("mean", torch.tensor(mean).view(1, -1, 1, 1))
        self.register_buffer("std", torch.tensor(std).view(1, -1, 1, 1))

    def enable_finetuning(self):
        self.finetuning = True
        if self.blocks_to_train:
            for block in list(self.features.children())[-self.blocks_to_train:]:
                block.requires_grad_(True)

    def train(self, mode=True):
        super().train(mode)
        if self.config["architecture"] == "scratch_cnn":
            return self
        self.features.eval()
        if self.finetuning and self.blocks_to_train:
            for block in list(self.features.children())[-self.blocks_to_train:]:
                block.train(mode)
        if not self.config["update_bn"]:
            for module in self.features.modules():
                if isinstance(module, nn.BatchNorm2d):
                    module.eval()
        return self

    def forward(self, image):
        if self.config["architecture"] != "scratch_cnn" and image.shape[1] == 1:
            image = image.repeat(1, 3, 1, 1)
        return self.classifier(self.pool(self.features((image - self.mean) / self.std))).reshape(-1)


def load_study_model(path, device="cpu"):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = StudyModel(checkpoint["config"]).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model, checkpoint
