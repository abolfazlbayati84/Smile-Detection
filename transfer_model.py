"""ImageNet-pretrained MobileNetV3 features with a binary smile classifier."""

import torch
from torch import nn
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

from smile_model import image_tensor


WEIGHTS = MobileNet_V3_Small_Weights.IMAGENET1K_V1
TRANSFORM = WEIGHTS.transforms()


def transfer_inputs(images):
    """Convert batched baseline [-1, 1] grayscale tensors to ImageNet inputs."""
    rgb = ((images + 1) / 2).repeat(1, 3, 1, 1)
    return TRANSFORM(rgb)


def transfer_image_tensor(gray):
    return transfer_inputs(image_tensor(gray).unsqueeze(0)).squeeze(0)


class TransferSmileCNN(nn.Module):
    def __init__(self, pretrained=False):
        super().__init__()
        network = mobilenet_v3_small(weights=WEIGHTS if pretrained else None)
        self.features = network.features
        self.pool = network.avgpool
        self.classifier = nn.Sequential(
            nn.Linear(576, 128),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(128, 1),
            nn.Flatten(start_dim=0),
        )
        self.features.requires_grad_(False)
        self.features.eval()

    def train(self, mode=True):
        super().train(mode)
        # Keep pretrained batch-normalization statistics fixed during head training.
        self.features.eval()
        return self

    def extract_features(self, images):
        return self.pool(self.features(images)).flatten(1)

    def forward(self, images):
        return self.classifier(self.extract_features(images))


def load_transfer_model(checkpoint_path, device="cpu"):
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model = TransferSmileCNN().to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model, checkpoint
