"""Equal-probability ensemble of the aligned baseline and fine-tuned CNNs."""

import hashlib
import json
from pathlib import Path

import torch
from torch import nn

from finetune_model import load_finetuned_model
from smile_model import load_model


class SmileEnsemble(nn.Module):
    def __init__(self, models):
        super().__init__()
        self.models = nn.ModuleList(models)

    def forward(self, images):
        probabilities = torch.stack([model(images).sigmoid() for model in self.models])
        return torch.logit(probabilities.mean(0), eps=1e-6)


def load_ensemble(descriptor_path, device="cpu"):
    descriptor = json.loads(Path(descriptor_path).read_text(encoding="utf-8"))
    loaders = {"baseline": load_model, "finetuned": load_finetuned_model}
    models = []
    for item in descriptor["models"]:
        path = Path(item["checkpoint"])
        if hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]:
            raise ValueError(f"Ensemble checkpoint changed: {path}")
        model, _ = loaders[item["kind"]](path, device)
        models.append(model)
    ensemble = SmileEnsemble(models).to(device).eval()
    return ensemble, descriptor
