from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from image_retrieval.models.resnet_embedder import ResNetEmbedderClassifier
from image_retrieval.models.small_cnn import SmallCNN


def build_model(
    model_name: str,
    num_classes: int,
    embedding_dim: int,
    pretrained: bool = True,
) -> torch.nn.Module:
    model_name = model_name.lower()
    if model_name == "small_cnn":
        return SmallCNN(num_classes=num_classes, embedding_size=embedding_dim)
    if model_name in {"resnet18", "resnet50"}:
        return ResNetEmbedderClassifier(
            num_classes=num_classes,
            embedding_dim=embedding_dim,
            architecture=model_name,
            pretrained=pretrained,
        )
    raise ValueError("Unsupported model_name. Use one of: small_cnn, resnet18, resnet50.")


def load_model_from_checkpoint(
    checkpoint_path: str | Path,
    device: torch.device,
) -> tuple[torch.nn.Module, dict[str, Any]]:
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model = build_model(
        model_name=checkpoint["model_name"],
        num_classes=checkpoint["num_classes"],
        embedding_dim=checkpoint["embedding_dim"],
        pretrained=False,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    return model, checkpoint

