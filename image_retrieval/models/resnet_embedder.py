from __future__ import annotations

import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


class ResNetEmbedderClassifier(nn.Module):
    """Transfer-learning model for classification + embedding extraction."""

    def __init__(
        self,
        num_classes: int,
        embedding_dim: int = 128,
        architecture: str = "resnet18",
        pretrained: bool = True,
        dropout: float = 0.0,
        trainable_parameter_tensors: int = 8,
    ) -> None:
        super().__init__()
        architecture = architecture.lower()
        if architecture == "resnet18":
            weights = models.ResNet18_Weights.DEFAULT if pretrained else None
            backbone = models.resnet18(weights=weights)
        elif architecture == "resnet50":
            weights = models.ResNet50_Weights.DEFAULT if pretrained else None
            backbone = models.resnet50(weights=weights)
        else:
            raise ValueError("Unsupported architecture. Use 'resnet18' or 'resnet50'.")

        in_features = backbone.fc.in_features

        # Match the notebook's fine-tuning strategy: freeze early layers and
        # only update the final portion of the pretrained backbone.
        if pretrained:
            for param in list(backbone.parameters())[:-trainable_parameter_tensors]:
                param.requires_grad = False

        backbone.fc = nn.Identity()
        self.backbone = backbone
        self.embedding_head = nn.Sequential(
            nn.Linear(in_features, embedding_dim),
            nn.BatchNorm1d(embedding_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
        )
        self.classifier = nn.Linear(embedding_dim, num_classes)

    def forward(self, x):
        backbone_features = self.backbone(x)
        embedding = self.embedding_head(backbone_features)
        return self.classifier(embedding)

    def extract_features(self, x):
        backbone_features = self.backbone(x)
        embedding = self.embedding_head(backbone_features)
        return F.normalize(embedding, p=2, dim=1)
