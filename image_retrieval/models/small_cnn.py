from __future__ import annotations

import torch.nn as nn
import torch.nn.functional as F


class SmallCNN(nn.Module):
    """Small CNN baseline model for image classification and feature extraction."""

    def __init__(self, num_classes: int, embedding_size: int = 128) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(16, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.adaptive_pool = nn.AdaptiveAvgPool2d((8, 8))
        feature_size = 128 * 8 * 8  # For input resolution 128x128.
        self.embedding = nn.Sequential(
            nn.Flatten(),
            nn.Linear(feature_size, embedding_size),
            nn.BatchNorm1d(embedding_size),
            nn.ReLU(inplace=True),
        )
        self.classifier = nn.Linear(embedding_size, num_classes)

    def forward(self, x):
        x = self.features(x)
        x = self.adaptive_pool(x)
        embedding = self.embedding(x)
        logits = self.classifier(embedding)
        return logits

    def extract_features(self, x):
        x = self.features(x)
        x = self.adaptive_pool(x)
        embedding = self.embedding(x)
        return F.normalize(embedding, p=2, dim=1)

