from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp")


@dataclass(frozen=True)
class ImageRecord:
    path: str
    label: int


class Caltech101Dataset(Dataset):
    """Simple image dataset wrapper around discovered Caltech101 records."""

    def __init__(
        self,
        records: list[ImageRecord],
        transform: transforms.Compose | None = None,
        return_paths: bool = False,
    ) -> None:
        self.records = records
        self.transform = transform
        self.return_paths = return_paths

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int):
        record = self.records[index]
        image_path = Path(record.path)
        try:
            image = Image.open(image_path).convert("RGB")
        except Exception:
            # Keep training resilient to individual corrupt files.
            image = Image.new("RGB", (224, 224), color="gray")

        if self.transform is not None:
            image = self.transform(image)

        if self.return_paths:
            return image, record.label, record.path
        return image, record.label

    @property
    def labels(self) -> list[int]:
        return [record.label for record in self.records]


def discover_caltech101_samples(
    data_dir: str | Path,
    categories: Sequence[str] | None = None,
    max_per_class: int | None = None,
    seed: int = 42,
) -> tuple[list[ImageRecord], list[str]]:
    """Discover image files and build (path, label) records."""
    root = Path(data_dir)
    if not root.exists():
        raise FileNotFoundError(f"Dataset directory not found: {root}")

    available_categories = sorted(
        [
            directory.name
            for directory in root.iterdir()
            if directory.is_dir() and directory.name != "BACKGROUND_Google"
        ]
    )
    selected_categories = list(categories) if categories is not None else available_categories
    rng = random.Random(seed)
    records: list[ImageRecord] = []

    for label, category in enumerate(selected_categories):
        category_dir = root / category
        if not category_dir.exists():
            continue
        files = sorted(
            [
                file_path
                for file_path in category_dir.iterdir()
                if file_path.is_file() and file_path.suffix.lower() in IMAGE_EXTENSIONS
            ]
        )
        if max_per_class is not None and len(files) > max_per_class:
            files = sorted(rng.sample(files, k=max_per_class))

        for file_path in files:
            records.append(ImageRecord(path=str(file_path), label=label))

    if not records:
        raise RuntimeError(f"No image files were discovered under {root}")
    return records, selected_categories


def build_transforms(image_size: int = 224, train: bool = True) -> transforms.Compose:
    """Build transforms aligned with the transfer-learning notebook."""
    if train:
        return transforms.Compose(
            [
                transforms.Resize((256, 256)),
                transforms.RandomResizedCrop(image_size, scale=(0.9, 1.0)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ]
        )
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def create_dataloaders(
    data_dir: str | Path,
    batch_size: int = 32,
    image_size: int = 224,
    val_split: float = 0.2,
    num_workers: int = 0,
    max_per_class: int | None = None,
    seed: int = 42,
) -> tuple[DataLoader, DataLoader, dict]:
    """
    Create train/val data loaders with stratified split.

    Returns metadata containing class names and split records.
    """
    if not (0.0 < val_split < 1.0):
        raise ValueError("val_split must be between 0 and 1.")

    records, class_names = discover_caltech101_samples(
        data_dir=data_dir,
        categories=None,
        max_per_class=max_per_class,
        seed=seed,
    )
    labels = np.array([record.label for record in records])
    class_counts = np.bincount(labels)
    if np.any(class_counts < 2):
        raise ValueError(
            "Each class needs at least 2 images for stratified train/val split. "
            "Increase max_per_class or use more data."
        )
    indices = np.arange(len(records))

    train_idx, val_idx = train_test_split(
        indices,
        test_size=val_split,
        random_state=seed,
        stratify=labels,
    )

    train_records = [records[i] for i in train_idx]
    val_records = [records[i] for i in val_idx]

    train_dataset = Caltech101Dataset(
        records=train_records,
        transform=build_transforms(image_size=image_size, train=True),
        return_paths=False,
    )
    val_dataset = Caltech101Dataset(
        records=val_records,
        transform=build_transforms(image_size=image_size, train=False),
        return_paths=False,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    metadata = {
        "class_names": class_names,
        "num_classes": len(class_names),
        "train_records": [record.__dict__ for record in train_records],
        "val_records": [record.__dict__ for record in val_records],
    }
    return train_loader, val_loader, metadata


def create_inference_dataloader(
    records: list[ImageRecord],
    batch_size: int = 64,
    image_size: int = 224,
    num_workers: int = 0,
) -> DataLoader:
    """Create deterministic dataloader for embedding extraction."""
    dataset = Caltech101Dataset(
        records=records,
        transform=build_transforms(image_size=image_size, train=False),
        return_paths=True,
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
