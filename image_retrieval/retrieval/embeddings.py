from __future__ import annotations

from typing import Sequence

import numpy as np
import torch


def _unpack_batch(batch):
    if len(batch) == 3:
        return batch[0], batch[1], batch[2]
    if len(batch) == 2:
        images, labels = batch
        return images, labels, [None] * len(images)
    raise ValueError("Unexpected batch format.")


@torch.no_grad()
def extract_embeddings(
    model: torch.nn.Module,
    dataloader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Extract normalized embeddings, labels, and paths from a dataloader."""
    model.eval()
    all_embeddings: list[torch.Tensor] = []
    all_labels: list[torch.Tensor] = []
    all_paths: list[str] = []

    for batch in dataloader:
        images, labels, paths = _unpack_batch(batch)
        images = images.to(device, non_blocking=True)
        if hasattr(model, "extract_features"):
            embeddings = model.extract_features(images)
        else:
            logits = model(images)
            embeddings = torch.nn.functional.normalize(logits, p=2, dim=1)

        all_embeddings.append(embeddings.cpu())
        all_labels.append(labels.cpu())
        all_paths.extend([str(path) for path in paths])

    embedding_np = torch.cat(all_embeddings, dim=0).numpy().astype(np.float32)
    label_np = torch.cat(all_labels, dim=0).numpy().astype(np.int64)
    return embedding_np, label_np, all_paths


@torch.no_grad()
def embed_single_image(
    model: torch.nn.Module,
    image_tensor: torch.Tensor,
    device: torch.device,
) -> np.ndarray:
    """Embed a single [C,H,W] or [1,C,H,W] image tensor."""
    model.eval()
    if image_tensor.ndim == 3:
        image_tensor = image_tensor.unsqueeze(0)
    image_tensor = image_tensor.to(device)

    if hasattr(model, "extract_features"):
        embedding = model.extract_features(image_tensor)
    else:
        logits = model(image_tensor)
        embedding = torch.nn.functional.normalize(logits, p=2, dim=1)

    return embedding.cpu().numpy().astype(np.float32)

