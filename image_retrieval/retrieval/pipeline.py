from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import Any

from PIL import Image
import torch
from torchvision import transforms

from image_retrieval.data import build_transforms
from image_retrieval.models import load_model_from_checkpoint
from image_retrieval.retrieval.embeddings import embed_single_image
from image_retrieval.utils import get_device, load_json
from image_retrieval.vector_db import FaissVectorIndex


class ImageRetrievalPipeline:
    """End-to-end query pipeline: preprocess -> embed -> vector search."""

    def __init__(
        self,
        model,
        index: FaissVectorIndex,
        metadata: dict[str, Any],
        preprocess: transforms.Compose,
        device,
    ) -> None:
        self.model = model
        self.index = index
        self.metadata = metadata
        self.preprocess = preprocess
        self.device = device
        self.records_by_id = {int(record["id"]): record for record in metadata["records"]}

    @classmethod
    def from_artifacts(
        cls,
        checkpoint_path: str | Path = "artifacts/checkpoints/best_model.pth",
        index_path: str | Path = "artifacts/retrieval/faiss.index",
        metadata_path: str | Path = "artifacts/retrieval/metadata.json",
    ) -> "ImageRetrievalPipeline":
        device = get_device()
        model, checkpoint = load_model_from_checkpoint(checkpoint_path, device=device)
        metadata = load_json(metadata_path)
        metric = metadata.get("metric", "cosine")
        index = FaissVectorIndex.load(index_path, metric=metric)
        image_size = int(checkpoint.get("image_size", 224))
        preprocess = build_transforms(image_size=image_size, train=False)
        return cls(model=model, index=index, metadata=metadata, preprocess=preprocess, device=device)

    def embed_image(self, image: Image.Image):
        image = image.convert("RGB")
        image_tensor = self.preprocess(image)
        return embed_single_image(self.model, image_tensor, device=self.device)

    @torch.no_grad()
    def predict_class(self, image: Image.Image) -> dict[str, Any]:
        image_tensor = self.preprocess(image.convert("RGB")).unsqueeze(0).to(self.device)
        logits = self.model(image_tensor)
        probabilities = torch.softmax(logits, dim=1)
        confidence, pred_label = torch.max(probabilities, dim=1)
        class_names = self.metadata.get("class_names", [])
        pred_label_int = int(pred_label.item())
        label_name = (
            class_names[pred_label_int]
            if pred_label_int < len(class_names)
            else str(pred_label_int)
        )
        return {
            "label": pred_label_int,
            "label_name": label_name,
            "confidence": float(confidence.item()),
        }

    def search(self, image: Image.Image, top_k: int = 5) -> list[dict[str, Any]]:
        query_embedding = self.embed_image(image)
        prediction = self.predict_class(image)

        max_items = int(self.metadata.get("num_items", top_k))
        candidate_k = min(max(top_k * 20, top_k), max_items)
        scores, ids = self.index.search(query_embedding, k=candidate_k)

        all_results: list[dict[str, Any]] = []
        for score, item_id in zip(scores[0], ids[0]):
            if int(item_id) < 0:
                continue
            record = self.records_by_id.get(int(item_id))
            if record is None:
                continue
            result = dict(record)
            result["score"] = float(score)
            all_results.append(result)

        matching = [
            result for result in all_results if int(result["label"]) == int(prediction["label"])
        ]
        if len(matching) >= top_k:
            results = matching[:top_k]
        else:
            non_matching = [
                result
                for result in all_results
                if int(result["label"]) != int(prediction["label"])
            ]
            results = (matching + non_matching)[:top_k]
        return results

    def search_from_bytes(self, image_bytes: bytes, top_k: int = 5) -> list[dict[str, Any]]:
        image = Image.open(BytesIO(image_bytes)).convert("RGB")
        return self.search(image=image, top_k=top_k)

    def search_from_path(self, image_path: str | Path, top_k: int = 5) -> list[dict[str, Any]]:
        image = Image.open(image_path).convert("RGB")
        return self.search(image=image, top_k=top_k)
