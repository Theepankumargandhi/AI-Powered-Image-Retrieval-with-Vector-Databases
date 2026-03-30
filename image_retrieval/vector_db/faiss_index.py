from __future__ import annotations

from pathlib import Path

import faiss
import numpy as np


class FaissVectorIndex:
    """Simple FAISS wrapper for add/search/save/load."""

    def __init__(self, dim: int, metric: str = "cosine") -> None:
        self.dim = dim
        self.metric = metric.lower()
        if self.metric == "cosine":
            base = faiss.IndexFlatIP(dim)
        elif self.metric == "l2":
            base = faiss.IndexFlatL2(dim)
        else:
            raise ValueError("metric must be either 'cosine' or 'l2'")
        self.index = faiss.IndexIDMap2(base)

    def add(self, vectors: np.ndarray, ids: np.ndarray) -> None:
        vectors = np.asarray(vectors, dtype=np.float32)
        ids = np.asarray(ids, dtype=np.int64)
        if vectors.ndim != 2 or vectors.shape[1] != self.dim:
            raise ValueError(f"Expected vectors with shape [N, {self.dim}]")
        if len(vectors) != len(ids):
            raise ValueError("vectors and ids length mismatch")
        if self.metric == "cosine":
            vectors = vectors.copy()
            faiss.normalize_L2(vectors)
        self.index.add_with_ids(vectors, ids)

    def search(self, query: np.ndarray, k: int = 5) -> tuple[np.ndarray, np.ndarray]:
        query = np.asarray(query, dtype=np.float32)
        if query.ndim == 1:
            query = query[None, :]
        if query.shape[1] != self.dim:
            raise ValueError(f"Expected query dimension {self.dim}, got {query.shape[1]}")
        if self.metric == "cosine":
            query = query.copy()
            faiss.normalize_L2(query)
        scores, ids = self.index.search(query, k)
        return scores, ids

    def save(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(target))

    @classmethod
    def load(cls, path: str | Path, metric: str = "cosine") -> "FaissVectorIndex":
        source = Path(path)
        loaded_index = faiss.read_index(str(source))
        instance = cls.__new__(cls)
        instance.index = loaded_index
        instance.dim = loaded_index.d
        instance.metric = metric.lower()
        return instance

