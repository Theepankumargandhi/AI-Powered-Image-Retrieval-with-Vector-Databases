from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from image_retrieval.utils import load_json, save_json
from image_retrieval.vector_db import FaissVectorIndex


def precision_at_k(retrieved_labels: list[int], query_label: int, k: int) -> float:
    if k == 0:
        return 0.0
    relevant = sum(1 for label in retrieved_labels[:k] if label == query_label)
    return relevant / k


def recall_at_k(
    retrieved_labels: list[int],
    query_label: int,
    total_relevant: int,
    k: int,
) -> float:
    if total_relevant <= 0:
        return 0.0
    relevant = sum(1 for label in retrieved_labels[:k] if label == query_label)
    return relevant / total_relevant


def top_k_accuracy(retrieved_labels: list[int], query_label: int, k: int) -> float:
    return 1.0 if query_label in retrieved_labels[:k] else 0.0


def f1_at_k(precision: float, recall: float) -> float:
    if precision + recall == 0.0:
        return 0.0
    return 2.0 * precision * recall / (precision + recall)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate retrieval performance.")
    parser.add_argument("--artifacts-dir", type=str, default="artifacts/retrieval")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--max-queries", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    artifacts_dir = Path(args.artifacts_dir)
    metadata_path = artifacts_dir / "metadata.json"
    metric = "cosine"
    if metadata_path.exists():
        metric = str(load_json(metadata_path).get("metric", "cosine"))

    index = FaissVectorIndex.load(artifacts_dir / "faiss.index", metric=metric)
    embeddings = np.load(artifacts_dir / "embeddings.npy")
    labels = np.load(artifacts_dir / "labels.npy")
    ids = np.load(artifacts_dir / "ids.npy")

    id_to_label = {int(i): int(label) for i, label in zip(ids.tolist(), labels.tolist())}
    label_counts = Counter(labels.tolist())
    query_indices = np.arange(len(ids))

    if args.max_queries is not None and args.max_queries < len(query_indices):
        rng = np.random.default_rng(args.seed)
        query_indices = rng.choice(query_indices, size=args.max_queries, replace=False)

    p_scores = []
    r_scores = []
    f1_scores = []
    topk_scores = []

    for query_idx in query_indices:
        query_id = int(ids[query_idx])
        query_label = int(labels[query_idx])
        query_embedding = embeddings[query_idx : query_idx + 1]

        distances, retrieved_ids = index.search(query_embedding, k=args.k + 1)
        retrieved = [int(item_id) for item_id in retrieved_ids[0] if int(item_id) >= 0]
        retrieved = [item_id for item_id in retrieved if item_id != query_id][: args.k]
        retrieved_labels = [id_to_label[item_id] for item_id in retrieved if item_id in id_to_label]

        total_relevant = max(label_counts[query_label] - 1, 0)
        precision = precision_at_k(retrieved_labels, query_label, args.k)
        recall = recall_at_k(retrieved_labels, query_label, total_relevant, args.k)
        p_scores.append(precision)
        r_scores.append(recall)
        f1_scores.append(f1_at_k(precision, recall))
        topk_scores.append(top_k_accuracy(retrieved_labels, query_label, args.k))

    metrics = {
        "num_queries": int(len(query_indices)),
        "k": int(args.k),
        "precision_at_k": float(np.mean(p_scores) if p_scores else 0.0),
        "recall_at_k": float(np.mean(r_scores) if r_scores else 0.0),
        "f1_at_k": float(np.mean(f1_scores) if f1_scores else 0.0),
        "top_k_accuracy": float(np.mean(topk_scores) if topk_scores else 0.0),
    }
    save_json(metrics, artifacts_dir / "evaluation.json")

    print("Retrieval evaluation")
    print(f"  Queries: {metrics['num_queries']}")
    print(f"  Precision@{args.k}: {metrics['precision_at_k']:.4f}")
    print(f"  Recall@{args.k}: {metrics['recall_at_k']:.4f}")
    print(f"  F1@{args.k}: {metrics['f1_at_k']:.4f}")
    print(f"  Top-{args.k} Accuracy: {metrics['top_k_accuracy']:.4f}")


if __name__ == "__main__":
    main()
