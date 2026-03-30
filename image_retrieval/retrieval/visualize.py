from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

from image_retrieval.utils import ensure_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualize embeddings with PCA or t-SNE.")
    parser.add_argument("--artifacts-dir", type=str, default="artifacts/retrieval")
    parser.add_argument("--method", type=str, choices=["pca", "tsne"], default="pca")
    parser.add_argument("--max-samples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    artifacts_dir = Path(args.artifacts_dir)
    embeddings = np.load(artifacts_dir / "embeddings.npy")
    labels = np.load(artifacts_dir / "labels.npy")

    rng = np.random.default_rng(args.seed)
    indices = np.arange(len(embeddings))
    if args.max_samples is not None and args.max_samples < len(indices):
        indices = rng.choice(indices, size=args.max_samples, replace=False)

    sampled_embeddings = embeddings[indices]
    sampled_labels = labels[indices]

    if args.method == "pca":
        reducer = PCA(n_components=2, random_state=args.seed)
        projected = reducer.fit_transform(sampled_embeddings)
        subtitle = (
            f"Explained variance: {reducer.explained_variance_ratio_.sum():.3f}"
        )
    else:
        if len(sampled_embeddings) < 2:
            raise ValueError("Need at least 2 samples for t-SNE visualization.")
        max_valid_perplexity = max(1, len(sampled_embeddings) - 1)
        perplexity = min(30, max(5, max_valid_perplexity // 3))
        perplexity = min(perplexity, max_valid_perplexity)
        reducer = TSNE(
            n_components=2,
            perplexity=perplexity,
            init="pca",
            random_state=args.seed,
            max_iter=1000,
        )
        projected = reducer.fit_transform(sampled_embeddings)
        subtitle = f"Perplexity: {perplexity}"

    plt.figure(figsize=(12, 10))
    scatter = plt.scatter(
        projected[:, 0],
        projected[:, 1],
        c=sampled_labels,
        cmap="tab20",
        alpha=0.75,
        s=18,
    )
    plt.title(f"{args.method.upper()} Visualization of Image Embeddings")
    plt.xlabel("Component 1")
    plt.ylabel("Component 2")
    plt.grid(alpha=0.2)

    # Keep legend compact by showing only most frequent labels.
    top_labels = [label for label, _ in Counter(sampled_labels.tolist()).most_common(12)]
    handles = []
    labels_text = []
    for label in top_labels:
        color = scatter.cmap(scatter.norm(label))
        handles.append(plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=color, markersize=8))
        labels_text.append(f"class {label}")
    plt.legend(handles, labels_text, title="Most frequent classes", loc="best", fontsize=8)
    plt.figtext(0.02, 0.02, subtitle, fontsize=10)
    plt.tight_layout()

    output_dir = ensure_dir(artifacts_dir / "visualizations")
    output_path = output_dir / f"{args.method}_embedding_plot.png"
    plt.savefig(output_path, dpi=180)
    print(f"Saved visualization to {output_path}")


if __name__ == "__main__":
    main()
