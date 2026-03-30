from __future__ import annotations

import argparse

from image_retrieval.retrieval.pipeline import ImageRetrievalPipeline


def parse_args():
    parser = argparse.ArgumentParser(description="Search visually similar images.")
    parser.add_argument("--image", type=str, required=True, help="Path to query image.")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--checkpoint", type=str, default="artifacts/checkpoints/best_model.pth")
    parser.add_argument("--index", type=str, default="artifacts/retrieval/faiss.index")
    parser.add_argument("--metadata", type=str, default="artifacts/retrieval/metadata.json")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    pipeline = ImageRetrievalPipeline.from_artifacts(
        checkpoint_path=args.checkpoint,
        index_path=args.index,
        metadata_path=args.metadata,
    )
    results = pipeline.search_from_path(args.image, top_k=args.top_k)

    print(f"Query: {args.image}")
    print(f"Top {args.top_k} results")
    for rank, item in enumerate(results, start=1):
        print(
            f"{rank:02d}. label={item['label_name']} score={item['score']:.4f} "
            f"path={item['path']}"
        )


if __name__ == "__main__":
    main()

