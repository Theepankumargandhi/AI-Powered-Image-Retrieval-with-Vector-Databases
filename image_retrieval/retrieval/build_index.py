from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from image_retrieval.data import (
    Caltech101Dataset,
    build_transforms,
    discover_caltech101_samples,
    ensure_caltech101_dataset,
)
from image_retrieval.models import load_model_from_checkpoint
from image_retrieval.retrieval.embeddings import extract_embeddings
from image_retrieval.utils import ensure_dir, get_device, save_json
from image_retrieval.vector_db import FaissVectorIndex


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build FAISS index from trained model embeddings.")
    parser.add_argument("--checkpoint", type=str, default="artifacts/checkpoints/best_model.pth")
    parser.add_argument("--dataset-root", type=str, default="data/caltech101")
    parser.add_argument("--archive-path", type=str, default=None)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--max-per-class", type=int, default=None)
    parser.add_argument("--metric", type=str, default="cosine", choices=["cosine", "l2"])
    parser.add_argument("--output-dir", type=str, default="artifacts/retrieval")
    return parser.parse_args()


def _to_repo_relative(path: str, repo_root: Path) -> str:
    path_obj = Path(path).resolve()
    try:
        return str(path_obj.relative_to(repo_root.resolve()))
    except ValueError:
        return str(path_obj)


def main() -> None:
    args = parse_args()
    repo_root = Path.cwd()
    output_dir = ensure_dir(args.output_dir)
    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found at {checkpoint_path}")

    dataset_dir = ensure_caltech101_dataset(
        dataset_root=args.dataset_root,
        archive_path=args.archive_path,
    )
    print(f"Using dataset directory: {dataset_dir}")

    device = get_device()
    model, checkpoint = load_model_from_checkpoint(checkpoint_path, device=device)
    class_names = checkpoint["class_names"]
    image_size = int(checkpoint.get("image_size", 224))

    records, _ = discover_caltech101_samples(
        data_dir=dataset_dir,
        categories=class_names,
        max_per_class=args.max_per_class,
        seed=42,
    )
    infer_dataset = Caltech101Dataset(
        records=records,
        transform=build_transforms(image_size=image_size, train=False),
        return_paths=True,
    )

    from torch.utils.data import DataLoader

    infer_loader = DataLoader(
        infer_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    embeddings, labels, paths = extract_embeddings(model, infer_loader, device=device)
    ids = np.arange(len(paths), dtype=np.int64)
    print(f"Extracted embeddings shape: {embeddings.shape}")

    index = FaissVectorIndex(dim=embeddings.shape[1], metric=args.metric)
    index.add(vectors=embeddings, ids=ids)
    index_path = output_dir / "faiss.index"
    index.save(index_path)

    metadata_records = []
    for item_id, path, label in zip(ids.tolist(), paths, labels.tolist()):
        metadata_records.append(
            {
                "id": int(item_id),
                "path": _to_repo_relative(path, repo_root=repo_root),
                "label": int(label),
                "label_name": class_names[int(label)],
            }
        )

    metadata = {
        "checkpoint": str(checkpoint_path),
        "metric": args.metric,
        "embedding_dim": int(embeddings.shape[1]),
        "class_names": class_names,
        "num_items": len(metadata_records),
        "records": metadata_records,
    }
    metadata_path = output_dir / "metadata.json"
    save_json(metadata, metadata_path)

    np.save(output_dir / "embeddings.npy", embeddings)
    np.save(output_dir / "labels.npy", labels)
    np.save(output_dir / "ids.npy", ids)
    print(f"Saved index: {index_path}")
    print(f"Saved metadata: {metadata_path}")


if __name__ == "__main__":
    main()

