from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

import torch
from torch import nn, optim
from torch.utils.tensorboard import SummaryWriter

from image_retrieval.data import create_dataloaders, ensure_caltech101_dataset
from image_retrieval.models import build_model
from image_retrieval.training.trainer import train_model
from image_retrieval.utils import ensure_dir, get_device, save_json, set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train image retrieval feature model.")
    parser.add_argument("--dataset-root", type=str, default="data/caltech101")
    parser.add_argument("--archive-path", type=str, default=None)
    parser.add_argument("--model-name", type=str, default="resnet18")
    parser.add_argument("--embedding-dim", type=int, default=128)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--val-split", type=float, default=0.2)
    parser.add_argument("--max-per-class", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--artifacts-dir", type=str, default="artifacts")
    parser.add_argument(
        "--disable-pretrained",
        action="store_true",
        help="Disable transfer-learning weights for ResNet models.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = get_device()
    print(f"Using device: {device}")

    dataset_dir = ensure_caltech101_dataset(
        dataset_root=args.dataset_root,
        archive_path=args.archive_path,
    )
    print(f"Using dataset directory: {dataset_dir}")

    train_loader, val_loader, data_meta = create_dataloaders(
        data_dir=dataset_dir,
        batch_size=args.batch_size,
        image_size=args.image_size,
        val_split=args.val_split,
        num_workers=args.num_workers,
        max_per_class=args.max_per_class,
        seed=args.seed,
    )
    class_names = data_meta["class_names"]
    print(
        f"Prepared dataloaders: train={len(data_meta['train_records'])} "
        f"val={len(data_meta['val_records'])} classes={len(class_names)}"
    )

    model = build_model(
        model_name=args.model_name,
        num_classes=len(class_names),
        embedding_dim=args.embedding_dim,
        pretrained=not args.disable_pretrained,
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=3,
    )

    artifacts_dir = ensure_dir(args.artifacts_dir)
    log_dir = artifacts_dir / "logs" / datetime.now().strftime("%Y%m%d-%H%M%S")
    ensure_dir(log_dir)
    writer = SummaryWriter(log_dir=str(log_dir))

    history, best_checkpoint, final_checkpoint = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        num_epochs=args.epochs,
        model_name=args.model_name,
        embedding_dim=args.embedding_dim,
        class_names=class_names,
        image_size=args.image_size,
        checkpoint_dir=artifacts_dir / "checkpoints",
        writer=writer,
    )
    writer.close()

    training_summary = {
        "config": vars(args),
        "dataset_dir": str(dataset_dir),
        "best_checkpoint": str(best_checkpoint),
        "final_checkpoint": str(final_checkpoint),
        "history": history,
    }
    save_json(training_summary, artifacts_dir / "training_summary.json")
    print(f"Training complete. Best checkpoint: {best_checkpoint}")


if __name__ == "__main__":
    main()
