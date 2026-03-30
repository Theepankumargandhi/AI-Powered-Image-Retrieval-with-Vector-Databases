from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from image_retrieval.utils import ensure_dir


def _unpack_batch(batch):
    if len(batch) == 2:
        images, labels = batch
    else:
        images, labels = batch[0], batch[1]
    return images, labels


def train_one_epoch(
    model: torch.nn.Module,
    dataloader,
    criterion,
    optimizer,
    device: torch.device,
    epoch: int,
    writer: SummaryWriter | None = None,
) -> tuple[float, float]:
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    progress = tqdm(dataloader, desc=f"Epoch {epoch + 1} [Train]")

    for step, batch in enumerate(progress):
        images, labels = _unpack_batch(batch)
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        preds = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)
        batch_acc = 100.0 * correct / max(total, 1)
        progress.set_postfix(loss=f"{running_loss / (step + 1):.4f}", acc=f"{batch_acc:.2f}%")

        if writer is not None and step % 10 == 0:
            global_step = epoch * len(dataloader) + step
            writer.add_scalar("batch/train_loss", loss.item(), global_step)
            writer.add_scalar("batch/train_acc", batch_acc, global_step)

    epoch_loss = running_loss / max(len(dataloader), 1)
    epoch_acc = 100.0 * correct / max(total, 1)
    if writer is not None:
        writer.add_scalar("epoch/train_loss", epoch_loss, epoch)
        writer.add_scalar("epoch/train_acc", epoch_acc, epoch)
    return epoch_loss, epoch_acc


@torch.no_grad()
def validate_one_epoch(
    model: torch.nn.Module,
    dataloader,
    criterion,
    device: torch.device,
    epoch: int,
    writer: SummaryWriter | None = None,
) -> tuple[float, float]:
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    progress = tqdm(dataloader, desc=f"Epoch {epoch + 1} [Val]")

    for step, batch in enumerate(progress):
        images, labels = _unpack_batch(batch)
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        logits = model(images)
        loss = criterion(logits, labels)
        running_loss += loss.item()

        preds = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)
        batch_acc = 100.0 * correct / max(total, 1)
        progress.set_postfix(loss=f"{running_loss / (step + 1):.4f}", acc=f"{batch_acc:.2f}%")

    epoch_loss = running_loss / max(len(dataloader), 1)
    epoch_acc = 100.0 * correct / max(total, 1)
    if writer is not None:
        writer.add_scalar("epoch/val_loss", epoch_loss, epoch)
        writer.add_scalar("epoch/val_acc", epoch_acc, epoch)
    return epoch_loss, epoch_acc


def _build_checkpoint(
    model: torch.nn.Module,
    optimizer,
    epoch: int,
    model_name: str,
    embedding_dim: int,
    num_classes: int,
    class_names: list[str],
    image_size: int,
    metrics: dict[str, float],
) -> dict[str, Any]:
    return {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "model_name": model_name,
        "embedding_dim": embedding_dim,
        "num_classes": num_classes,
        "class_names": class_names,
        "image_size": image_size,
        "train_loss": metrics["train_loss"],
        "train_acc": metrics["train_acc"],
        "val_loss": metrics["val_loss"],
        "val_acc": metrics["val_acc"],
    }


def train_model(
    model: torch.nn.Module,
    train_loader,
    val_loader,
    criterion,
    optimizer,
    scheduler,
    device: torch.device,
    num_epochs: int,
    model_name: str,
    embedding_dim: int,
    class_names: list[str],
    image_size: int,
    checkpoint_dir: str | Path = "artifacts/checkpoints",
    writer: SummaryWriter | None = None,
) -> tuple[dict[str, list[float]], Path, Path]:
    """
    Train model and save best/final checkpoints.

    Returns:
        history, best_checkpoint_path, final_checkpoint_path
    """
    checkpoint_root = ensure_dir(checkpoint_dir)
    best_path = checkpoint_root / "best_model.pth"
    final_path = checkpoint_root / "final_model.pth"
    best_val_acc = float("-inf")

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    for epoch in range(num_epochs):
        train_loss, train_acc = train_one_epoch(
            model=model,
            dataloader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            epoch=epoch,
            writer=writer,
        )
        val_loss, val_acc = validate_one_epoch(
            model=model,
            dataloader=val_loader,
            criterion=criterion,
            device=device,
            epoch=epoch,
            writer=writer,
        )

        if scheduler is not None:
            scheduler.step(val_loss)

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        print(
            f"Epoch {epoch + 1}/{num_epochs} | "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.2f}% "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.2f}%"
        )

        metrics = {
            "train_loss": train_loss,
            "train_acc": train_acc,
            "val_loss": val_loss,
            "val_acc": val_acc,
        }
        checkpoint = _build_checkpoint(
            model=model,
            optimizer=optimizer,
            epoch=epoch,
            model_name=model_name,
            embedding_dim=embedding_dim,
            num_classes=len(class_names),
            class_names=class_names,
            image_size=image_size,
            metrics=metrics,
        )

        torch.save(checkpoint, final_path)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(checkpoint, best_path)
            print(f"Saved new best model checkpoint to {best_path} (val_acc={val_acc:.2f}%)")

    if writer is not None:
        dummy_input = torch.randn(1, 3, image_size, image_size).to(device)
        writer.add_graph(model, dummy_input)

    return history, best_path, final_path

