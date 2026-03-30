from __future__ import annotations

import argparse
import tarfile
from pathlib import Path


def _safe_extract_tar(tar: tarfile.TarFile, destination: Path) -> None:
    destination = destination.resolve()
    for member in tar.getmembers():
        member_path = (destination / member.name).resolve()
        if destination not in member_path.parents and member_path != destination:
            raise RuntimeError(f"Unsafe path in archive: {member.name}")
    tar.extractall(destination)


def _resolve_archive(archive_path: str | Path | None) -> Path | None:
    candidates = []
    if archive_path is not None:
        candidates.append(Path(archive_path))
    candidates.extend(
        [
            Path("101_ObjectCategories.tar.gz"),
        ]
    )
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def ensure_caltech101_dataset(
    dataset_root: str | Path = "data/caltech101",
    archive_path: str | Path | None = None,
) -> Path:
    """
    Ensure Caltech101 exists locally.

    Returns:
        Path to `.../101_ObjectCategories`.
    """
    dataset_root_path = Path(dataset_root)
    dataset_root_path.mkdir(parents=True, exist_ok=True)
    dataset_dir = dataset_root_path / "101_ObjectCategories"
    if dataset_dir.exists():
        return dataset_dir

    archive = _resolve_archive(archive_path)
    if archive is None:
        raise FileNotFoundError(
            "Caltech101 archive not found. Expected one of: "
            "provided --archive-path, ./101_ObjectCategories.tar.gz, "
            ""
        )

    with tarfile.open(archive, "r:gz") as tar:
        _safe_extract_tar(tar, dataset_root_path)

    if dataset_dir.exists():
        return dataset_dir

    nested_match = next(dataset_root_path.glob("**/101_ObjectCategories"), None)
    if nested_match is not None and nested_match.exists():
        return nested_match

    raise FileNotFoundError(
        "Archive extraction completed but 101_ObjectCategories was not found."
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract the Caltech101 dataset archive if needed.")
    parser.add_argument("--dataset-root", type=str, default="data/caltech101")
    parser.add_argument("--archive-path", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset_dir = ensure_caltech101_dataset(
        dataset_root=args.dataset_root,
        archive_path=args.archive_path,
    )
    print(f"Caltech101 ready at: {dataset_dir}")


if __name__ == "__main__":
    main()

