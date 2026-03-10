from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torchvision import datasets as tv_datasets

DEFAULT_CLASS_COUNTS = [5000, 2997, 1796, 1077, 645, 387, 232, 139, 83, 50]
DEFAULT_VERSION = "v1"


def _normalize_class_counts(class_counts: list[int] | tuple[int, ...]) -> list[int]:
    counts = [int(count) for count in class_counts]
    if not counts:
        raise ValueError("class_counts must not be empty.")
    if any(count <= 0 for count in counts):
        raise ValueError("class_counts must contain only positive integers.")
    return counts


def group_indices_by_class(
    targets: list[int] | torch.Tensor,
    *,
    num_classes: int,
) -> list[list[int]]:
    targets_tensor = torch.as_tensor(targets, dtype=torch.long)
    grouped: list[list[int]] = []
    for class_idx in range(int(num_classes)):
        class_indices = torch.nonzero(targets_tensor == int(class_idx), as_tuple=False).view(-1)
        grouped.append(class_indices.tolist())
    return grouped


def select_long_tailed_indices(
    targets: list[int] | torch.Tensor,
    *,
    class_counts: list[int] | tuple[int, ...] = DEFAULT_CLASS_COUNTS,
    seed: int = 0,
) -> tuple[list[int], list[int]]:
    counts = _normalize_class_counts(class_counts)
    grouped = group_indices_by_class(targets, num_classes=len(counts))
    generator = torch.Generator().manual_seed(int(seed))

    selected_indices: list[int] = []
    selected_labels: list[int] = []
    for class_idx, expected_count in enumerate(counts):
        class_indices = grouped[class_idx]
        available = len(class_indices)
        if expected_count > available:
            raise ValueError(
                f"Class {class_idx} has only {available} samples, requested {expected_count}."
            )
        perm = torch.randperm(available, generator=generator).tolist()
        chosen = [class_indices[i] for i in perm[:expected_count]]
        selected_indices.extend(chosen)
        selected_labels.extend([class_idx] * expected_count)

    return selected_indices, selected_labels


def build_manifest_from_targets(
    *,
    targets: list[int] | torch.Tensor,
    class_order: list[str],
    root: str,
    seed: int = 0,
    class_counts: list[int] | tuple[int, ...] = DEFAULT_CLASS_COUNTS,
    version: str = DEFAULT_VERSION,
) -> dict:
    counts = _normalize_class_counts(class_counts)
    if len(class_order) != len(counts):
        raise ValueError("class_order length must match class_counts length.")

    selected_indices, selected_labels = select_long_tailed_indices(
        targets,
        class_counts=counts,
        seed=seed,
    )
    source_targets = torch.as_tensor(targets, dtype=torch.long)

    return {
        "version": str(version),
        "seed": int(seed),
        "source_dataset": {
            "name": "cifar10",
            "split": "train",
            "root": str(root),
            "num_samples": int(source_targets.numel()),
        },
        "class_order": list(class_order),
        "class_counts": counts,
        "selected_indices": selected_indices,
        "selected_labels": selected_labels,
    }


def build_manifest(
    *,
    root: str = "data/torchvision",
    output_path: str = "data/cifar10_lt/manifest_v1.json",
    seed: int = 0,
    download: bool = False,
    class_counts: list[int] | tuple[int, ...] = DEFAULT_CLASS_COUNTS,
    version: str = DEFAULT_VERSION,
) -> dict:
    dataset = tv_datasets.CIFAR10(
        root=root,
        train=True,
        transform=None,
        download=download,
    )
    manifest = build_manifest_from_targets(
        targets=dataset.targets,
        class_order=list(dataset.classes),
        root=root,
        seed=seed,
        class_counts=class_counts,
        version=version,
    )
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=True)
        f.write("\n")
    return manifest


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a deterministic CIFAR10_LT manifest.")
    parser.add_argument("--root", default="data/torchvision", help="Torchvision dataset root.")
    parser.add_argument(
        "--output",
        default="data/cifar10_lt/manifest_v1.json",
        help="Output manifest path.",
    )
    parser.add_argument("--seed", type=int, default=0, help="Random seed for per-class shuffles.")
    parser.add_argument(
        "--download",
        action="store_true",
        help="Allow torchvision to download CIFAR-10 if it is missing.",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    manifest = build_manifest(
        root=args.root,
        output_path=args.output,
        seed=args.seed,
        download=args.download,
    )
    print(
        f"Wrote {args.output} with {len(manifest['selected_indices'])} selected training samples."
    )


if __name__ == "__main__":
    main()
