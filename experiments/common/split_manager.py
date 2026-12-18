"""Balanced EuroSAT subset selection and stratified train/val/test splits."""

from __future__ import annotations

import csv
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Sequence, Tuple


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}


def _list_class_images(class_dir: Path) -> List[str]:
    files = [
        p.name
        for p in class_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    ]
    return sorted(files)


def discover_classes(dataset_root: Path) -> List[str]:
    classes = sorted(
        [
            d.name
            for d in dataset_root.iterdir()
            if d.is_dir() and not d.name.startswith(".")
        ]
    )
    if not classes:
        raise FileNotFoundError(f"No class folders found under: {dataset_root}")
    return classes


def create_balanced_stratified_split(
    dataset_root: str | Path,
    images_per_class: int = 1000,
    train_per_class: int = 800,
    val_per_class: int = 100,
    test_per_class: int = 100,
    seed: int = 42,
) -> List[Dict[str, str | int]]:
    """
    Select exactly `images_per_class` images per class and assign
    train/val/test with exact per-class counts.

    Relative paths are stored as: ClassName/filename.jpg
    so Experiment B can reuse the same split on enhanced images.
    """
    root = Path(dataset_root)
    if not root.exists():
        raise FileNotFoundError(f"Dataset root not found: {root}")

    if train_per_class + val_per_class + test_per_class != images_per_class:
        raise ValueError(
            "train_per_class + val_per_class + test_per_class must equal images_per_class"
        )

    classes = discover_classes(root)
    rng = random.Random(seed)
    rows: List[Dict[str, str | int]] = []

    for class_idx, class_name in enumerate(classes):
        class_dir = root / class_name
        files = _list_class_images(class_dir)
        if len(files) < images_per_class:
            raise ValueError(
                f"Class '{class_name}' has only {len(files)} images; "
                f"need at least {images_per_class}."
            )

        selected = rng.sample(files, images_per_class)
        # Deterministic within-class shuffle after sampling.
        rng.shuffle(selected)

        assignments = (
            [("train", selected[:train_per_class])]
            + [("validation", selected[train_per_class : train_per_class + val_per_class])]
            + [("test", selected[train_per_class + val_per_class :])]
        )

        for split_name, split_files in assignments:
            for filename in split_files:
                relative_path = f"{class_name}/{filename}"
                rows.append(
                    {
                        "relative_path": relative_path,
                        "class_name": class_name,
                        "class_idx": class_idx,
                        "split": split_name,
                    }
                )

    return rows


def save_split_csv(rows: Sequence[Dict[str, str | int]], csv_path: str | Path) -> Path:
    path = Path(csv_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["relative_path", "class_name", "class_idx", "split"]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    return path


def load_split_csv(csv_path: str | Path) -> List[Dict[str, str | int]]:
    path = Path(csv_path)
    rows: List[Dict[str, str | int]] = []
    with path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(
                {
                    "relative_path": row["relative_path"],
                    "class_name": row["class_name"],
                    "class_idx": int(row["class_idx"]),
                    "split": row["split"],
                }
            )
    return rows


def verify_split(
    rows: Sequence[Dict[str, str | int]],
    expected_total: int = 10000,
    expected_per_class: int = 1000,
    expected_train: int = 8000,
    expected_val: int = 1000,
    expected_test: int = 1000,
    train_per_class: int = 800,
    val_per_class: int = 100,
    test_per_class: int = 100,
) -> Tuple[bool, List[str]]:
    """Return (ok, list_of_messages). Messages include pass/fail details."""
    messages: List[str] = []
    ok = True

    total = len(rows)
    if total == expected_total:
        messages.append(f"[PASS] Total selected images = {total}")
    else:
        ok = False
        messages.append(f"[FAIL] Total selected images = {total} (expected {expected_total})")

    class_counts = Counter(r["class_name"] for r in rows)
    for class_name, count in sorted(class_counts.items()):
        if count == expected_per_class:
            messages.append(f"[PASS] Class '{class_name}' total = {count}")
        else:
            ok = False
            messages.append(
                f"[FAIL] Class '{class_name}' total = {count} (expected {expected_per_class})"
            )

    split_counts = Counter(r["split"] for r in rows)
    expected_splits = {
        "train": expected_train,
        "validation": expected_val,
        "test": expected_test,
    }
    for split_name, expected in expected_splits.items():
        actual = split_counts.get(split_name, 0)
        if actual == expected:
            messages.append(f"[PASS] Split '{split_name}' = {actual}")
        else:
            ok = False
            messages.append(
                f"[FAIL] Split '{split_name}' = {actual} (expected {expected})"
            )

    per_class_split: Dict[str, Dict[str, int]] = defaultdict(lambda: Counter())
    for row in rows:
        per_class_split[row["class_name"]][row["split"]] += 1

    for class_name in sorted(per_class_split.keys()):
        c = per_class_split[class_name]
        checks = {
            "train": train_per_class,
            "validation": val_per_class,
            "test": test_per_class,
        }
        for split_name, expected in checks.items():
            actual = c.get(split_name, 0)
            if actual != expected:
                ok = False
                messages.append(
                    f"[FAIL] Class '{class_name}' {split_name} = {actual} "
                    f"(expected {expected})"
                )

    paths_by_split = defaultdict(set)
    for row in rows:
        paths_by_split[row["split"]].add(row["relative_path"])

    train_paths = paths_by_split["train"]
    val_paths = paths_by_split["validation"]
    test_paths = paths_by_split["test"]

    overlaps = {
        "train AND validation": train_paths & val_paths,
        "train AND test": train_paths & test_paths,
        "validation AND test": val_paths & test_paths,
    }
    for label, overlap in overlaps.items():
        if not overlap:
            messages.append(f"[PASS] No overlap for {label}")
        else:
            ok = False
            messages.append(f"[FAIL] Overlap detected for {label}: {len(overlap)} paths")

    all_paths = [r["relative_path"] for r in rows]
    if len(all_paths) == len(set(all_paths)):
        messages.append("[PASS] All relative_path values are unique")
    else:
        ok = False
        messages.append("[FAIL] Duplicate relative_path values found in split")

    return ok, messages


def print_verification(messages: Sequence[str], ok: bool) -> None:
    print("=" * 60)
    print("SPLIT VERIFICATION")
    print("=" * 60)
    for msg in messages:
        print(msg)
    print("=" * 60)
    print("OVERALL:", "PASSED" if ok else "FAILED")
    print("=" * 60)
