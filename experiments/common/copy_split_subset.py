"""
Copy the exact 10,000 images listed in an existing split.csv into a new folder.

Does NOT generate a new split. Does NOT modify the original EuroSAT dataset.
Does NOT start training.

Usage (from project root):

  python -m experiments.common.copy_split_subset \\
      --split_csv experiments/vit_original/outputs/split.csv \\
      --source_root dataset/EuroSat/EuroSAT \\
      --dest_root dataset/EuroSAT_10000
"""

from __future__ import annotations

import argparse
import csv
import shutil
import sys
from collections import Counter
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Copy split.csv images into a compact EuroSAT_10000 folder."
    )
    parser.add_argument(
        "--split_csv",
        type=str,
        default=str(
            _PROJECT_ROOT / "experiments" / "vit_original" / "outputs" / "split.csv"
        ),
        help="Existing split.csv (must not be regenerated).",
    )
    parser.add_argument(
        "--source_root",
        type=str,
        default=str(_PROJECT_ROOT / "dataset" / "EuroSat" / "EuroSAT"),
        help="Original EuroSAT RGB root (read-only).",
    )
    parser.add_argument(
        "--dest_root",
        type=str,
        default=str(_PROJECT_ROOT / "dataset" / "EuroSAT_10000"),
        help="Destination folder for the 10,000-image subset.",
    )
    return parser.parse_args()


def load_relative_paths(split_csv: Path) -> list[str]:
    if not split_csv.exists():
        raise FileNotFoundError(f"split.csv not found: {split_csv}")

    paths: list[str] = []
    with split_csv.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or "relative_path" not in reader.fieldnames:
            raise ValueError(
                f"split.csv must contain a 'relative_path' column. Found: {reader.fieldnames}"
            )
        for row in reader:
            rel = row["relative_path"].strip().replace("\\", "/")
            if not rel:
                raise ValueError("Encountered empty relative_path in split.csv")
            paths.append(rel)
    return paths


def copy_images(
    relative_paths: list[str],
    source_root: Path,
    dest_root: Path,
) -> tuple[int, list[str]]:
    """
    Copy images preserving ClassName/filename.
    Returns (copied_count, missing_list).
    Stops with error if any are missing (caller raises).
    """
    missing: list[str] = []
    copied = 0

    # Pre-check all sources before copying anything.
    for rel in relative_paths:
        src = source_root / rel
        if not src.is_file():
            missing.append(rel)

    if missing:
        return 0, missing

    dest_root.mkdir(parents=True, exist_ok=True)

    for rel in relative_paths:
        src = source_root / rel
        dst = dest_root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        copied += 1

    return copied, []


def verify_destination(
    dest_root: Path,
    relative_paths: list[str],
    expected_total: int = 10000,
    expected_per_class: int = 1000,
) -> tuple[bool, list[str]]:
    messages: list[str] = []
    ok = True

    # Count files that exist for each listed relative path.
    present = 0
    missing_dest: list[str] = []
    class_counts: Counter[str] = Counter()

    for rel in relative_paths:
        path = dest_root / rel
        class_name = rel.split("/")[0]
        if path.is_file():
            present += 1
            class_counts[class_name] += 1
        else:
            missing_dest.append(rel)

    if present == expected_total:
        messages.append(f"[PASS] Total copied images = {present}")
    else:
        ok = False
        messages.append(
            f"[FAIL] Total copied images = {present} (expected {expected_total})"
        )

    if missing_dest:
        ok = False
        messages.append(f"[FAIL] Missing at destination: {len(missing_dest)} files")
        for rel in missing_dest[:20]:
            messages.append(f"       - {rel}")
        if len(missing_dest) > 20:
            messages.append(f"       ... and {len(missing_dest) - 20} more")

    for class_name, count in sorted(class_counts.items()):
        if count == expected_per_class:
            messages.append(f"[PASS] Class '{class_name}' = {count}")
        else:
            ok = False
            messages.append(
                f"[FAIL] Class '{class_name}' = {count} (expected {expected_per_class})"
            )

    # Also ensure we have exactly 10 classes.
    if len(class_counts) == 10:
        messages.append(f"[PASS] Number of classes = {len(class_counts)}")
    else:
        ok = False
        messages.append(
            f"[FAIL] Number of classes = {len(class_counts)} (expected 10)"
        )

    # Unique paths check.
    if len(relative_paths) == len(set(relative_paths)):
        messages.append("[PASS] All split relative_path values are unique")
    else:
        ok = False
        messages.append("[FAIL] Duplicate relative_path values in split.csv")

    return ok, messages


def main() -> None:
    args = parse_args()
    split_csv = Path(args.split_csv)
    source_root = Path(args.source_root)
    dest_root = Path(args.dest_root)

    print("=" * 60)
    print("Copy EuroSAT subset from existing split.csv")
    print("=" * 60)
    print(f"split.csv   : {split_csv}")
    print(f"source_root : {source_root}")
    print(f"dest_root   : {dest_root}")

    if not source_root.exists():
        raise FileNotFoundError(f"Source dataset not found: {source_root}")

    relative_paths = load_relative_paths(split_csv)
    print(f"Entries in split.csv: {len(relative_paths)}")

    if len(relative_paths) != 10000:
        raise RuntimeError(
            f"Expected 10000 entries in split.csv, found {len(relative_paths)}"
        )

    copied, missing = copy_images(relative_paths, source_root, dest_root)
    if missing:
        print("\n[ERROR] Missing source files (original dataset not modified):")
        for rel in missing:
            print(f"  - {rel}")
        raise FileNotFoundError(
            f"{len(missing)} image(s) listed in split.csv were not found under {source_root}"
        )

    print(f"\nCopied {copied} images to {dest_root}")

    ok, messages = verify_destination(dest_root, relative_paths)
    print("\n" + "=" * 60)
    print("VERIFICATION")
    print("=" * 60)
    for msg in messages:
        print(msg)
    print("=" * 60)
    print("OVERALL:", "PASSED" if ok else "FAILED")
    print("=" * 60)

    if not ok:
        raise RuntimeError("Destination verification failed.")


if __name__ == "__main__":
    main()
