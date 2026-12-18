"""Build and verify stratified 5-fold assignments from the fixed split.csv."""

from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
from sklearn.model_selection import StratifiedKFold

from experiments.vit_5fold import config as cfg


def load_fixed_10000_from_split_csv(split_csv: str | Path) -> List[Dict[str, object]]:
    """
    Load all unique images from the hold-out split.csv.

    Ignores the original train/validation/test column — CV reuses the same
    10,000 source images with new fold assignments.
    """
    path = Path(split_csv)
    if not path.exists():
        raise FileNotFoundError(f"split.csv not found: {path}")

    rows: List[Dict[str, object]] = []
    seen = set()
    with path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rel = row["relative_path"].strip().replace("\\", "/")
            if rel in seen:
                continue
            seen.add(rel)
            rows.append(
                {
                    "relative_path": rel,
                    "class_name": row["class_name"],
                    "class_idx": int(row["class_idx"]),
                }
            )

    if len(rows) != cfg.EXPECTED_TOTAL:
        raise RuntimeError(
            f"Expected {cfg.EXPECTED_TOTAL} unique images in split.csv, found {len(rows)}"
        )
    return rows


def create_stratified_folds(
    samples: Sequence[Dict[str, object]],
    n_splits: int = cfg.N_SPLITS,
    seed: int = cfg.SEED,
) -> List[Dict[str, object]]:
    """
    Return fold assignment rows:
      relative_path, class_name, class_idx, fold (1..n_splits), role (train|validation)
    """
    paths = [str(s["relative_path"]) for s in samples]
    labels = np.asarray([int(s["class_idx"]) for s in samples], dtype=np.int64)
    meta = {str(s["relative_path"]): s for s in samples}

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    fold_rows: List[Dict[str, object]] = []

    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(paths, labels), start=1):
        for i in train_idx:
            s = meta[paths[i]]
            fold_rows.append(
                {
                    "relative_path": s["relative_path"],
                    "class_name": s["class_name"],
                    "class_idx": int(s["class_idx"]),
                    "fold": fold_idx,
                    "role": "train",
                }
            )
        for i in val_idx:
            s = meta[paths[i]]
            fold_rows.append(
                {
                    "relative_path": s["relative_path"],
                    "class_name": s["class_name"],
                    "class_idx": int(s["class_idx"]),
                    "fold": fold_idx,
                    "role": "validation",
                }
            )

    return fold_rows


def save_folds_csv(fold_rows: Sequence[Dict[str, object]], csv_path: str | Path) -> Path:
    path = Path(csv_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["relative_path", "class_name", "class_idx", "fold", "role"]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in fold_rows:
            writer.writerow(row)
    return path


def load_folds_csv(csv_path: str | Path) -> List[Dict[str, object]]:
    path = Path(csv_path)
    rows: List[Dict[str, object]] = []
    with path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(
                {
                    "relative_path": row["relative_path"],
                    "class_name": row["class_name"],
                    "class_idx": int(row["class_idx"]),
                    "fold": int(row["fold"]),
                    "role": row["role"],
                }
            )
    return rows


def get_fold_samples(
    fold_rows: Sequence[Dict[str, object]], fold: int, role: str
) -> List[Dict[str, object]]:
    return [r for r in fold_rows if int(r["fold"]) == fold and r["role"] == role]


def verify_folds(
    samples: Sequence[Dict[str, object]],
    fold_rows: Sequence[Dict[str, object]],
    n_splits: int = cfg.N_SPLITS,
    expected_total: int = cfg.EXPECTED_TOTAL,
    expected_train: int = cfg.EXPECTED_TRAIN_PER_FOLD,
    expected_val: int = cfg.EXPECTED_VAL_PER_FOLD,
    train_per_class: int = cfg.EXPECTED_TRAIN_PER_CLASS,
    val_per_class: int = cfg.EXPECTED_VAL_PER_CLASS,
) -> Tuple[bool, List[str], Dict[str, object]]:
    messages: List[str] = []
    ok = True
    stats: Dict[str, object] = {"folds": {}}

    unique_source = {str(s["relative_path"]) for s in samples}
    if len(unique_source) == expected_total:
        messages.append(f"[PASS] Unique source images = {len(unique_source)}")
    else:
        ok = False
        messages.append(
            f"[FAIL] Unique source images = {len(unique_source)} (expected {expected_total})"
        )

    class_counts = Counter(str(s["class_name"]) for s in samples)
    for name, count in sorted(class_counts.items()):
        if count == cfg.IMAGES_PER_CLASS:
            messages.append(f"[PASS] Source class '{name}' = {count}")
        else:
            ok = False
            messages.append(
                f"[FAIL] Source class '{name}' = {count} (expected {cfg.IMAGES_PER_CLASS})"
            )

    # Each image must appear in validation exactly once across folds.
    val_appearances: Counter[str] = Counter()
    for row in fold_rows:
        if row["role"] == "validation":
            val_appearances[str(row["relative_path"])] += 1

    if len(val_appearances) == expected_total and all(
        v == 1 for v in val_appearances.values()
    ):
        messages.append(
            "[PASS] Every image appears in validation exactly once across all folds"
        )
    else:
        ok = False
        multi = sum(1 for v in val_appearances.values() if v != 1)
        missing = expected_total - len(val_appearances)
        messages.append(
            f"[FAIL] Validation appearance check failed "
            f"(unique_val={len(val_appearances)}, wrong_count={multi}, missing={missing})"
        )

    for fold in range(1, n_splits + 1):
        train_rows = get_fold_samples(fold_rows, fold, "train")
        val_rows = get_fold_samples(fold_rows, fold, "validation")
        train_paths = {str(r["relative_path"]) for r in train_rows}
        val_paths = {str(r["relative_path"]) for r in val_rows}

        fold_stat = {
            "train": len(train_rows),
            "validation": len(val_rows),
            "train_per_class": dict(
                Counter(str(r["class_name"]) for r in train_rows)
            ),
            "val_per_class": dict(Counter(str(r["class_name"]) for r in val_rows)),
        }
        stats["folds"][f"fold_{fold}"] = fold_stat

        if len(train_rows) == expected_train:
            messages.append(f"[PASS] Fold {fold} train size = {len(train_rows)}")
        else:
            ok = False
            messages.append(
                f"[FAIL] Fold {fold} train size = {len(train_rows)} (expected {expected_train})"
            )

        if len(val_rows) == expected_val:
            messages.append(f"[PASS] Fold {fold} validation size = {len(val_rows)}")
        else:
            ok = False
            messages.append(
                f"[FAIL] Fold {fold} validation size = {len(val_rows)} "
                f"(expected {expected_val})"
            )

        overlap = train_paths & val_paths
        if not overlap:
            messages.append(f"[PASS] Fold {fold}: no train/validation overlap")
        else:
            ok = False
            messages.append(
                f"[FAIL] Fold {fold}: overlap = {len(overlap)} images"
            )

        # Class balance (exact for StratifiedKFold on 1000/class with 5 folds)
        train_pc = Counter(str(r["class_name"]) for r in train_rows)
        val_pc = Counter(str(r["class_name"]) for r in val_rows)
        for class_name in cfg.CLASS_NAMES:
            t = train_pc.get(class_name, 0)
            v = val_pc.get(class_name, 0)
            if t != train_per_class or v != val_per_class:
                ok = False
                messages.append(
                    f"[FAIL] Fold {fold} class '{class_name}': "
                    f"train={t} (exp {train_per_class}), val={v} (exp {val_per_class})"
                )

        # Quiet pass line once per fold if all classes OK
        if all(
            train_pc.get(c, 0) == train_per_class and val_pc.get(c, 0) == val_per_class
            for c in cfg.CLASS_NAMES
        ):
            messages.append(
                f"[PASS] Fold {fold}: per-class train={train_per_class}, "
                f"val={val_per_class} for all 10 classes"
            )

    return ok, messages, stats


def print_verification(messages: Sequence[str], ok: bool) -> None:
    print("=" * 60)
    print("5-FOLD CV VERIFICATION")
    print("=" * 60)
    for msg in messages:
        print(msg)
    print("=" * 60)
    print("OVERALL:", "PASSED" if ok else "FAILED")
    print("=" * 60)


def verify_images_exist(
    samples: Sequence[Dict[str, object]], dataset_root: str | Path
) -> Tuple[bool, List[str]]:
    root = Path(dataset_root)
    missing: List[str] = []
    for s in samples:
        path = root / str(s["relative_path"])
        if not path.is_file():
            missing.append(str(s["relative_path"]))
    if not missing:
        return True, [f"[PASS] All {len(samples)} images found under {root}"]
    msgs = [f"[FAIL] Missing {len(missing)} images under {root}"]
    msgs.extend(f"       - {p}" for p in missing[:20])
    if len(missing) > 20:
        msgs.append(f"       ... and {len(missing) - 20} more")
    return False, msgs
