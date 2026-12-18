"""
5-Fold Cross-Validation — ViT-Tiny on the fixed 10k EuroSAT subset.

Uses experiments/vit_original/outputs/split.csv image list ONLY
(does not modify the hold-out experiment).

Usage (from project root):

  python -m experiments.vit_5fold.train --dry_run --num_workers 0

  python -m experiments.vit_5fold.train \\
      --dataset_root dataset/EuroSAT_10000 \\
      --output_dir experiments/vit_5fold/outputs \\
      --num_workers 2
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from experiments.common.metrics import collect_predictions, compute_metrics
from experiments.common.reproducibility import set_seed
from experiments.vit_5fold import config as cfg
from experiments.vit_5fold.dataset import build_fold_dataloaders
from experiments.vit_5fold.folds import (
    create_stratified_folds,
    get_fold_samples,
    load_fixed_10000_from_split_csv,
    print_verification,
    save_folds_csv,
    verify_folds,
    verify_images_exist,
)
from experiments.vit_5fold.model import create_vit_tiny
from experiments.vit_5fold.plotting import save_cv_metrics_barplot, save_fold_curves


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="5-fold CV for ViT-Tiny on fixed EuroSAT 10k subset"
    )
    parser.add_argument(
        "--dataset_root",
        type=str,
        default=str(cfg.DEFAULT_DATASET_ROOT),
        help="Root with ClassName/ subfolders (EuroSAT_10000 or full EuroSAT RGB).",
    )
    parser.add_argument(
        "--split_csv",
        type=str,
        default=str(cfg.DEFAULT_SPLIT_CSV),
        help="Existing hold-out split.csv (image list only; not modified).",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=str(cfg.DEFAULT_OUTPUT_DIR),
    )
    parser.add_argument("--epochs", type=int, default=cfg.EPOCHS)
    parser.add_argument("--batch_size", type=int, default=cfg.BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=cfg.LEARNING_RATE)
    parser.add_argument("--seed", type=int, default=cfg.SEED)
    parser.add_argument("--num_workers", type=int, default=cfg.NUM_WORKERS)
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Verify folds, loaders, and one ViT forward pass; do not train.",
    )
    return parser.parse_args()


def run_one_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer | None,
    device: torch.device,
    train: bool,
) -> tuple[float, float]:
    if train:
        model.train()
    else:
        model.eval()

    running_loss = 0.0
    correct = 0
    total = 0
    context = torch.enable_grad() if train else torch.no_grad()

    with context:
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            if train:
                assert optimizer is not None
                optimizer.zero_grad(set_to_none=True)

            outputs = model(images)
            loss = criterion(outputs, labels)

            if train:
                loss.backward()
                optimizer.step()

            running_loss += loss.item() * labels.size(0)
            preds = torch.argmax(outputs, dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

    return running_loss / max(total, 1), 100.0 * correct / max(total, 1)


def save_history_csv(history: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["epoch", "train_loss", "train_accuracy", "val_loss", "val_accuracy"]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for i in range(len(history["train_loss"])):
            writer.writerow(
                {
                    "epoch": i + 1,
                    "train_loss": history["train_loss"][i],
                    "train_accuracy": history["train_accuracy"][i],
                    "val_loss": history["val_loss"][i],
                    "val_accuracy": history["val_accuracy"][i],
                }
            )


def write_fold_metrics_txt(path: Path, fold: int, metrics: dict, best_epoch: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        f.write(f"Fold {fold} — Validation Metrics (best checkpoint)\n")
        f.write("=" * 60 + "\n")
        f.write(f"Best epoch           : {best_epoch}\n")
        f.write(f"Accuracy             : {metrics['test_accuracy'] * 100:.4f}%\n")
        f.write(f"Weighted Precision   : {metrics['weighted_precision']:.6f}\n")
        f.write(f"Weighted Recall      : {metrics['weighted_recall']:.6f}\n")
        f.write(f"Weighted F1-score    : {metrics['weighted_f1']:.6f}\n")
        f.write("\nClassification Report:\n")
        f.write(str(metrics["classification_report_text"]))
        f.write("\n")


def write_cv_summary(
    path: Path,
    fold_metrics: list[dict],
) -> dict:
    accs = np.array([m["accuracy"] for m in fold_metrics], dtype=np.float64)
    precs = np.array([m["precision"] for m in fold_metrics], dtype=np.float64)
    recs = np.array([m["recall"] for m in fold_metrics], dtype=np.float64)
    f1s = np.array([m["f1"] for m in fold_metrics], dtype=np.float64)

    summary = {
        "mean_accuracy": float(accs.mean()),
        "std_accuracy": float(accs.std(ddof=1)),
        "mean_precision": float(precs.mean()),
        "std_precision": float(precs.std(ddof=1)),
        "mean_recall": float(recs.mean()),
        "std_recall": float(recs.std(ddof=1)),
        "mean_f1": float(f1s.mean()),
        "std_f1": float(f1s.std(ddof=1)),
    }

    lines = []
    lines.append("5-Fold Cross-Validation Results")
    lines.append("=" * 60)
    lines.append("Model: vit_tiny_patch16_224 (ImageNet pretrained)")
    lines.append("Dataset: fixed 10,000 EuroSAT RGB images from split.csv")
    lines.append(f"Seed: {cfg.SEED} | StratifiedKFold n_splits=5 shuffle=True")
    lines.append("")
    for m in fold_metrics:
        lines.append(
            f"Fold {m['fold']} Accuracy: {m['accuracy'] * 100:.2f}%  "
            f"(P={m['precision']:.4f}, R={m['recall']:.4f}, F1={m['f1']:.4f})"
        )
    lines.append("")
    lines.append(
        f"Mean Accuracy : {summary['mean_accuracy'] * 100:.2f}% "
        f"+/- {summary['std_accuracy'] * 100:.2f}%"
    )
    lines.append(
        f"Mean Precision: {summary['mean_precision']:.4f} "
        f"+/- {summary['std_precision']:.4f}"
    )
    lines.append(
        f"Mean Recall   : {summary['mean_recall']:.4f} "
        f"+/- {summary['std_recall']:.4f}"
    )
    lines.append(
        f"Mean F1       : {summary['mean_f1']:.4f} "
        f"+/- {summary['std_f1']:.4f}"
    )
    lines.append("=" * 60)

    text = "\n".join(lines) + "\n"
    path.write_text(text, encoding="utf-8")
    print("\n" + text)
    return summary


def prepare_folds(
    split_csv: Path, output_dir: Path, seed: int
) -> tuple[list[dict], list[dict], dict]:
    samples = load_fixed_10000_from_split_csv(split_csv)
    fold_rows = create_stratified_folds(samples, n_splits=cfg.N_SPLITS, seed=seed)
    folds_path = save_folds_csv(fold_rows, output_dir / "folds.csv")
    ok, messages, stats = verify_folds(samples, fold_rows)
    print_verification(messages, ok)
    if not ok:
        raise RuntimeError("Fold verification failed.")
    print(f"Saved fold assignments: {folds_path}")
    return samples, fold_rows, stats


def dry_run(
    dataset_root: Path,
    samples: list[dict],
    fold_rows: list[dict],
    device: torch.device,
    batch_size: int,
    num_workers: int,
) -> None:
    print("\n--- Dry-run checks ---")
    ok_files, file_msgs = verify_images_exist(samples, dataset_root)
    for msg in file_msgs:
        print(msg)
    if not ok_files:
        raise FileNotFoundError("One or more split.csv images are missing.")

    # Check first fold loaders + fresh ViT forward
    train_samples = get_fold_samples(fold_rows, 1, "train")
    val_samples = get_fold_samples(fold_rows, 1, "validation")
    train_loader, val_loader = build_fold_dataloaders(
        dataset_root, train_samples, val_samples, batch_size, num_workers
    )
    print(
        f"[PASS] Fold 1 DataLoaders: "
        f"train_batches={len(train_loader)} ({len(train_loader.dataset)} images), "
        f"val_batches={len(val_loader)} ({len(val_loader.dataset)} images)"
    )

    set_seed(cfg.fold_seed(cfg.SEED, 0))
    model = create_vit_tiny(num_classes=cfg.NUM_CLASSES, pretrained=True).to(device)
    model.eval()
    images, labels = next(iter(train_loader))
    images = images.to(device)
    with torch.no_grad():
        outputs = model(images)
    print(f"[PASS] Batch images shape : {tuple(images.shape)}")
    print(f"[PASS] Batch labels shape : {tuple(labels.shape)}")
    print(f"[PASS] ViT output shape   : {tuple(outputs.shape)}")
    if outputs.shape[-1] != cfg.NUM_CLASSES:
        raise RuntimeError(f"Expected output dim {cfg.NUM_CLASSES}, got {outputs.shape}")
    print("[PASS] Fresh pretrained ViT-Tiny created successfully for fold 1")
    print("\nDry-run finished. No training was performed.")


def train_one_fold(
    fold: int,
    fold_rows: list[dict],
    dataset_root: Path,
    output_dir: Path,
    device: torch.device,
    args: argparse.Namespace,
) -> dict:
    fold_dir = output_dir / f"fold_{fold}"
    fold_dir.mkdir(parents=True, exist_ok=True)

    seed = cfg.fold_seed(args.seed, fold - 1)
    set_seed(seed)
    print("\n" + "=" * 60)
    print(f"FOLD {fold}/{cfg.N_SPLITS}  |  seed={seed}  |  fresh pretrained ViT-Tiny")
    print("=" * 60)

    train_samples = get_fold_samples(fold_rows, fold, "train")
    val_samples = get_fold_samples(fold_rows, fold, "validation")
    train_loader, val_loader = build_fold_dataloaders(
        dataset_root,
        train_samples,
        val_samples,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )
    print(f"Train={len(train_samples)} | Val={len(val_samples)}")

    # IMPORTANT: brand-new ImageNet-pretrained model every fold
    model = create_vit_tiny(num_classes=cfg.NUM_CLASSES, pretrained=True).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=cfg.WEIGHT_DECAY)

    history = {
        "train_loss": [],
        "train_accuracy": [],
        "val_loss": [],
        "val_accuracy": [],
    }
    best_val_acc = -1.0
    best_epoch = -1
    best_path = fold_dir / "best_model.pth"

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = run_one_epoch(
            model, train_loader, criterion, optimizer, device, train=True
        )
        val_loss, val_acc = run_one_epoch(
            model, val_loader, criterion, None, device, train=False
        )
        history["train_loss"].append(train_loss)
        history["train_accuracy"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_accuracy"].append(val_acc)

        print(
            f"Fold {fold} Epoch [{epoch}/{args.epochs}]  "
            f"Train Loss={train_loss:.4f} Acc={train_acc:.2f}%  |  "
            f"Val Loss={val_loss:.4f} Acc={val_acc:.2f}%"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "fold": fold,
                    "epoch": epoch,
                    "val_accuracy": val_acc,
                    "val_loss": val_loss,
                    "seed": seed,
                    "model_name": cfg.MODEL_NAME,
                    "class_names": cfg.CLASS_NAMES,
                },
                best_path,
            )
            print(f"  -> Best fold model updated (val_acc={val_acc:.2f}%)")

    save_history_csv(history, fold_dir / "training_history.csv")
    save_fold_curves(
        history["train_accuracy"],
        history["val_accuracy"],
        history["train_loss"],
        history["val_loss"],
        fold_dir,
        fold,
    )

    # Evaluate best checkpoint on this fold's validation set
    ckpt = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    y_true, y_pred = collect_predictions(model, val_loader, device)
    metrics = compute_metrics(y_true, y_pred, cfg.CLASS_NAMES)
    write_fold_metrics_txt(fold_dir / "metrics.txt", fold, metrics, best_epoch)

    result = {
        "fold": fold,
        "accuracy": float(metrics["test_accuracy"]),
        "precision": float(metrics["weighted_precision"]),
        "recall": float(metrics["weighted_recall"]),
        "f1": float(metrics["weighted_f1"]),
        "best_epoch": best_epoch,
        "best_val_accuracy_during_training": best_val_acc,
    }
    print(
        f"Fold {fold} final val metrics: "
        f"Acc={result['accuracy'] * 100:.2f}%  "
        f"P={result['precision']:.4f}  "
        f"R={result['recall']:.4f}  "
        f"F1={result['f1']:.4f}"
    )
    # Free GPU memory between folds on Colab
    del model, optimizer, train_loader, val_loader
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return result


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    dataset_root = Path(args.dataset_root)
    split_csv = Path(args.split_csv)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not dataset_root.exists():
        raise FileNotFoundError(f"Dataset root not found: {dataset_root}")
    if not split_csv.exists():
        raise FileNotFoundError(f"split.csv not found: {split_csv}")

    print("=" * 60)
    print("EXPERIMENT: ViT-Tiny 5-Fold Cross-Validation")
    print("=" * 60)
    print(f"split_csv    : {split_csv}")
    print(f"dataset_root : {dataset_root}")
    print(f"output_dir   : {output_dir}")
    print(f"seed         : {args.seed}")
    print("NOTE: Hold-out experiment outputs are NOT modified.")

    samples, fold_rows, fold_stats = prepare_folds(split_csv, output_dir, args.seed)

    # Save experiment config (does not touch vit_original)
    config_payload = cfg.to_dict()
    config_payload["runtime"] = {
        "dataset_root": str(dataset_root),
        "split_csv": str(split_csv),
        "output_dir": str(output_dir),
        "dry_run": bool(args.dry_run),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "num_workers": args.num_workers,
    }
    config_payload["fold_size_stats"] = fold_stats
    with (output_dir / "experiment_config.json").open("w", encoding="utf-8") as f:
        json.dump(config_payload, f, indent=2)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device       : {device}")
    if device.type == "cuda":
        print(f"GPU          : {torch.cuda.get_device_name(0)}")

    if args.dry_run:
        dry_run(
            dataset_root,
            samples,
            fold_rows,
            device,
            args.batch_size,
            args.num_workers,
        )
        return

    start = time.time()
    fold_metrics: list[dict] = []
    for fold in range(1, cfg.N_SPLITS + 1):
        fold_metrics.append(
            train_one_fold(fold, fold_rows, dataset_root, output_dir, device, args)
        )

    # Aggregate CSV
    cv_csv = output_dir / "cross_validation_results.csv"
    with cv_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["Fold", "Accuracy", "Precision", "Recall", "F1", "BestEpoch"]
        )
        writer.writeheader()
        for m in fold_metrics:
            writer.writerow(
                {
                    "Fold": m["fold"],
                    "Accuracy": m["accuracy"],
                    "Precision": m["precision"],
                    "Recall": m["recall"],
                    "F1": m["f1"],
                    "BestEpoch": m["best_epoch"],
                }
            )

    summary = write_cv_summary(output_dir / "cross_validation_summary.txt", fold_metrics)
    save_cv_metrics_barplot(
        [m["fold"] for m in fold_metrics],
        [m["accuracy"] for m in fold_metrics],
        [m["precision"] for m in fold_metrics],
        [m["recall"] for m in fold_metrics],
        [m["f1"] for m in fold_metrics],
        output_dir / "cross_validation_metrics.png",
    )

    # Update config with results
    config_payload["results_summary"] = summary
    config_payload["fold_results"] = fold_metrics
    config_payload["runtime"]["elapsed_minutes"] = (time.time() - start) / 60.0
    with (output_dir / "experiment_config.json").open("w", encoding="utf-8") as f:
        json.dump(config_payload, f, indent=2)

    print(f"Saved CV results to: {output_dir}")
    print(f"Elapsed: {(time.time() - start) / 60.0:.2f} minutes")


if __name__ == "__main__":
    main()
