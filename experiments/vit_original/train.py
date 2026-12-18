"""
Experiment A — Original EuroSAT RGB images + ViT-Tiny

Usage (from project root):

  # Lightweight checks only (no full training):
  python -m experiments.vit_original.train --dry_run

  # Full training (use Colab GPU for 20 epochs):
  python -m experiments.vit_original.train \\
      --dataset_root dataset/EuroSat/EuroSAT \\
      --output_dir experiments/vit_original/outputs
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.optim import AdamW

# Allow running as a module or as a script from any working directory.
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from experiments.common.metrics import (
    collect_predictions,
    compute_metrics,
    save_classification_report_txt,
    save_confusion_matrix_png,
    save_final_metrics_txt,
)
from experiments.common.plotting import save_accuracy_curve, save_loss_curve
from experiments.common.reproducibility import set_seed
from experiments.common.split_manager import (
    create_balanced_stratified_split,
    print_verification,
    save_split_csv,
    verify_split,
)
from experiments.vit_original import config as cfg
from experiments.vit_original.dataset import build_dataloaders
from experiments.vit_original.model import create_vit_tiny


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Experiment A: Original EuroSAT + ViT-Tiny"
    )
    parser.add_argument(
        "--dataset_root",
        type=str,
        default=str(cfg.DEFAULT_DATASET_ROOT),
        help="Path to EuroSAT RGB root (folders per class).",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=str(cfg.DEFAULT_OUTPUT_DIR),
        help="Directory for split, checkpoints, metrics, and plots.",
    )
    parser.add_argument("--epochs", type=int, default=cfg.EPOCHS)
    parser.add_argument("--batch_size", type=int, default=cfg.BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=cfg.LEARNING_RATE)
    parser.add_argument("--seed", type=int, default=cfg.SEED)
    parser.add_argument("--num_workers", type=int, default=cfg.NUM_WORKERS)
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Create/verify split, build loaders, run one batch, then exit.",
    )
    parser.add_argument(
        "--create_split_only",
        action="store_true",
        help="Only create and verify split.csv, then exit.",
    )
    return parser.parse_args()


def ensure_split(dataset_root: Path, output_dir: Path, seed: int) -> Path:
    split_path = output_dir / "split.csv"
    rows = create_balanced_stratified_split(
        dataset_root=dataset_root,
        images_per_class=cfg.IMAGES_PER_CLASS,
        train_per_class=cfg.TRAIN_PER_CLASS,
        val_per_class=cfg.VAL_PER_CLASS,
        test_per_class=cfg.TEST_PER_CLASS,
        seed=seed,
    )
    save_split_csv(rows, split_path)
    ok, messages = verify_split(
        rows,
        expected_total=cfg.EXPECTED_TOTAL,
        expected_per_class=cfg.IMAGES_PER_CLASS,
        expected_train=cfg.EXPECTED_TRAIN,
        expected_val=cfg.EXPECTED_VAL,
        expected_test=cfg.EXPECTED_TEST,
        train_per_class=cfg.TRAIN_PER_CLASS,
        val_per_class=cfg.VAL_PER_CLASS,
        test_per_class=cfg.TEST_PER_CLASS,
    )
    print_verification(messages, ok)
    if not ok:
        raise RuntimeError("Split verification failed. Aborting.")
    print(f"Saved split file: {split_path}")
    return split_path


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

    avg_loss = running_loss / max(total, 1)
    accuracy = 100.0 * correct / max(total, 1)
    return avg_loss, accuracy


def save_training_history(history: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "epoch",
        "train_loss",
        "train_accuracy",
        "val_loss",
        "val_accuracy",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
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


def save_experiment_config(
    path: Path,
    dataset_root: Path,
    output_dir: Path,
    device: torch.device,
    args: argparse.Namespace,
) -> None:
    payload = cfg.to_dict()
    payload["runtime"] = {
        "dataset_root": str(dataset_root),
        "output_dir": str(output_dir),
        "device": str(device),
        "cuda_available": torch.cuda.is_available(),
        "epochs_requested": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.lr,
        "seed": args.seed,
        "num_workers": args.num_workers,
        "dry_run": bool(args.dry_run),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def dry_run_check(
    model: nn.Module,
    train_loader: torch.utils.data.DataLoader,
    device: torch.device,
) -> None:
    print("\nRunning dry-run forward pass on one training batch...")
    model.eval()
    images, labels = next(iter(train_loader))
    images = images.to(device)
    labels = labels.to(device)
    with torch.no_grad():
        outputs = model(images)
    print(f"  Batch images shape : {tuple(images.shape)}")
    print(f"  Batch labels shape : {tuple(labels.shape)}")
    print(f"  Model output shape : {tuple(outputs.shape)}")
    print("Dry-run OK.")


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    dataset_root = Path(args.dataset_root)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not dataset_root.exists():
        raise FileNotFoundError(
            f"Dataset root not found: {dataset_root}\n"
            "Pass --dataset_root pointing to the EuroSAT RGB folder "
            "(contains class subfolders such as AnnualCrop, Forest, ...)."
        )

    print("=" * 60)
    print("EXPERIMENT A - Original EuroSAT RGB + ViT-Tiny")
    print("=" * 60)
    print(f"Dataset root : {dataset_root}")
    print(f"Output dir   : {output_dir}")
    print(f"Seed         : {args.seed}")

    split_path = ensure_split(dataset_root, output_dir, args.seed)

    if args.create_split_only:
        save_experiment_config(
            output_dir / "experiment_config.json",
            dataset_root,
            output_dir,
            torch.device("cpu"),
            args,
        )
        print("\ncreate_split_only complete. Exiting.")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device       : {device}")
    if device.type == "cuda":
        print(f"GPU          : {torch.cuda.get_device_name(0)}")

    train_loader, val_loader, test_loader, class_names = build_dataloaders(
        dataset_root=dataset_root,
        split_csv=split_path,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )

    print("\nDataLoader sizes:")
    print(f"  Train batches : {len(train_loader)}  (samples={len(train_loader.dataset)})")
    print(f"  Val batches   : {len(val_loader)}  (samples={len(val_loader.dataset)})")
    print(f"  Test batches  : {len(test_loader)}  (samples={len(test_loader.dataset)})")
    print(f"  Classes       : {class_names}")

    model = create_vit_tiny(num_classes=len(class_names)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=cfg.WEIGHT_DECAY,
    )

    save_experiment_config(
        output_dir / "experiment_config.json",
        dataset_root,
        output_dir,
        device,
        args,
    )

    if args.dry_run:
        dry_run_check(model, train_loader, device)
        print("\nDry-run finished. No training was performed.")
        print(f"Artifacts so far in: {output_dir}")
        return

    history = {
        "train_loss": [],
        "train_accuracy": [],
        "val_loss": [],
        "val_accuracy": [],
    }

    best_val_accuracy = -1.0
    best_model_path = output_dir / "best_vit_model.pth"

    print("\nStarting training...")
    print(f"Epochs={args.epochs} | Batch={args.batch_size} | LR={args.lr} | Opt=AdamW")
    start_time = time.time()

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

        print("=" * 60)
        print(f"Epoch [{epoch}/{args.epochs}]")
        print(f"Train Loss : {train_loss:.4f} | Train Acc : {train_acc:.2f}%")
        print(f"Val   Loss : {val_loss:.4f} | Val   Acc : {val_acc:.2f}%")
        print("=" * 60)

        # Checkpoint selection based ONLY on validation accuracy.
        if val_acc > best_val_accuracy:
            best_val_accuracy = val_acc
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "epoch": epoch,
                    "val_accuracy": val_acc,
                    "val_loss": val_loss,
                    "class_names": class_names,
                    "model_name": cfg.MODEL_NAME,
                    "seed": args.seed,
                },
                best_model_path,
            )
            print(f"Best model updated (val_acc={val_acc:.2f}%) -> {best_model_path}")

    elapsed = time.time() - start_time
    print(f"\nTraining finished in {elapsed / 60:.2f} minutes.")
    print(f"Best validation accuracy: {best_val_accuracy:.2f}%")

    save_training_history(history, output_dir / "training_history.csv")
    save_accuracy_curve(
        history["train_accuracy"],
        history["val_accuracy"],
        output_dir / "accuracy_curve.png",
    )
    save_loss_curve(
        history["train_loss"],
        history["val_loss"],
        output_dir / "loss_curve.png",
    )

    # Final test evaluation: load BEST validation checkpoint once.
    print("\nLoading best validation checkpoint for final test evaluation...")
    checkpoint = torch.load(best_model_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])

    y_true, y_pred = collect_predictions(model, test_loader, device)
    metrics = compute_metrics(y_true, y_pred, class_names)

    print("\n========== FINAL TEST RESULTS ==========")
    print(f"Test Accuracy      : {metrics['test_accuracy'] * 100:.4f}%")
    print(f"Weighted Precision : {metrics['weighted_precision']:.6f}")
    print(f"Weighted Recall    : {metrics['weighted_recall']:.6f}")
    print(f"Weighted F1-score  : {metrics['weighted_f1']:.6f}")
    print("\nClassification Report:")
    print(metrics["classification_report_text"])

    save_final_metrics_txt(metrics, output_dir / "final_metrics.txt")
    save_classification_report_txt(
        metrics["classification_report_text"],
        output_dir / "classification_report.txt",
    )
    save_confusion_matrix_png(
        metrics["confusion_matrix"],
        class_names,
        output_dir / "confusion_matrix.png",
    )

    # Refresh config with final outcome summary.
    config_path = output_dir / "experiment_config.json"
    with config_path.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    payload["results_summary"] = {
        "best_val_accuracy_percent": best_val_accuracy,
        "best_checkpoint_epoch": int(checkpoint.get("epoch", -1)),
        "test_accuracy": metrics["test_accuracy"],
        "weighted_precision": metrics["weighted_precision"],
        "weighted_recall": metrics["weighted_recall"],
        "weighted_f1": metrics["weighted_f1"],
        "training_minutes": elapsed / 60.0,
    }
    with config_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print("\nSaved research artifacts:")
    for name in [
        "best_vit_model.pth",
        "split.csv",
        "training_history.csv",
        "final_metrics.txt",
        "classification_report.txt",
        "accuracy_curve.png",
        "loss_curve.png",
        "confusion_matrix.png",
        "experiment_config.json",
    ]:
        print(f"  - {output_dir / name}")


if __name__ == "__main__":
    main()
