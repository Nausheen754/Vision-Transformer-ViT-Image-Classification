"""Plotting helpers specific to 5-fold CV summaries."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np


def save_fold_curves(
    train_accuracy: Sequence[float],
    val_accuracy: Sequence[float],
    train_loss: Sequence[float],
    val_loss: Sequence[float],
    fold_dir: Path,
    fold: int,
) -> None:
    fold_dir.mkdir(parents=True, exist_ok=True)
    epochs = range(1, len(train_accuracy) + 1)

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, train_accuracy, marker="o", label="Train Accuracy")
    plt.plot(epochs, val_accuracy, marker="o", label="Validation Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (%)")
    plt.title(f"Fold {fold} Accuracy Curve")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(fold_dir / "accuracy_curve.png", dpi=150)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, train_loss, marker="o", label="Train Loss")
    plt.plot(epochs, val_loss, marker="o", label="Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title(f"Fold {fold} Loss Curve")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(fold_dir / "loss_curve.png", dpi=150)
    plt.close()


def save_cv_metrics_barplot(
    folds: Sequence[int],
    accuracies: Sequence[float],
    precisions: Sequence[float],
    recalls: Sequence[float],
    f1_scores: Sequence[float],
    path: str | Path,
) -> None:
    """accuracies/etc. are fractions in [0, 1]; plotted as percentages."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    x = np.arange(len(folds))
    width = 0.2
    acc = np.asarray(accuracies) * 100.0
    prec = np.asarray(precisions) * 100.0
    rec = np.asarray(recalls) * 100.0
    f1 = np.asarray(f1_scores) * 100.0

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(x - 1.5 * width, acc, width, label="Accuracy")
    ax.bar(x - 0.5 * width, prec, width, label="Precision")
    ax.bar(x + 0.5 * width, rec, width, label="Recall")
    ax.bar(x + 1.5 * width, f1, width, label="F1")
    ax.set_xticks(x)
    ax.set_xticklabels([f"Fold {f}" for f in folds])
    ax.set_ylabel("Score (%)")
    ax.set_ylim(0, 105)
    ax.set_title("5-Fold Cross-Validation Metrics (ViT-Tiny)")
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
