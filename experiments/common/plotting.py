"""Plot helpers for training curves."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt


def save_accuracy_curve(
    train_accuracy: Sequence[float],
    val_accuracy: Sequence[float],
    path: str | Path,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    epochs = range(1, len(train_accuracy) + 1)
    plt.figure(figsize=(8, 5))
    plt.plot(epochs, train_accuracy, marker="o", label="Train Accuracy")
    plt.plot(epochs, val_accuracy, marker="o", label="Validation Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (%)")
    plt.title("ViT-Tiny Accuracy Curve (Original EuroSAT)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def save_loss_curve(
    train_loss: Sequence[float],
    val_loss: Sequence[float],
    path: str | Path,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    epochs = range(1, len(train_loss) + 1)
    plt.figure(figsize=(8, 5))
    plt.plot(epochs, train_loss, marker="o", label="Train Loss")
    plt.plot(epochs, val_loss, marker="o", label="Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("ViT-Tiny Loss Curve (Original EuroSAT)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
