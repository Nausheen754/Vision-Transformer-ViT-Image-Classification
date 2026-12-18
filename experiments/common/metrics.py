"""Evaluation metrics and report writers for research experiments."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


@torch.no_grad()
def collect_predictions(
    model: torch.nn.Module,
    data_loader: torch.utils.data.DataLoader,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    all_labels: List[int] = []
    all_preds: List[int] = []

    for images, labels in data_loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        outputs = model(images)
        preds = torch.argmax(outputs, dim=1)
        all_labels.extend(labels.cpu().numpy().tolist())
        all_preds.extend(preds.cpu().numpy().tolist())

    return np.asarray(all_labels), np.asarray(all_preds)


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: Sequence[str],
) -> Dict[str, object]:
    report_dict = classification_report(
        y_true,
        y_pred,
        target_names=list(class_names),
        output_dict=True,
        digits=4,
        zero_division=0,
    )
    report_text = classification_report(
        y_true,
        y_pred,
        target_names=list(class_names),
        digits=4,
        zero_division=0,
    )
    cm = confusion_matrix(y_true, y_pred)

    metrics = {
        "test_accuracy": float(accuracy_score(y_true, y_pred)),
        "weighted_precision": float(
            precision_score(y_true, y_pred, average="weighted", zero_division=0)
        ),
        "weighted_recall": float(
            recall_score(y_true, y_pred, average="weighted", zero_division=0)
        ),
        "weighted_f1": float(
            f1_score(y_true, y_pred, average="weighted", zero_division=0)
        ),
        "classification_report_dict": report_dict,
        "classification_report_text": report_text,
        "confusion_matrix": cm,
    }
    return metrics


def save_final_metrics_txt(metrics: Dict[str, object], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        f.write("Experiment A - Original EuroSAT RGB - Final Test Metrics\n")
        f.write("=" * 60 + "\n")
        f.write(f"Test Accuracy       : {metrics['test_accuracy'] * 100:.4f}%\n")
        f.write(f"Weighted Precision  : {metrics['weighted_precision']:.6f}\n")
        f.write(f"Weighted Recall     : {metrics['weighted_recall']:.6f}\n")
        f.write(f"Weighted F1-score   : {metrics['weighted_f1']:.6f}\n")
        f.write("\nPer-class Precision / Recall / F1:\n")
        f.write("-" * 60 + "\n")
        report_dict = metrics["classification_report_dict"]
        for class_name, values in report_dict.items():
            if class_name in {"accuracy", "macro avg", "weighted avg"}:
                continue
            f.write(
                f"{class_name:25s}  "
                f"P={values['precision']:.4f}  "
                f"R={values['recall']:.4f}  "
                f"F1={values['f1-score']:.4f}  "
                f"support={int(values['support'])}\n"
            )


def save_classification_report_txt(report_text: str, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(report_text, encoding="utf-8")


def save_confusion_matrix_png(
    cm: np.ndarray,
    class_names: Sequence[str],
    path: str | Path,
    title: str = "Confusion Matrix - ViT-Tiny (Original Images)",
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(10, 10))
    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=list(class_names),
    )
    disp.plot(ax=ax, xticks_rotation=45, cmap="Blues", colorbar=True)
    ax.set_title(title)
    plt.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
