"""Dataset helpers for 5-fold CV (original RGB images only)."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from experiments.vit_5fold import config as cfg


class EuroSATPathDataset(Dataset):
    def __init__(
        self,
        dataset_root: str | Path,
        samples: Sequence[Dict[str, object]],
        transform: Optional[transforms.Compose] = None,
    ) -> None:
        self.dataset_root = Path(dataset_root)
        self.samples = list(samples)
        self.transform = transform
        if not self.samples:
            raise ValueError("Dataset received zero samples.")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        row = self.samples[index]
        image_path = self.dataset_root / str(row["relative_path"])
        image = Image.open(image_path).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        label = int(row["class_idx"])
        return image, label


def get_transforms() -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize((cfg.IMG_SIZE, cfg.IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=cfg.IMAGENET_MEAN, std=cfg.IMAGENET_STD),
        ]
    )


def build_fold_dataloaders(
    dataset_root: str | Path,
    train_samples: Sequence[Dict[str, object]],
    val_samples: Sequence[Dict[str, object]],
    batch_size: int = cfg.BATCH_SIZE,
    num_workers: int = cfg.NUM_WORKERS,
) -> Tuple[DataLoader, DataLoader]:
    transform = get_transforms()
    train_ds = EuroSATPathDataset(dataset_root, train_samples, transform=transform)
    val_ds = EuroSATPathDataset(dataset_root, val_samples, transform=transform)

    pin_memory = torch.cuda.is_available()
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    return train_loader, val_loader
