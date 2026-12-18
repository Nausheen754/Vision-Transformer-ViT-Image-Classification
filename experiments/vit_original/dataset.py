"""Dataset and DataLoader builders for Experiment A (original images)."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from experiments.common.split_manager import load_split_csv
from experiments.vit_original import config as cfg


class EuroSATSplitDataset(Dataset):
    """Loads images listed in split.csv from a dataset root directory."""

    def __init__(
        self,
        dataset_root: str | Path,
        split_rows: Sequence[Dict[str, object]],
        split_name: str,
        transform: Optional[transforms.Compose] = None,
    ) -> None:
        self.dataset_root = Path(dataset_root)
        self.transform = transform
        self.samples = [r for r in split_rows if r["split"] == split_name]
        if not self.samples:
            raise ValueError(f"No samples found for split='{split_name}'")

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


def get_transforms(train: bool = False) -> transforms.Compose:
    """
    Shared preprocessing. Random augmentation is intentionally disabled for
    Experiment A so that Experiment B later differs only by image enhancement.
    """
    ops = [
        transforms.Resize((cfg.IMG_SIZE, cfg.IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=cfg.IMAGENET_MEAN, std=cfg.IMAGENET_STD),
    ]
    # Placeholder for future train-only augmentation (must not affect val/test).
    if train:
        pass
    return transforms.Compose(ops)


def build_dataloaders(
    dataset_root: str | Path,
    split_csv: str | Path,
    batch_size: int = cfg.BATCH_SIZE,
    num_workers: int = cfg.NUM_WORKERS,
) -> Tuple[DataLoader, DataLoader, DataLoader, List[str]]:
    rows = load_split_csv(split_csv)
    class_names = sorted({str(r["class_name"]) for r in rows}, key=lambda n: n)

    # Prefer canonical order from config when available.
    if set(class_names) == set(cfg.CLASS_NAMES):
        class_names = list(cfg.CLASS_NAMES)

    train_ds = EuroSATSplitDataset(
        dataset_root, rows, "train", transform=get_transforms(train=True)
    )
    val_ds = EuroSATSplitDataset(
        dataset_root, rows, "validation", transform=get_transforms(train=False)
    )
    test_ds = EuroSATSplitDataset(
        dataset_root, rows, "test", transform=get_transforms(train=False)
    )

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
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    return train_loader, val_loader, test_loader, class_names
