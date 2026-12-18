"""Experiment config — 5-fold CV for ViT-Tiny on the fixed 10k EuroSAT subset."""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Reuse the SAME 10,000 images from the hold-out experiment split file.
# Do NOT regenerate image selection.
DEFAULT_SPLIT_CSV = (
    PROJECT_ROOT / "experiments" / "vit_original" / "outputs" / "split.csv"
)

# Prefer the compact 10k copy; fall back to full EuroSAT RGB root.
_EURO_10000 = PROJECT_ROOT / "dataset" / "EuroSAT_10000"
_EURO_FULL = PROJECT_ROOT / "dataset" / "EuroSat" / "EuroSAT"
DEFAULT_DATASET_ROOT = _EURO_10000 if _EURO_10000.exists() else _EURO_FULL

DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"

SEED = 42
N_SPLITS = 5
NUM_CLASSES = 10
EXPECTED_TOTAL = 10000
IMAGES_PER_CLASS = 1000
# Stratified 5-fold: 4/5 train, 1/5 val per fold
EXPECTED_TRAIN_PER_FOLD = 8000
EXPECTED_VAL_PER_FOLD = 2000
EXPECTED_TRAIN_PER_CLASS = 800
EXPECTED_VAL_PER_CLASS = 200

MODEL_NAME = "vit_tiny_patch16_224"
PRETRAINED = True
IMG_SIZE = 224
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

BATCH_SIZE = 32
EPOCHS = 20
LEARNING_RATE = 1e-4
OPTIMIZER_NAME = "AdamW"
LOSS_NAME = "CrossEntropyLoss"
WEIGHT_DECAY = 0.01
NUM_WORKERS = 2

EXPERIMENT_NAME = "vit_5fold"
EXPERIMENT_DESCRIPTION = (
    "5-fold stratified cross-validation of ImageNet-pretrained ViT-Tiny "
    "on the fixed 10,000-image EuroSAT RGB subset from split.csv."
)

CLASS_NAMES = [
    "AnnualCrop",
    "Forest",
    "HerbaceousVegetation",
    "Highway",
    "Industrial",
    "Pasture",
    "PermanentCrop",
    "Residential",
    "River",
    "SeaLake",
]


def fold_seed(base_seed: int, fold_index: int) -> int:
    """Deterministic per-fold seed (fold_index is 0-based)."""
    return base_seed + fold_index * 1000


def to_dict() -> dict:
    return {
        "experiment_name": EXPERIMENT_NAME,
        "experiment_description": EXPERIMENT_DESCRIPTION,
        "seed": SEED,
        "n_splits": N_SPLITS,
        "source_split_csv": str(DEFAULT_SPLIT_CSV),
        "dataset": {
            "name": "EuroSAT_RGB_fixed_10000",
            "total_images": EXPECTED_TOTAL,
            "num_classes": NUM_CLASSES,
            "images_per_class": IMAGES_PER_CLASS,
            "train_per_fold": EXPECTED_TRAIN_PER_FOLD,
            "val_per_fold": EXPECTED_VAL_PER_FOLD,
            "train_per_class_per_fold": EXPECTED_TRAIN_PER_CLASS,
            "val_per_class_per_fold": EXPECTED_VAL_PER_CLASS,
        },
        "model": {
            "name": MODEL_NAME,
            "pretrained": PRETRAINED,
            "num_classes": NUM_CLASSES,
            "fresh_model_each_fold": True,
        },
        "preprocessing": {
            "img_size": IMG_SIZE,
            "mean": IMAGENET_MEAN,
            "std": IMAGENET_STD,
            "train_augmentation": False,
        },
        "training": {
            "optimizer": OPTIMIZER_NAME,
            "learning_rate": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY,
            "loss": LOSS_NAME,
            "batch_size": BATCH_SIZE,
            "epochs": EPOCHS,
            "checkpoint_metric": "validation_accuracy",
        },
        "class_names": CLASS_NAMES,
    }
