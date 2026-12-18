"""Experiment A configuration — Original EuroSAT RGB + ViT-Tiny."""

from __future__ import annotations

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths (relative / configurable — no Windows absolute paths)
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASET_ROOT = PROJECT_ROOT / "dataset" / "EuroSat" / "EuroSAT"
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"

# ---------------------------------------------------------------------------
# Dataset / split
# ---------------------------------------------------------------------------
SEED = 42
NUM_CLASSES = 10
IMAGES_PER_CLASS = 1000
TRAIN_PER_CLASS = 800
VAL_PER_CLASS = 100
TEST_PER_CLASS = 100
EXPECTED_TOTAL = 10000
EXPECTED_TRAIN = 8000
EXPECTED_VAL = 1000
EXPECTED_TEST = 1000

# ---------------------------------------------------------------------------
# Model / preprocessing
# ---------------------------------------------------------------------------
MODEL_NAME = "vit_tiny_patch16_224"
PRETRAINED = True
IMG_SIZE = 224
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
BATCH_SIZE = 32
EPOCHS = 20
LEARNING_RATE = 1e-4
OPTIMIZER_NAME = "AdamW"
LOSS_NAME = "CrossEntropyLoss"
WEIGHT_DECAY = 0.01
NUM_WORKERS = 2  # Colab-friendly; set 0 on some Windows setups if needed

EXPERIMENT_NAME = "vit_original"
EXPERIMENT_DESCRIPTION = (
    "Experiment A: Original EuroSAT RGB images classified with "
    "ImageNet-pretrained ViT-Tiny (vit_tiny_patch16_224)."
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


def to_dict() -> dict:
    """Serializable experiment config for experiment_config.json."""
    return {
        "experiment_name": EXPERIMENT_NAME,
        "experiment_description": EXPERIMENT_DESCRIPTION,
        "seed": SEED,
        "dataset": {
            "name": "EuroSAT_RGB",
            "images_per_class": IMAGES_PER_CLASS,
            "num_classes": NUM_CLASSES,
            "total_images": EXPECTED_TOTAL,
            "train_size": EXPECTED_TRAIN,
            "validation_size": EXPECTED_VAL,
            "test_size": EXPECTED_TEST,
            "train_per_class": TRAIN_PER_CLASS,
            "val_per_class": VAL_PER_CLASS,
            "test_per_class": TEST_PER_CLASS,
            "split_ratios": [0.8, 0.1, 0.1],
        },
        "model": {
            "name": MODEL_NAME,
            "pretrained": PRETRAINED,
            "num_classes": NUM_CLASSES,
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
