"""ViT-Tiny model factory for Experiment A."""

from __future__ import annotations

import timm
import torch.nn as nn

from experiments.vit_original import config as cfg


def create_vit_tiny(num_classes: int = cfg.NUM_CLASSES) -> nn.Module:
    """
    Create ImageNet-pretrained Vision Transformer Tiny and replace the
    classification head for EuroSAT (10 classes).
    """
    model = timm.create_model(
        cfg.MODEL_NAME,
        pretrained=cfg.PRETRAINED,
    )
    model.head = nn.Linear(model.head.in_features, num_classes)
    return model
