"""Fresh ViT-Tiny factory for each CV fold."""

from __future__ import annotations

import timm
import torch.nn as nn

from experiments.vit_5fold import config as cfg


def create_vit_tiny(num_classes: int = cfg.NUM_CLASSES, pretrained: bool = True) -> nn.Module:
    """
    Create a NEW vit_tiny_patch16_224 instance.

    Call this once per fold so training never continues from a previous fold.
    """
    model = timm.create_model(
        cfg.MODEL_NAME,
        pretrained=pretrained,
    )
    model.head = nn.Linear(model.head.in_features, num_classes)
    return model
