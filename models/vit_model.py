import timm
import torch.nn as nn


def create_vit_model(num_classes):
    """
    Create Vision Transformer Tiny model
    """

    # Load pretrained ViT Tiny
    model = timm.create_model(
        "vit_tiny_patch16_224",
        pretrained=True
    )

    # Replace the classifier
    model.head = nn.Linear(
        model.head.in_features,
        num_classes
    )

    return model