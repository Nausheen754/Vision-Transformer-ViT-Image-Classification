import torch
import torch.nn as nn
import torch.optim as optim

from utils.dataset_loader import get_dataloaders
from utils.trainer import train_model
from utils.evaluator import evaluate_model
from models.vit_model import create_vit_model

# Dataset Path
dataset_path = "dataset/EuroSat/EuroSAT"

# Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("=" * 60)
print("Using Device :", device)
print("=" * 60)

# Load Dataset
train_loader, test_loader, class_names = get_dataloaders(dataset_path)

print("Classes:")
for i, name in enumerate(class_names):
    print(f"{i} -> {name}")

print(f"\nTotal Classes : {len(class_names)}")

# Create Model
model = create_vit_model(len(class_names))
model = model.to(device)

# Loss Function
criterion = nn.CrossEntropyLoss()

# Optimizer
optimizer = optim.Adam(
    model.parameters(),
    lr=0.0001
)

print("\nStarting Vision Transformer Training...\n")

# Train Model
train_model(
    model=model,
    train_loader=train_loader,
    criterion=criterion,
    optimizer=optimizer,
    device=device,
    epochs=5,
    model_name="vit_model"
)

print("\nEvaluating Vision Transformer...\n")

# Evaluate Model
evaluate_model(
    model=model,
    test_loader=test_loader,
    device=device,
    class_names=class_names,
    model_name="vit_model"
)