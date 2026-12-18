from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split, Subset
import random


def get_dataloaders(dataset_path, batch_size=16):

    # Image preprocessing
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    # Load complete dataset
    dataset = datasets.ImageFolder(
        root=dataset_path,
        transform=transform
    )

    # ---------------------------------------
    # Use 1000 images for training/testing
    # ---------------------------------------
    subset_size = 1000

    random.seed(42)
    indices = random.sample(range(len(dataset)), subset_size)

    subset_dataset = Subset(dataset, indices)

    # 80% Train, 20% Test
    train_size = int(0.8 * len(subset_dataset))
    test_size = len(subset_dataset) - train_size

    train_dataset, test_dataset = random_split(
        subset_dataset,
        [train_size, test_size]
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=16,
        shuffle=True,
        num_workers=0
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=16,
        shuffle=False,
        num_workers=0
    )

    return train_loader, test_loader, dataset.classes