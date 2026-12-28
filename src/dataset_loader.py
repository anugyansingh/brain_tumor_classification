
from pathlib import Path
import torch
from torch.utils.data import DataLoader, random_split, Subset
from torchvision import datasets, transforms

# Find raw dataset folder
DATASET_PATH = Path("dataset")

raw_folder = next(
    folder for folder in DATASET_PATH.rglob("Raw")
    if folder.is_dir()
)

# Training transformations
train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.5, 0.5, 0.5],
        [0.5, 0.5, 0.5]
    )
])

# Validation transformations: no random augmentation
val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.5, 0.5, 0.5],
        [0.5, 0.5, 0.5]
    )
])

# Load the same images with separate transformations
train_full = datasets.ImageFolder(
    str(raw_folder),
    transform=train_transform
)

val_full = datasets.ImageFolder(
    str(raw_folder),
    transform=val_transform
)

# Reproducible 80/20 split
generator = torch.Generator().manual_seed(42)

train_size = int(0.8 * len(train_full))
val_size = len(train_full) - train_size

train_subset, val_subset = random_split(
    range(len(train_full)),
    [train_size, val_size],
    generator=generator
)

train_dataset = Subset(train_full, train_subset.indices)
val_dataset = Subset(val_full, val_subset.indices)

# Data loaders
train_loader = DataLoader(
    train_dataset,
    batch_size=16,
    shuffle=True,
    num_workers=0
)

val_loader = DataLoader(
    val_dataset,
    batch_size=16,
    shuffle=False,
    num_workers=0
)

class_names = train_full.classes

print("Classes:", class_names)
print("Training images:", len(train_dataset))
print("Validation images:", len(val_dataset))
print("Data loaders ready!")
