
import torch
import torch.nn as nn
import torch.optim as optim

from torch.utils.data import DataLoader, random_split, Subset
from torchvision import datasets, transforms
from pathlib import Path

from resnet_model import create_resnet_model


# 1. Select device
device = torch.device(
    "mps" if torch.backends.mps.is_available() else "cpu"
)

print("Using device:", device)


# 2. Locate raw dataset
BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_PATH = BASE_DIR / "dataset"

raw_folder = next(
    folder for folder in DATASET_PATH.rglob("Raw")
    if folder.is_dir()
)

print("Dataset found:", raw_folder)


# 3. Image transformations
train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])

val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])


# 4. Load dataset
train_dataset = datasets.ImageFolder(
    raw_folder,
    transform=train_transform
)

val_dataset = datasets.ImageFolder(
    raw_folder,
    transform=val_transform
)

class_names = train_dataset.classes

print("Classes:", class_names)
print("Total images:", len(train_dataset))


# 5. Split dataset
generator = torch.Generator().manual_seed(42)

split = random_split(
    range(len(train_dataset)),
    [
        int(0.8 * len(train_dataset)),
        len(train_dataset) - int(0.8 * len(train_dataset))
    ],
    generator=generator
)

train_data = Subset(train_dataset, split[0].indices)
val_data = Subset(val_dataset, split[1].indices)

train_loader = DataLoader(
    train_data,
    batch_size=16,
    shuffle=True,
    num_workers=0
)

val_loader = DataLoader(
    val_data,
    batch_size=16,
    shuffle=False,
    num_workers=0
)


# 6. Create ResNet18
model = create_resnet_model(num_classes=len(class_names))
model = model.to(device)

criterion = nn.CrossEntropyLoss()

optimizer = optim.Adam(
    model.fc.parameters(),
    lr=0.001
)


# 7. Train model
EPOCHS = 8
best_accuracy = 0.0

for epoch in range(EPOCHS):

    model.train()

    # Keep the pretrained feature extractor frozen
    for parameter in model.parameters():
        parameter.requires_grad = False

    for parameter in model.fc.parameters():
        parameter.requires_grad = True

    model.eval()
    model.fc.train()

    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in train_loader:

        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        running_loss += loss.item()

        predicted = outputs.argmax(dim=1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

    train_accuracy = 100 * correct / total


    # 8. Validation
    model.eval()

    val_correct = 0
    val_total = 0
    val_loss = 0.0

    with torch.no_grad():

        for images, labels in val_loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            val_loss += loss.item()

            predicted = outputs.argmax(dim=1)
            val_total += labels.size(0)
            val_correct += (predicted == labels).sum().item()

    val_accuracy = 100 * val_correct / val_total

    print(
        f"Epoch [{epoch + 1}/{EPOCHS}] "
        f"Train Loss: {running_loss / len(train_loader):.4f} "
        f"Train Accuracy: {train_accuracy:.2f}% "
        f"Val Loss: {val_loss / len(val_loader):.4f} "
        f"Val Accuracy: {val_accuracy:.2f}%"
    )


    # 9. Save best model
    if val_accuracy > best_accuracy:

        best_accuracy = val_accuracy

        model_path = BASE_DIR / "models" / "resnet18_best.pth"
        model_path.parent.mkdir(parents=True, exist_ok=True)

        torch.save({
            "model_state_dict": model.state_dict(),
            "class_names": class_names,
            "val_accuracy": best_accuracy
        }, model_path)

        print("Best ResNet18 model saved!")


print("\nTraining completed!")
print(f"Best validation accuracy: {best_accuracy:.2f}%")
