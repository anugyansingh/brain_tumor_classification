
import torch
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from torch.utils.data import DataLoader, random_split, Subset
from torchvision import datasets, transforms
from sklearn.metrics import classification_report, confusion_matrix

from resnet_model import create_resnet_model


# Device
device = torch.device(
    "mps" if torch.backends.mps.is_available() else "cpu"
)

BASE_DIR = Path(__file__).resolve().parent.parent

# Find raw dataset
DATASET_PATH = BASE_DIR / "dataset"

raw_folder = next(
    folder for folder in DATASET_PATH.rglob("Raw")
    if folder.is_dir()
)

# Validation preprocessing
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])

dataset = datasets.ImageFolder(
    raw_folder,
    transform=transform
)

class_names = dataset.classes

# Recreate the same validation split
generator = torch.Generator().manual_seed(42)

split = random_split(
    range(len(dataset)),
    [
        int(0.8 * len(dataset)),
        len(dataset) - int(0.8 * len(dataset))
    ],
    generator=generator
)

val_data = Subset(dataset, split[1].indices)

val_loader = DataLoader(
    val_data,
    batch_size=16,
    shuffle=False,
    num_workers=0
)

# Load best ResNet18 checkpoint
checkpoint_path = BASE_DIR / "models" / "resnet18_best.pth"

checkpoint = torch.load(
    checkpoint_path,
    map_location=device,
    weights_only=True
)

model = create_resnet_model(num_classes=len(class_names))
model.load_state_dict(checkpoint["model_state_dict"])
model = model.to(device)
model.eval()

# Evaluate
all_predictions = []
all_labels = []

with torch.no_grad():
    for images, labels in val_loader:

        images = images.to(device)

        outputs = model(images)
        predictions = outputs.argmax(dim=1).cpu()

        all_predictions.extend(predictions.tolist())
        all_labels.extend(labels.tolist())

# Results
print("\nResNet18 Validation Accuracy:")
accuracy = sum(
    p == t for p, t in zip(all_predictions, all_labels)
) / len(all_labels) * 100

print(f"{accuracy:.2f}%")

print("\nClassification Report:\n")

print(classification_report(
    all_labels,
    all_predictions,
    target_names=class_names,
    zero_division=0
))

# Confusion matrix
cm = confusion_matrix(
    all_labels,
    all_predictions
)

plt.figure(figsize=(8, 6))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=class_names,
    yticklabels=class_names
)

plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")
plt.title("ResNet18 Confusion Matrix")

plt.tight_layout()

results_dir = BASE_DIR / "results"
results_dir.mkdir(exist_ok=True)

plt.savefig(
    results_dir / "resnet18_confusion_matrix.png"
)

plt.show()

print("\nConfusion matrix saved successfully!")
