
import torch
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

from model import BrainTumorCNN
from dataset_loader import val_loader, class_names

# Select hardware
if torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")

print("Evaluation device:", device)

# Load saved model
model = BrainTumorCNN(num_classes=4)

checkpoint = torch.load(
    "models/best_model.pth",
    map_location="cpu",
    weights_only=True
)

model.load_state_dict(checkpoint["model_state_dict"])
model = model.to(device)
model.eval()

print("Saved model loaded successfully!")

# Collect predictions
actual_labels = []
predicted_labels = []

with torch.no_grad():

    for images, labels in val_loader:

        images = images.to(device)

        outputs = model(images)

        predictions = torch.argmax(outputs, dim=1)

        actual_labels.extend(labels.numpy())
        predicted_labels.extend(
            predictions.cpu().numpy()
        )

# Calculate accuracy
accuracy = accuracy_score(
    actual_labels,
    predicted_labels
)

print("\nValidation Accuracy:", round(accuracy * 100, 2), "%")

# Classification report
print("\nClassification Report:\n")

report = classification_report(
    actual_labels,
    predicted_labels,
    labels=list(range(len(class_names))),
    target_names=class_names,
    zero_division=0
)

print(report)

# Confusion matrix
cm = confusion_matrix(
    actual_labels,
    predicted_labels,
    labels=list(range(len(class_names)))
)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=class_names
)

display.plot(cmap="Blues", xticks_rotation=45)

plt.title("Brain MRI Classification Confusion Matrix")
plt.tight_layout()

plt.savefig(
    "results/confusion_matrix.png",
    dpi=300
)

plt.show()

print("\nConfusion matrix saved successfully!")
print("Evaluation completed!")
