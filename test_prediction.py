
import torch
from PIL import Image
from torchvision import transforms
from pathlib import Path
from src.model import BrainTumorCNN

device = torch.device(
    "mps" if torch.backends.mps.is_available() else "cpu"
)

checkpoint = torch.load(
    "models/best_model.pth",
    map_location=device,
    weights_only=True
)

class_names = checkpoint["class_names"]

model = BrainTumorCNN(4).to(device)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.5, 0.5, 0.5],
        [0.5, 0.5, 0.5]
    )
])

# Enter the path to an actual MRI image here
image_path = input("Enter MRI image path: ").strip().strip("'").strip('"')
image = Image.open(image_path).convert("RGB")
image_tensor = transform(image).unsqueeze(0).to(device)

with torch.no_grad():
    outputs = model(image_tensor)
    probabilities = torch.softmax(outputs, dim=1)

print("\nPrediction probabilities:")

for name, probability in zip(class_names, probabilities[0]):
    print(f"{name}: {probability.item() * 100:.2f}%")

predicted = probabilities.argmax(dim=1).item()

print("\nPredicted class:", class_names[predicted])
