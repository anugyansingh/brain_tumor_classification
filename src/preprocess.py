
from pathlib import Path
from PIL import Image
from torchvision import transforms

# Image preprocessing settings
IMAGE_SIZE = 224

# Resize and convert images to tensors
preprocess = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.5, 0.5, 0.5],
        std=[0.5, 0.5, 0.5]
    )
])

print("Image preprocessing pipeline created!")

# Test with one image from the raw dataset
dataset_path = Path("dataset")

image_files = list(dataset_path.rglob("512Glioma/*"))

valid_extensions = {".jpg", ".jpeg", ".png", ".bmp"}

image_files = [
    file for file in image_files
    if file.suffix.lower() in valid_extensions
]

if image_files:
    image = Image.open(image_files[0]).convert("RGB")

    tensor = preprocess(image)

    print("Original image size:", image.size)
    print("Processed tensor shape:", tensor.shape)
    print("Preprocessing successful!")
else:
    print("No image found. Check the dataset path.")
