
import torch
from resnet_model import create_resnet_model

device = torch.device(
    "mps" if torch.backends.mps.is_available() else "cpu"
)

model = create_resnet_model(num_classes=4)
model = model.to(device)

dummy_input = torch.randn(
    1, 3, 224, 224
).to(device)

output = model(dummy_input)

print("Model loaded successfully!")
print("Device:", device)
print("Output shape:", output.shape)
