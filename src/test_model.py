
import torch
from model import BrainTumorCNN

# Create model
model = BrainTumorCNN(num_classes=4)

# Create a sample MRI image tensor
sample_input = torch.randn(1, 3, 224, 224)

# Test the model
output = model(sample_input)

print("Input shape:", sample_input.shape)
print("Output shape:", output.shape)

print("CNN model working successfully!")
