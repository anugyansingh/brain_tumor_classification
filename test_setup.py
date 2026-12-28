import torch
import torchvision
import numpy as np
import matplotlib
import sklearn
import streamlit
from PIL import Image

print("PyTorch:", torch.__version__)
print("Torchvision:", torchvision.__version__)
print("NumPy:", np.__version__)

print("MPS available:", torch.backends.mps.is_available())

print("\nAll libraries imported successfully!")