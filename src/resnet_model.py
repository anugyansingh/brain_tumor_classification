
import torch.nn as nn
from torchvision import models


def create_resnet_model(num_classes=4):

    # Load pretrained ResNet18
    model = models.resnet18(
        weights=models.ResNet18_Weights.DEFAULT
    )

    # Freeze existing feature extraction layers
    for parameter in model.parameters():
        parameter.requires_grad = False

    # Replace final classification layer
    input_features = model.fc.in_features

    model.fc = nn.Linear(
        input_features,
        num_classes
    )

    return model

