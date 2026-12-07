import torch
import torch.nn as nn
from torchvision import models

# 1. Load pretrained ResNet-50
weights = models.ResNet50_Weights.DEFAULT
model = models.resnet50(weights=weights)

# 2. Freeze backbone layers (optional, for transfer learning)
for param in model.parameters():
    param.requires_grad = False

# 3. Replace the final fully connected layer
num_classes = 5  # Change to your number of classes
in_features = model.fc.in_features
model.fc = nn.Linear(in_features, num_classes)

# 4. Move to GPU if available
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)

# 5. Test forward pass (matches the 224x224 preprocessing from earlier)
dummy_input = torch.randn(8, 3, 224, 224).to(device)
output = model(dummy_input)
print("Output shape:", output.shape)  # torch.Size([8, 5])
