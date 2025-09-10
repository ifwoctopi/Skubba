from PIL import Image
import torch
from torchvision import models, transforms
import torch.nn as nn

# 1. Recreate the same model architecture
model = models.mobilenet_v2(pretrained=False)
num_ftrs = model.classifier[1].in_features
model.classifier[1] = nn.Linear(num_ftrs, 2)  # 2 classes

# 2. Load weights
model.load_state_dict(torch.load("skin_model_weights.pth"))
model.eval()

# 3. Define transforms
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

# 4. Class labels
labels = ["Acne", "Post-Inflammatory_hyperpigmentation"]

# 5. Load a test image
img = Image.open("scin-filter/cosmetic_dataset_split/val/Acne/2 (5)1.jpg")
input_tensor = transform(img).unsqueeze(0)  # add batch dimension

# 6. Run prediction
with torch.no_grad():
    outputs = model(input_tensor)
    _, predicted = torch.max(outputs, 1)

print("Prediction:", labels[predicted.item()])

