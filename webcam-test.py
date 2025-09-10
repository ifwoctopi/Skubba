import cv2
import torch
import torchvision.transforms as transforms
from torchvision import models
from torch import nn
import torch.nn.functional as F

# ---------------------------
# 1. Load trained model
# ---------------------------
num_classes = 2  # update if you changed
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = models.mobilenet_v2(weights=None)
model.classifier[1] = nn.Linear(model.last_channel, num_classes)
model.load_state_dict(torch.load("skin_model_weights.pth", map_location=device))
model.to(device)
model.eval()

# ---------------------------
# 2. Define preprocessing
# ---------------------------
transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])


# ---------------------------
# 3. Open webcam
# ---------------------------
cap = cv2.VideoCapture(0)

class_names = ["Acne", "Hyperpigmentation"]  # update with your two classes

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Preprocess frame
    img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    input_tensor = transform(img).unsqueeze(0).to(device)

    # Prediction
    with torch.no_grad():
        outputs = model(input_tensor)
        _, preds = torch.max(outputs, 1)
        # outputs = model(input_tensor)  # shape [batch_size, num_classes]
        probs = F.softmax(outputs, dim=1)  # now values are between 0 and 1
        confidence, pred_index = torch.max(probs, dim=1)
        threshold = 0.9

        if confidence.item() < threshold:
            label = "unsure"
        else:
            label = class_names[pred_index.item()]
    # Display result
    cv2.putText(frame, f"Prediction: {label}", (10, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.imshow("Skin Condition Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
