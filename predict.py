import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image

from models.vit_model import create_vit_model
from models.convnext_model import create_convnext_model

# -----------------------------
# EuroSAT Classes
# -----------------------------
CLASS_NAMES = [
    "AnnualCrop",
    "Forest",
    "HerbaceousVegetation",
    "Highway",
    "Industrial",
    "Pasture",
    "PermanentCrop",
    "Residential",
    "River",
    "SeaLake"
]

# -----------------------------
# Device
# -----------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -----------------------------
# Image Transform
# -----------------------------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# -----------------------------
# Prediction Function
# -----------------------------
def predict_image(image_path, model_type):

    # -------------------------
    # Load Model
    # -------------------------
    if model_type == "Vision Transformer":

        model = create_vit_model(10)

        model.load_state_dict(
            torch.load(
                "saved_models/vit_model.pth",
                map_location=device
            )
        )

    else:

        model = create_convnext_model(10)

        model.load_state_dict(
            torch.load(
                "saved_models/convnext_model.pth",
                map_location=device
            )
        )

    model.to(device)
    model.eval()

    # -------------------------
    # Load Image
    # -------------------------
    image = Image.open(image_path).convert("RGB")

    image = transform(image)

    image = image.unsqueeze(0)

    image = image.to(device)

    # -------------------------
    # Predict
    # -------------------------
    with torch.no_grad():

        outputs = model(image)

        probabilities = F.softmax(outputs, dim=1)

        confidence, predicted = torch.max(probabilities, 1)

    predicted_class = CLASS_NAMES[predicted.item()]

    confidence = confidence.item() * 100

    return predicted_class, confidence