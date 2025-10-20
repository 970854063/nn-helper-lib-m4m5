# api/serve.py
"""
Simple FastAPI service for MNIST classifier.
Loads cnn_model.pth and returns predicted class for an uploaded image.
"""

from fastapi import FastAPI, UploadFile, File
from PIL import Image
import torch
import torchvision.transforms as T
from helper_lib import get_model, load_model

app = FastAPI(title="MNIST Classifier API")

# MNIST classes: 0..9
CLASS_NAMES = [str(i) for i in range(10)]

# Load trained model (from train_cnn.py --use_mnist)
model = get_model("cnn", num_classes=len(CLASS_NAMES), in_channels=1)
model = load_model(model, "cnn_model.pth")
model.eval()

# Preprocessing must match training
transform = T.Compose([
    T.Grayscale(num_output_channels=1),
    T.Resize((28, 28)),
    T.ToTensor(),
    T.Normalize(mean=[0.1307], std=[0.3081]),
])

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    img = Image.open(file.file).convert("RGB")
    x = transform(img).unsqueeze(0)
    with torch.no_grad():
        logits = model(x)
        idx = logits.argmax(1).item()
    return {"predicted_index": idx, "predicted_class": CLASS_NAMES[idx]}
