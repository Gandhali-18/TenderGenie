
import torch
import torch.nn as nn
from fastapi import FastAPI, UploadFile, File, HTTPException
from PIL import Image, UnidentifiedImageError
from contextlib import asynccontextmanager
import io
import os

# 1. Define CNN model
class CNN(nn.Module):

    def __init__(self):
        super().__init__()

        self.conv = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(16 * 14 * 14, 10)
        )

    def forward(self, x):
        x = self.conv(x)
        x = self.fc(x)
        return x


# 2. FashionMNIST class labels
labels = [
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot"
]


# 3. Load model once at startup
@asynccontextmanager
async def lifespan(app: FastAPI):

    print("Loading CNN model...")

    model = CNN()

    model_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "Task 2",
        "best_model.pth"
    )

    print("Model path:", model_path)

    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Model file not found: {model_path}"
        )

    model.load_state_dict(
        torch.load(
            model_path,
            map_location="cpu",
            weights_only=True
        )
    )

    model.eval()

    # Store model in FastAPI application state
    app.state.model = model

    print("Model loaded successfully!")

    yield

    print("Application shutting down...")


# 4. Create FastAPI application with lifespan
app = FastAPI(lifespan=lifespan)


# 5. POST prediction endpoint
@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    # Check whether uploaded file is an image
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=400,
            detail="File must be an image"
        )

    try:
        # Read uploaded image
        image_data = await file.read()

        # Convert to grayscale and resize
        image = Image.open(
            io.BytesIO(image_data)
        ).convert("L")

        image = image.resize((28, 28))

    except (UnidentifiedImageError, OSError, ValueError):
        raise HTTPException(
            status_code=400,
            detail="Invalid image file"
        )

    # Convert image into tensor
    image_tensor = torch.tensor(
        list(image.getdata()),
        dtype=torch.float32
    ).reshape(1, 1, 28, 28) / 255.0

    # Predict image
    with torch.inference_mode():

        output = app.state.model(image_tensor)

        probabilities = torch.softmax(output, dim=1)

        confidence, predicted = torch.max(
            probabilities,
            dim=1
        )

    # Return prediction
    return {
        "label": labels[predicted.item()],
        "confidence": round(confidence.item(), 4)
    }
