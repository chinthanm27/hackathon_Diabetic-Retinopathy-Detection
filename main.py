from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from PIL import Image
import numpy as np
import tensorflow as tf
import io
from pymongo import MongoClient
import os

app = FastAPI()

# Allow CORS for frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# MongoDB setup (update URI as needed)
MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017/")
client = MongoClient(MONGO_URI)
db = client["drd_db"]
predictions = db["predictions"]


# Load DR model
MODEL_PATH = "../ml_model/model.h5"
model = tf.keras.models.load_model(MODEL_PATH)

# Load retina detector model
RETINA_DETECTOR_PATH = "../ml_model/retina_detector.h5"
retina_detector = tf.keras.models.load_model(RETINA_DETECTOR_PATH)

def is_retina_image(image: Image.Image) -> bool:
    arr = np.array(image.resize((224, 224))) / 255.0
    arr = np.expand_dims(arr, axis=0)
    pred = retina_detector.predict(arr)[0][0]
    return pred > 0.5  # Adjust threshold as needed

class PredictionResult(BaseModel):
    prediction: str
    confidence: float


def is_retina_like(image: Image.Image) -> bool:
    # Simple check: retina images are usually round/circular with dark corners
    arr = np.array(image.resize((224, 224)))
    h, w, _ = arr.shape
    # Check if corners are much darker than center
    center = arr[h//2-20:h//2+20, w//2-20:w//2+20].mean()
    corners = np.mean([
        arr[0:20, 0:20].mean(),
        arr[0:20, -20:].mean(),
        arr[-20:, 0:20].mean(),
        arr[-20:, -20:].mean()
    ])
    # If corners are much darker than center, likely a retina image
    return (center - corners) > 30

@app.post("/predict", response_model=PredictionResult)
async def predict(file: UploadFile = File(...)):
    print("/predict endpoint called")
    image_bytes = await file.read()
    print("Image bytes read")
    image = Image.open(io.BytesIO(image_bytes)).convert('RGB')
    print("Image opened and converted to RGB")
    if not is_retina_image(image):
        print("Not a retina image")
        return {"prediction": "Not a retina image. Please upload a valid retina image.", "confidence": 0.0}
    print("Image passed retina check")
    image = image.resize((224, 224))
    arr = np.array(image) / 255.0
    arr = np.expand_dims(arr, axis=0)
    print("Image preprocessed for model")
    preds = model.predict(arr)[0]
    print("Prediction made")
    pred_class = int(np.argmax(preds))
    confidence = float(np.max(preds))
    # Map class index to label (customize as needed)
    class_map = {0: "No DR", 1: "Mild", 2: "Moderate", 3: "Severe", 4: "Proliferative DR"}
    result = {
        "prediction": class_map.get(pred_class, "Unknown"),
        "confidence": confidence
    }
    print(f"Result: {result}")
    # Log to MongoDB
    predictions.insert_one({"filename": file.filename, **result})
    print("Logged to MongoDB")
    return result
