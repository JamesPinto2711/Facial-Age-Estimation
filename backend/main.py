import io
import base64
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List

import torch
from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
from ultralytics import YOLO

from model import get_age_model
from utils import detect_and_crop_face, common_transform

# Initialize global model holders
yolo_model = None
age_model = None
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

@asynccontextmanager
async def lifespan(app: FastAPI):
    global yolo_model, age_model, device
    print(f"Using device: {device}")
    
    # Load YOLOv8 Face model
    yolo_path = Path(__file__).resolve().parent.parent / "face_detection" / "yolov8n-face.pt"
    if not yolo_path.exists():
        raise FileNotFoundError(f"YOLOv8 face model not found at {yolo_path}")
    yolo_model = YOLO(str(yolo_path))
    yolo_model.to(device)
    
    # Load InceptionNeXt age estimation model
    age_model_path = Path(__file__).resolve().parent.parent / "InceptionNeXt" / "best_model.pth"
    if not age_model_path.exists():
        raise FileNotFoundError(f"Age estimation model not found at {age_model_path}")
    age_model = get_age_model(age_model_path, device)
    
    print("Models loaded successfully.")
    yield
    # Clean up models if necessary
    yolo_model = None
    age_model = None

app = FastAPI(lifespan=lifespan)

# Enable CORS for frontend development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/health")
def health():
    return {
        "status": "ok",
        "device": str(device),
        "face_detector_loaded": yolo_model is not None,
        "age_model_loaded": age_model is not None
    }

@app.post("/predict-age")
async def predict_age(image: UploadFile = File(...)):
    if yolo_model is None or age_model is None:
        return {
            "success": False,
            "message": "Models are not fully loaded."
        }
        
    try:
        # Read uploaded image bytes
        image_bytes = await image.read()
        pil_image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    except Exception:
        return {
            "success": False,
            "message": "Invalid image."
        }

    # Run YOLO face detection and crop the largest face
    cropped_face, _ = detect_and_crop_face(pil_image, yolo_model)
    if cropped_face is None:
        return {
            "success": False,
            "message": "No face detected. Please try again."
        }
        
    # Convert cropped face to base64 for frontend preview
    buffered = io.BytesIO()
    cropped_face.save(buffered, format="JPEG")
    base64_face = base64.b64encode(buffered.getvalue()).decode("utf-8")
    base64_str = f"data:image/jpeg;base64,{base64_face}"
    
    # Preprocess the cropped face image exactly like training (Resize, ToTensor, Normalize)
    tensor_img = common_transform(cropped_face).unsqueeze(0).to(device)
    
    # Age prediction inference
    with torch.no_grad():
        output = age_model(tensor_img)
        raw_age = float(output.item())
        
    # Round to nearest integer, clamp < 0 to 0
    predicted_age = int(round(raw_age))
    if predicted_age < 0:
        predicted_age = 0
        
    # Access logic: >= 15 is access granted, < 15 is access restricted
    access_granted = predicted_age >= 15
    
    return {
        "success": True,
        "predicted_age": predicted_age,
        "raw_age": round(raw_age, 2),
        "access_granted": access_granted,
        "cropped_face": base64_str
    }

@app.post("/predict-age-multiple")
async def predict_age_multiple(images: List[UploadFile] = File(...)):
    if yolo_model is None or age_model is None:
        return {
            "success": False,
            "message": "Models are not fully loaded."
        }

    raw_predictions = []
    frame_results = [None, None, None]

    for i, image in enumerate(images):
        if i >= 3:
            break
        try:
            image_bytes = await image.read()
            pil_image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
            
            # Run YOLO face detection and crop the largest face
            cropped_face, _ = detect_and_crop_face(pil_image, yolo_model)
            if cropped_face is not None:
                # Convert cropped face to base64 for frontend preview
                buffered = io.BytesIO()
                cropped_face.save(buffered, format="JPEG")
                base64_face = base64.b64encode(buffered.getvalue()).decode("utf-8")
                base64_str = f"data:image/jpeg;base64,{base64_face}"
                
                # Preprocess the cropped face image exactly like training (Resize, ToTensor, Normalize)
                tensor_img = common_transform(cropped_face).unsqueeze(0).to(device)
                
                # Age prediction inference
                with torch.no_grad():
                    output = age_model(tensor_img)
                    raw_age = float(output.item())
                
                raw_predictions.append({
                    "raw_age": raw_age,
                    "cropped_face": base64_str
                })
                frame_results[i] = raw_age
            else:
                frame_results[i] = "Failed"
        except Exception:
            frame_results[i] = "Failed"

    print("\nIndividual predictions:")
    for idx, res in enumerate(frame_results):
        if isinstance(res, float):
            print(f"Frame{idx+1} = {res:.2f}")
        else:
            print(f"Frame{idx+1} = Failed")

    successful_count = len(raw_predictions)
    if successful_count < 2:
        print("Median prediction = Failed")
        print("Displayed age = Failed\n")
        return {
            "success": False,
            "message": "No face detected. Please scan again."
        }

    # Use the MEDIAN of the raw predictions as the final prediction.
    raw_predictions.sort(key=lambda x: x["raw_age"])
    if successful_count == 3:
        median_raw = raw_predictions[1]["raw_age"]
        selected_cropped_face = raw_predictions[1]["cropped_face"]
    else: # successful_count == 2
        median_raw = (raw_predictions[0]["raw_age"] + raw_predictions[1]["raw_age"]) / 2.0
        selected_cropped_face = raw_predictions[1]["cropped_face"]

    # Round only the final median prediction
    predicted_age = int(round(median_raw))
    if predicted_age < 0:
        predicted_age = 0

    print(f"Median prediction = {median_raw:.2f}")
    print(f"Displayed age = {predicted_age}\n")

    access_granted = predicted_age >= 15

    return {
        "success": True,
        "predicted_age": predicted_age,
        "raw_age": round(median_raw, 2),
        "access_granted": access_granted,
        "cropped_face": selected_cropped_face
    }

