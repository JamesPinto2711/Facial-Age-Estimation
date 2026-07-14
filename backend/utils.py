import torch
from torchvision import transforms
from PIL import Image
import numpy as np
from ultralytics import YOLO
from typing import Tuple, Optional

# Preprocessing matching train.py
common_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

def detect_and_crop_face(image: Image.Image, yolo_model: YOLO) -> Tuple[Optional[Image.Image], Optional[Tuple[int, int, int, int]]]:
    """
    Detects faces in the image using YOLOv8-face.
    If multiple faces exist, chooses the largest one by bounding box area.
    Crops the face with small padding (e.g. 15% of width/height) and clamps to image dimensions.
    Returns the cropped face image and the coordinates (xmin, ymin, xmax, ymax), or (None, None) if no face detected.
    """
    # Convert PIL Image to RGB/numpy if needed for YOLO
    img_rgb = image.convert("RGB")
    
    # Run inference
    results = yolo_model(img_rgb, verbose=False)
    boxes = results[0].boxes
    
    if len(boxes) == 0:
        return None, None
    
    best_box = None
    max_area = -1
    
    # Find the largest bounding box
    for box in boxes:
        # xyxy coords
        coords = box.xyxy[0].tolist()
        xmin, ymin, xmax, ymax = map(int, coords)
        area = (xmax - xmin) * (ymax - ymin)
        if area > max_area:
            max_area = area
            best_box = (xmin, ymin, xmax, ymax)
            
    if best_box is None:
        return None, None
        
    # Crop with padding
    xmin, ymin, xmax, ymax = best_box
    w = xmax - xmin
    h = ymax - ymin
    
    # Calculate padding (15% of width and height)
    padding_x = w * 0.15
    padding_y = h * 0.15
    
    img_w, img_h = img_rgb.size
    
    # Expanded box
    xmin_pad = int(max(0, xmin - padding_x))
    ymin_pad = int(max(0, ymin - padding_y))
    xmax_pad = int(min(img_w, xmax + padding_x))
    ymax_pad = int(min(img_h, ymax + padding_y))
    
    cropped_face = img_rgb.crop((xmin_pad, ymin_pad, xmax_pad, ymax_pad))
    
    # Save cropped_face.jpg for debugging
    try:
        cropped_face.save("cropped_face.jpg")
    except Exception as e:
        print(f"Error saving cropped_face.jpg: {e}")

    # Print bounding box information and padding values
    print(f"Original bounding box: x1={xmin}, y1={ymin}, x2={xmax}, y2={ymax}")
    print(f"Expanded bounding box: x1={xmin_pad}, y1={ymin_pad}, x2={xmax_pad}, y2={ymax_pad}")
    print(f"Padding values: padding_x={padding_x}, padding_y={padding_y}")
    
    return cropped_face, (xmin_pad, ymin_pad, xmax_pad, ymax_pad)

