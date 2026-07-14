# Facial Age Estimation Application

A full-stack, real-time Facial Age Estimation and Access Control web application built with a FastAPI backend and a React (Vite) frontend.

### Implementation Summary:

- **Backend**: Set up a FastAPI server loading both the YOLOv8 face detector (`yolov8n-face.pt`) and the InceptionNeXt age estimation model (`best_model.pth`) during startup. Single images can be analyzed via `/predict-age`, and multi-frame inputs are processed via `/predict-age-multiple` (capturing three frames, estimating ages, and computing the median).
- **Frontend**: A React application (built on Vite) featuring a glassmorphic user interface. It auto-requests camera permissions, displays a 5-second countdown scan overlay, auto-captures three frames spaced 350 ms apart, and hits the FastAPI `/predict-age-multiple` endpoint. It showcases the original photo alongside the cropped face, estimated age, and access status (`ACCESS GRANTED` for ages 15+ and `ACCESS RESTRICTED` otherwise).

## Project Architecture & Tech Stack

- **Backend**: FastAPI, PyTorch, `timm` (InceptionNeXt tiny model head customized for age regression), `ultralytics` (YOLOv8 face detection).
- **Frontend**: React (Vite), HTML5 Webcam API, custom glassmorphic CSS styling.

---

## Stable Prediction Pipeline (Multi-Frame Capture)

To improve prediction stability, the application uses a multi-frame age estimation pipeline:

1. **Auto-Capture Sequence**: After the 5-second countdown, the frontend captures **three separate frames** spaced approximately **350 ms** apart.
2. **Backend Processing (`/predict-age-multiple`)**:
   - The backend runs YOLOv8 Face detection on each frame.
   - For each detected face, it crops, transforms, and runs InceptionNeXt inference.
   - It collects predictions from each frame and computes the **median** of all successful predictions.
   - If one frame fails (no face detected), the backend falls back to using the remaining frames. A minimum of **two successful frames** is required to return a prediction. If fewer than two succeed, the endpoint returns a `"No face detected. Please scan again."` error.
3. **Logging**: The backend prints the prediction results in the console:
   ```text
   Individual predictions:
   Frame1 = xx.xx
   Frame2 = xx.xx
   Frame3 = xx.xx
   Median prediction = xx.xx
   Displayed age = xx
   ```

---

## Getting Started

### 1. Run the Backend

```bash
cd backend
pip install -r requirements.txt
uvicorn main:app --reload
```

The server runs by default on `http://127.0.0.1:8000`.

### 2. Run the Frontend

```bash
cd frontend
npm install
npm run dev
```

The client will be running on `http://localhost:5173`. Open it in your browser.

---

## Access Logic

- **Access Granted**: If estimated age $\ge 15$.
- **Access Restricted**: If estimated age $< 15$.
