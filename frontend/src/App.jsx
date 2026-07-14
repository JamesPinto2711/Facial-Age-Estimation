import React, { useState, useEffect, useRef } from 'react';
import { checkHealth, predictAgeMultiple } from './api';

export default function App() {
  const [stream, setStream] = useState(null);
  const [countdown, setCountdown] = useState(5);
  const [isCapturing, setIsCapturing] = useState(false);
  const [isLoading, setIsLoading] = useState(false);
  const [capturedImage, setCapturedImage] = useState(null);
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);
  const [backendReady, setBackendReady] = useState(false);

  const videoRef = useRef(null);
  const countdownIntervalRef = useRef(null);

  // Initialize and check backend health on mount
  useEffect(() => {
    async function init() {
      try {
        await checkHealth();
        setBackendReady(true);
        startWebcam();
      } catch (err) {
        setError({
          title: "Server Error",
          message: "Unable to connect to server. Please ensure the backend is running."
        });
      }
    }
    init();

    return () => {
      stopWebcam();
      clearInterval(countdownIntervalRef.current);
    };
  }, []);

  // Web camera controls
  const startWebcam = async () => {
    setError(null);
    setResult(null);
    setCapturedImage(null);
    setCountdown(5);
    setIsCapturing(true);

    try {
      const mediaStream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: 'user', width: { ideal: 1280 }, height: { ideal: 720 } }
      });
      setStream(mediaStream);
      if (videoRef.current) {
        videoRef.current.srcObject = mediaStream;
      }

      // Start countdown
      clearInterval(countdownIntervalRef.current);
      let count = 5;
      countdownIntervalRef.current = setInterval(() => {
        count -= 1;
        setCountdown(count);
        if (count === 0) {
          clearInterval(countdownIntervalRef.current);
          captureImage(mediaStream);
        }
      }, 1000);

    } catch (err) {
      console.error(err);
      setError({
        title: "Camera Permission Denied",
        message: "Camera permission denied. Please allow camera access and try again."
      });
      setIsCapturing(false);
    }
  };

  const stopWebcam = (activeStream = stream) => {
    if (activeStream) {
      activeStream.getTracks().forEach(track => track.stop());
      setStream(null);
    }
  };

  const captureImage = async (activeStream) => {
    if (!videoRef.current) return;

    const video = videoRef.current;

    const captureFrame = () => {
      const canvas = document.createElement('canvas');
      canvas.width = video.videoWidth;
      canvas.height = video.videoHeight;
      const ctx = canvas.getContext('2d');
      
      // Draw mirrored image on canvas to match video preview
      ctx.translate(canvas.width, 0);
      ctx.scale(-1, 1);
      ctx.drawImage(video, 0, 0, canvas.width, canvas.height);

      const dataUrl = canvas.toDataURL('image/jpeg');
      
      return new Promise((resolve) => {
        canvas.toBlob((blob) => {
          resolve({ blob, dataUrl });
        }, 'image/jpeg');
      });
    };

    const wait = (ms) => new Promise(resolve => setTimeout(resolve, ms));

    try {
      // Capture Frame 1
      const frame1 = await captureFrame();
      setCapturedImage(frame1.dataUrl);

      await wait(350);

      // Capture Frame 2
      const frame2 = await captureFrame();

      await wait(350);

      // Capture Frame 3
      const frame3 = await captureFrame();

      // Stop tracks immediately
      stopWebcam(activeStream);
      setIsCapturing(false);

      // Send to backend
      sendImagesToBackend([frame1.blob, frame2.blob, frame3.blob]);
    } catch (err) {
      console.error(err);
      setError({
        title: "Capture Error",
        message: "An error occurred during image capture."
      });
      stopWebcam(activeStream);
      setIsCapturing(false);
    }
  };

  const sendImagesToBackend = async (imageBlobs) => {
    setIsLoading(true);
    setError(null);
    try {
      const response = await predictAgeMultiple(imageBlobs);
      if (response.success) {
        setResult(response);
      } else {
        setError({
          title: "Detection Failed",
          message: response.message || "No face detected. Please position your face clearly and scan again."
        });
      }
    } catch (err) {
      setError({
        title: "Server Connection Lost",
        message: "Unable to connect to server."
      });
    } finally {
      setIsLoading(false);
    }
  };

  const handleScanAgain = () => {
    startWebcam();
  };

  return (
    <div className="app-container">
      <header className="header">
        <h1 className="title">Facial Age Estimation</h1>
        <p className="subtitle">AI-powered face detection and age verification</p>
      </header>

      {/* Main card */}
      <div className="card">
        {/* Error State */}
        {error && (
          <div className="error-container">
            <div className="error-title">{error.title}</div>
            <div className="error-desc">{error.message}</div>
            <button className="btn" onClick={handleScanAgain} style={{ marginTop: '1.5rem' }}>
              Scan Again
            </button>
          </div>
        )}

        {/* Live Camera Capture view */}
        {isCapturing && !error && (
          <div style={{ width: '100%', display: 'flex', flexDirection: 'column', alignItems: 'center' }}>
            <div className="webcam-container">
              <video
                ref={videoRef}
                autoPlay
                playsInline
                muted
                className="webcam-feed"
              />
              <div className="scan-line"></div>
              <div className="scan-overlay">
                <div className="countdown-number">{countdown}</div>
                <div className="countdown-label">Capturing in</div>
              </div>
            </div>
          </div>
        )}

        {/* Loading Spinner */}
        {isLoading && (
          <div className="spinner-container">
            <div className="spinner"></div>
            <div className="loading-text">Analyzing facial features...</div>
          </div>
        )}

        {/* Result Screen */}
        {result && !isLoading && !error && (
          <div className="results-grid">
            <div className="image-preview-card">
              <h3>Captured Image</h3>
              <img src={capturedImage} alt="Captured face" className="preview-img" />
            </div>

            <div className="image-preview-card">
              <h3>Detected Face</h3>
              <img src={result.cropped_face} alt="Cropped face" className="preview-img" />
            </div>

            <div className="result-info">
              <div className="age-display">
                <div className="age-label">Estimated Age</div>
                <div className="age-val">{result.predicted_age} Years</div>
              </div>
              
              <div className={`badge ${result.access_granted ? 'granted' : 'restricted'}`}>
                {result.access_granted ? '✅ ACCESS GRANTED' : '❌ ACCESS RESTRICTED'}
              </div>

              <button className="btn" onClick={handleScanAgain}>
                Scan Again
              </button>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
