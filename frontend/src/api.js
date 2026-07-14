const API_BASE_URL = 'http://localhost:8000';

export async function checkHealth() {
  try {
    const response = await fetch(`${API_BASE_URL}/health`);
    if (!response.ok) {
      throw new Error(`HTTP error! status: ${response.status}`);
    }
    return await response.json();
  } catch (error) {
    console.error('Error fetching health status:', error);
    throw error;
  }
}

export async function predictAge(imageBlob) {
  const formData = new FormData();
  formData.append('image', imageBlob, 'capture.jpg');

  const response = await fetch(`${API_BASE_URL}/predict-age`, {
    method: 'POST',
    body: formData,
  });

  if (!response.ok) {
    throw new Error(`HTTP error! status: ${response.status}`);
  }

  return await response.json();
}

export async function predictAgeMultiple(imageBlobs) {
  const formData = new FormData();
  imageBlobs.forEach((blob, index) => {
    formData.append('images', blob, `frame_${index + 1}.jpg`);
  });

  const response = await fetch(`${API_BASE_URL}/predict-age-multiple`, {
    method: 'POST',
    body: formData,
  });

  if (!response.ok) {
    throw new Error(`HTTP error! status: ${response.status}`);
  }

  return await response.json();
}

