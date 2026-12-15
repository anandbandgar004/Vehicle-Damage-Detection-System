import axios from 'axios';

const API_URL = process.env.REACT_APP_API_URL || 'http://localhost:5000';

export async function uploadRC(file) {
  return sendImage('/api/rc/extract', file);
}

export async function verifyRC(file, identifiers) {
  const formData = new FormData();
  formData.append('rc_image', file);
  formData.append('vehicle_number', identifiers.vehicle_number);
  formData.append('chassis_number', identifiers.chassis_number);
  const response = await axios.post(
    `${API_URL}/api/rc/upload`,
    formData,
    { headers: { 'Content-Type': 'multipart/form-data' } }
  );
  return response.data;
}

async function sendImage(path, file) {
  const formData = new FormData();
  formData.append('rc_image', file);
  const response = await axios.post(
    `${API_URL}${path}`,
    formData,
    { headers: { 'Content-Type': 'multipart/form-data' } }
  );
  return response.data;
}
