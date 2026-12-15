import fs from 'fs';
import axios from 'axios';
import FormData from 'form-data';
import 'dotenv/config';

const AI_SERVICE_URL = process.env.AI_SERVICE_URL || 'http://localhost:8000';
const AI_SERVICE_TIMEOUT_MS = Number.parseInt(process.env.AI_SERVICE_TIMEOUT_MS || '120000', 10);

/**
 * Custom error for AI service HTTP errors (4xx / 5xx responses).
 */
export class AiServiceError extends Error {
  constructor(status, data) {
    super(`AI service responded with status ${status}`);
    this.name  = 'AiServiceError';
    this.status = status;
    this.data   = data;
  }
}

/**
 * Custom error for when the AI service is unreachable (network error).
 */
export class AiServiceUnavailableError extends Error {
  constructor() {
    super('AI service is unavailable');
    this.name = 'AiServiceUnavailableError';
  }
}

/**
 * Forward an RC image file to the AI service OCR endpoint.
 *
 * @param {string} filePath - Absolute path to the temp-uploaded image file.
 * @returns {Promise<{extracted_fields, raw_text, ocr_status}>}
 * @throws {AiServiceError}          AI service returned an error response.
 * @throws {AiServiceUnavailableError} AI service could not be reached.
 */
export async function extractFields(filePath) {
  const form = new FormData();
  form.append('file', fs.createReadStream(filePath));

  try {
    const response = await axios.post(
      `${AI_SERVICE_URL}/ocr/extract`,
      form,
      {
        headers: form.getHeaders(),
        timeout: AI_SERVICE_TIMEOUT_MS,
        maxContentLength: 6 * 1024 * 1024,
        maxBodyLength: 6 * 1024 * 1024,
      },
    );
    return response.data;
  } catch (err) {
    if (axios.isAxiosError(err)) {
      if (err.response) {
        throw new AiServiceError(err.response.status, err.response.data);
      }
      throw new AiServiceUnavailableError();
    }
    throw err;
  }
}
